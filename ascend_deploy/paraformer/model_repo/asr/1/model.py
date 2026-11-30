# -*- coding: utf-8 -*-
"""ASR (SeACo-Paraformer): audio + VAD segments -> asr_json.

asr_json = {
  "text": "段文本以空格拼接",
  "timestamps": [[start_ms, end_ms], ...],   # 已按 VAD 段起点做全局偏移
  "segments": [{"text": "...", "timestamp": [[s,e], ...]}, ...]
}

parameters: device_type (npu|cpu), device_id, batch_size
"""
import base64
import json
import os
import re
import tempfile
import traceback

import numpy as np
import triton_python_backend_utils as pb_utils

ASR_MODEL_ID = "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
MAX_SEG = 1024
# model.py 位于 model_repo/asr/1/model.py；
# model_repo/asr/1/iic/<model_id> 软链到 paraformer_weights/models-pytorch/iic/<model_id>。
MODEL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(MODEL_ROOT, "1", ASR_MODEL_ID)


def _param(params, key, default=None):
    v = params.get(key)
    if not v:
        return default
    if "string_value" in v:
        return v["string_value"]
    if "int64_value" in v:
        return v["int64_value"]
    return default


def resolve_device(params, instance_name=None):
    ids_str = str(_param(params, "device_ids", "") or "").strip()
    if ids_str:
        device_ids = [int(x) for x in ids_str.split(",") if x.strip() != ""]
    else:
        device_ids = [int(_param(params, "device_id", "0") or 0)]
    if not device_ids:
        device_ids = [int(_param(params, "device_id", "0") or 0)]
    inst = 0
    if instance_name:
        m = re.search(r"_(\d+)$", str(instance_name))
        if m:
            inst = int(m.group(1))
    did = device_ids[inst % len(device_ids)]
    dtype = str(_param(params, "device_type", "npu")).lower()
    if dtype == "npu":
        import torch
        import torch_npu  # noqa: F401
        torch.npu.set_device(did)
        return "npu:%d" % did
    return "cpu"


def build_component(model_path, device="cpu"):
    import funasr  # noqa: F401  (registers model/tokenizer/frontend classes)
    from funasr.download.download_model_from_hub import download_model
    from funasr.register import tables
    from funasr.train_utils.load_pretrained_model import load_pretrained_model
    from funasr.utils.misc import deep_update

    kwargs = download_model(model=model_path, device=device)
    if kwargs.get("tokenizer") is not None:
        tc = tables.tokenizer_classes.get(kwargs["tokenizer"])
        tok = tc(**(kwargs.get("tokenizer_conf") or {}))
        kwargs["tokenizer"] = tok
        tl = getattr(tok, "token_list", None)
        if tl is None and hasattr(tok, "get_vocab"):
            tl = tok.get_vocab()
        kwargs["token_list"] = tl
        kwargs["vocab_size"] = len(tl) if tl is not None else -1
    else:
        kwargs.setdefault("vocab_size", -1)
    if kwargs.get("frontend") is not None:
        fc = tables.frontend_classes.get(kwargs["frontend"])
        fe = fc(**(kwargs.get("frontend_conf") or {}))
        kwargs["frontend"] = fe
        kwargs["input_size"] = fe.output_size() if hasattr(fe, "output_size") else None
    else:
        kwargs.setdefault("input_size", None)

    mc = tables.model_classes.get(kwargs["model"])
    if mc is None:
        raise RuntimeError("unknown model class: %r" % kwargs.get("model"))
    conf = {}
    deep_update(conf, kwargs.get("model_conf", {}))
    deep_update(conf, kwargs)
    model = mc(**conf)
    init = kwargs.get("init_param")
    if not (init and os.path.exists(init)):
        raise RuntimeError("weights not found: %s" % init)
    load_pretrained_model(model=model, path=init,
                          ignore_init_mismatch=kwargs.get("ignore_init_mismatch", True),
                          scope_map=kwargs.get("scope_map", []),
                          excludes=kwargs.get("excludes", None))
    model.eval().to(device)
    kwargs["device"] = device
    return model, kwargs


def materialize_audio(raw):
    if isinstance(raw, np.bytes_):
        raw = raw.tobytes()
    elif isinstance(raw, str):
        raw = raw.encode("utf-8")
    else:
        raw = bytes(raw)
    if raw[:4] in (b"UklG", b"Zkxh", b"T2dn", b"SUR3", b"AAAA"):
        try:
            raw = base64.b64decode(raw)
        except Exception:
            pass
    if not (raw.startswith((b"RIFF", b"fLaC", b"OggS", b"ID3"))
            or raw[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")
            or raw[4:8] == b"ftyp"):
        try:
            p = raw.decode("utf-8")
            if os.path.isfile(p):
                return p, False
        except UnicodeDecodeError:
            pass
    suffix = ".wav"
    if raw.startswith(b"fLaC"):
        suffix = ".flac"
    elif raw.startswith(b"OggS"):
        suffix = ".ogg"
    elif raw.startswith(b"ID3") or raw[:1] == b"\xff":
        suffix = ".mp3"
    elif raw[4:8] == b"ftyp":
        suffix = ".mp4"
    fd = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    fd.write(raw)
    fd.close()
    return fd.name, True


def unwrap(res):
    if isinstance(res, tuple):
        return (res[0] if res else []), (res[1] if len(res) > 1 else {})
    return res, {}


class TritonPythonModel:
    def initialize(self, args):
        cfg = json.loads(args.get("model_config", "{}"))
        params = cfg.get("parameters") or {}
        self.device = resolve_device(params, args.get("model_instance_name"))
        self.batch_size = max(int(_param(params, "batch_size", "8") or 8), 1)
        self.model, self.kwargs = build_component(MODEL_DIR, self.device)
        self.fs = self.kwargs["frontend"].fs
        pb_utils.Logger.log_info(
            "ASR ready on %s batch_size=%d" % (self.device, self.batch_size))

    def _infer_batch(self, seg_arrays):
        """一次 forward 处理多段音频，返回与输入顺序一致的结果。"""
        kw = dict(self.kwargs)
        kw["fs"] = self.fs
        kw["data_type"] = "sound"
        res, _ = unwrap(self.model.inference(
            data_in=list(seg_arrays),
            key=["seg%d" % i for i in range(len(seg_arrays))],
            **kw))
        out = []
        for r in res:
            text = str(r.get("text", ""))
            ts = r.get("timestamp") or []
            out.append((text, [[int(t[0]), int(t[1])] for t in ts]))
        # 模型在整批全空时会返回 []，补齐占位
        while len(out) < len(seg_arrays):
            out.append(("", []))
        return out

    def _process_one(self, raw, segments, count):
        from funasr.utils.load_utils import load_audio_text_image_video
        path, cleanup = materialize_audio(raw)
        try:
            audio = load_audio_text_image_video(path, fs=self.fs, audio_fs=16000)
            if isinstance(audio, list):
                audio = audio[0]
            if hasattr(audio, "detach"):
                audio = audio.detach().cpu().numpy()
            audio = np.asarray(audio).reshape(-1)

            if count <= 0:
                # 无 VAD 分段（通常表示没有检测到语音）：直接返回空，避免整段幻觉
                return json.dumps(
                    {"text": "", "timestamps": [], "segments": []},
                    ensure_ascii=False)
            segs = [(int(segments[i, 0]), int(segments[i, 1]))
                    for i in range(min(count, MAX_SEG))]

            # (start_ms, samples)
            items = []
            for start_ms, end_ms in segs:
                s = max(int(start_ms * self.fs / 1000), 0)
                e = min(int(end_ms * self.fs / 1000), len(audio))
                if e <= s:
                    continue
                items.append((start_ms, audio[s:e]))

            if not items:
                return json.dumps(
                    {"text": "", "timestamps": [], "segments": []},
                    ensure_ascii=False)

            # 按段长排序后分桶，减少 batch 内 padding；结果按原顺序还原
            order = sorted(range(len(items)), key=lambda i: len(items[i][1]))
            results = [None] * len(items)
            for b0 in range(0, len(order), self.batch_size):
                idxs = order[b0:b0 + self.batch_size]
                outs = self._infer_batch([items[i][1] for i in idxs])
                for i, o in zip(idxs, outs):
                    results[i] = o

            texts, all_ts, seg_items = [], [], []
            for (start_ms, _), (text, ts) in zip(items, results):
                if not text.strip():
                    continue
                ts = [[a + start_ms, b + start_ms] for a, b in ts]
                texts.append(text)
                all_ts.extend(ts)
                seg_items.append({"text": text, "timestamp": ts})

            return json.dumps({
                "text": " ".join(texts),
                "timestamps": all_ts,
                "segments": seg_items,
            }, ensure_ascii=False)
        finally:
            if cleanup:
                try:
                    os.unlink(path)
                except OSError:
                    pass

    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                raws = pb_utils.get_input_tensor_by_name(
                    request, "audio").as_numpy().reshape(-1)
                seg_all = pb_utils.get_input_tensor_by_name(
                    request, "segments").as_numpy()
                if seg_all.ndim == 2:
                    seg_all = seg_all[None, ...]
                counts = pb_utils.get_input_tensor_by_name(
                    request, "segment_count").as_numpy().reshape(-1)

                outs = []
                for j, raw in enumerate(raws):
                    count = int(counts[j]) if j < len(counts) else 0
                    segments = (seg_all[j] if j < len(seg_all)
                                else np.zeros((MAX_SEG, 2), np.int32))
                    outs.append(self._process_one(raw, segments, count))

                arr = np.array([o.encode("utf-8") for o in outs],
                               dtype=object).reshape(-1, 1)
                responses.append(pb_utils.InferenceResponse(
                    [pb_utils.Tensor("asr_json", arr)]))
            except Exception:
                pb_utils.Logger.log_error(traceback.format_exc())
                responses.append(pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(traceback.format_exc())))
        return responses

    def finalize(self):
        pass
