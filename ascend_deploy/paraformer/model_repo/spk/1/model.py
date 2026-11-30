# -*- coding: utf-8 -*-
"""SPK (CAM++): speaker embedding/clustering + sentence attribution.

输入:
  audio         TYPE_STRING [1]
  segments      TYPE_INT32  [1024,2]
  segment_count TYPE_INT32  [1]
  sent_json     TYPE_STRING [1]   punc 输出（AutoModel 形状 list）
输出（与 funasr AutoModel.generate 对齐）:
[
  {
    "key": "audio",
    "text": "完整文本",
    "timestamp": [[start_ms, end_ms], ...],
    "sentence_info": [{"start","end","text","spk"}]
  }
]

parameters: device_type (npu|cpu), device_id, max_num_spks
"""
import base64
import json
import os
import re
import tempfile
import traceback

import numpy as np
import triton_python_backend_utils as pb_utils

SPK_MODEL_ID = "iic/speech_campplus_sv_zh-cn_16k-common"
MAX_SEG = 1024
# model.py 位于 model_repo/spk/1/model.py；
# model_repo/spk/1/iic/<model_id> 软链到 paraformer_weights/models-pytorch/iic/<model_id>。
MODEL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(MODEL_ROOT, "1", SPK_MODEL_ID)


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
        import torch
        from funasr.models.campplus.cluster_backend import ClusterBackend

        cfg = json.loads(args.get("model_config", "{}"))
        params = cfg.get("parameters") or {}
        self.device = resolve_device(params, args.get("model_instance_name"))
        self.max_num_spks = int(_param(params, "max_num_spks", "15") or 15)

        self.model, self.kwargs = build_component(MODEL_DIR, self.device)
        self.fs = 16000

        import inspect
        cb_kwargs = {}
        if "max_num_spks" in inspect.signature(ClusterBackend.__init__).parameters:
            cb_kwargs["max_num_spks"] = self.max_num_spks
        self.cb_model = ClusterBackend(**cb_kwargs).to(self.device)
        pb_utils.Logger.log_info("SPK ready on %s" % self.device)

    @staticmethod
    def _wrap(text, timestamps, sentence_info):
        return [{
            "key": "audio",
            "text": text,
            "timestamp": timestamps,
            "sentence_info": sentence_info,
        }]

    def _process(self, raw_audio, segments, count, sent_json):
        from funasr.models.campplus.utils import sv_chunk, postprocess, distribute_spk
        from funasr.utils.load_utils import load_audio_text_image_video
        import torch

        data = json.loads(sent_json) if isinstance(sent_json, str) else sent_json
        if isinstance(data, list):
            data = data[0] if data else {}
        sentences = data.get("sentences", [])
        text = data.get("text", "")
        timestamps = data.get("timestamp", [])

        if not sentences:
            return self._wrap(text, timestamps, [])

        path, cleanup = materialize_audio(raw_audio)
        try:
            audio = load_audio_text_image_video(path, fs=self.fs, audio_fs=16000)
            if isinstance(audio, list):
                audio = audio[0]
            if hasattr(audio, "detach"):
                audio = audio.detach().cpu().numpy()
            audio = np.asarray(audio).reshape(-1)

            vad_segments = []
            for i in range(min(count, MAX_SEG)):
                s_ms, e_ms = int(segments[i, 0]), int(segments[i, 1])
                s = max(int(s_ms * self.fs / 1000), 0)
                e = min(int(e_ms * self.fs / 1000), len(audio))
                if e <= s:
                    continue
                vad_segments.append([s_ms / 1000.0, e_ms / 1000.0, audio[s:e]])

            if not vad_segments:
                out = []
                for d in sentences:
                    out.append({
                        "start": int(d.get("start", 0)),
                        "end": int(d.get("end", 0)),
                        "text": str(d.get("text", "")),
                        "spk": 0,
                    })
                return self._wrap(text, timestamps, out)

            chunks = sv_chunk(vad_segments, fs=self.fs)
            speech_b = [c[2] for c in chunks]
            if not speech_b:
                out = []
                for d in sentences:
                    out.append({
                        "start": int(d.get("start", 0)),
                        "end": int(d.get("end", 0)),
                        "text": str(d.get("text", "")),
                        "spk": 0,
                    })
                return self._wrap(text, timestamps, out)
            res, _ = unwrap(self.model.inference(
                data_in=speech_b,
                key=["c%d" % i for i in range(len(speech_b))],
                device=self.device,
                fs=self.fs,
            ))
            embeddings = torch.cat([r["spk_embedding"] for r in res], dim=0)

            labels = self.cb_model(embeddings.detach().cpu(), oracle_num=None)
            emb_np = embeddings.detach().cpu().numpy()
            sv_output = postprocess(chunks, None, labels, emb_np)
            distribute_spk(sentences, sv_output)

            out = []
            for d in sentences:
                out.append({
                    "start": int(d.get("start", 0)),
                    "end": int(d.get("end", 0)),
                    "text": str(d.get("text", "")),
                    "spk": int(d.get("spk", 0)),
                })
            return self._wrap(text, timestamps, out)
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
                sents = pb_utils.get_input_tensor_by_name(
                    request, "sent_json").as_numpy().reshape(-1)

                outs = []
                for j, raw in enumerate(raws):
                    count = int(counts[j]) if j < len(counts) else 0
                    segments = (seg_all[j] if j < len(seg_all)
                                else np.zeros((MAX_SEG, 2), np.int32))
                    sent = sents[j] if j < len(sents) else b""
                    if isinstance(sent, bytes):
                        sent = sent.decode("utf-8")
                    outs.append(json.dumps(
                        self._process(raw, segments, count, sent),
                        ensure_ascii=False))

                arr = np.array([o.encode("utf-8") for o in outs],
                               dtype=object).reshape(-1, 1)
                responses.append(pb_utils.InferenceResponse(
                    [pb_utils.Tensor("final_json", arr)]))
            except Exception:
                pb_utils.Logger.log_error(traceback.format_exc())
                responses.append(pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(traceback.format_exc())))
        return responses

    def finalize(self):
        pass
