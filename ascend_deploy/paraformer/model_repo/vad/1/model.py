"""VAD (FSMN, ONNX Runtime): audio -> speech segments.

PyTorch 只用于构建 FsmnVADStreaming 状态机与 frontend；
神经网络图走 ONNX Runtime（CANN 或 CPU）。

parameters:
  device_ids / device_id   逻辑卡号（按实例轮询；必须有 CANN）
  max_end_silence_time
"""
import base64
import json
import os
import re
import tempfile
import types
import traceback

import numpy as np
import triton_python_backend_utils as pb_utils

VAD_MODEL_ID = "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch"
MAX_SEG = 1024

# model.py 位于 model_repo/vad/1/model.py；
# model_repo/vad/1/iic/<model_id> 软链到 paraformer_weights/models-onnx/iic/<model_id>（vad 只用 ONNX）。
MODEL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(MODEL_ROOT, "1", VAD_MODEL_ID)
PT_DIR = MODEL_DIR
ONNX_DIR = os.path.join(MODEL_DIR, "model.onnx")


def _param(params, key, default=None):
    value = params.get(key)
    if not value:
        return default
    if "string_value" in value:
        return value["string_value"]
    if "int64_value" in value:
        return value["int64_value"]
    return default


def resolve_device_id(params, instance_name=None):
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
    return device_ids[inst % len(device_ids)]


def make_session(path, device_id=0):
    import onnxruntime as ort

    available = ort.get_available_providers()
    if "CANNExecutionProvider" not in available:
        raise RuntimeError(
            "CANNExecutionProvider unavailable (%s); this deployment requires CANN, "
            "CPU fallback is disabled" % available)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # 禁止 ONNX Runtime 把不支持的节点回退到 CPU；会话创建失败即直接报错
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    providers = [(
        "CANNExecutionProvider",
        {"device_id": device_id, "precision_mode": "force_fp32"},
    )]
    return ort.InferenceSession(path, sess_options=so, providers=providers)


def build_component(model_path, device="cpu"):
    import funasr  # noqa: F401  (registers model/tokenizer/frontend classes)
    from funasr.download.download_model_from_hub import download_model
    from funasr.register import tables
    from funasr.utils.misc import deep_update

    kwargs = download_model(model=model_path, device=device)
    if kwargs.get("tokenizer") is not None:
        tc = tables.tokenizer_classes.get(kwargs["tokenizer"])
        kwargs["tokenizer"] = tc(**(kwargs.get("tokenizer_conf") or {}))
        kwargs["vocab_size"] = -1
    else:
        kwargs.setdefault("vocab_size", -1)
    if kwargs.get("frontend") is not None:
        fc = tables.frontend_classes.get(kwargs["frontend"])
        fe = fc(**(kwargs.get("frontend_conf") or {}))
        kwargs["frontend"] = fe
        kwargs["input_size"] = (
            fe.output_size() if hasattr(fe, "output_size") else None)
    else:
        kwargs.setdefault("input_size", None)
    mc = tables.model_classes.get(kwargs["model"])
    if mc is None:
        raise RuntimeError("unknown model class: %r" % kwargs.get("model"))
    conf = {}
    deep_update(conf, kwargs.get("model_conf", {}))
    deep_update(conf, kwargs)
    model = mc(**conf)
    model.eval()
    model.to(device)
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
    headers = (b"RIFF", b"fLaC", b"OggS", b"ID3")
    is_audio = (
        raw.startswith(headers)
        or raw[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")
        or raw[4:8] == b"ftyp"
    )
    if not is_audio:
        try:
            path = raw.decode("utf-8")
            if os.path.isfile(path):
                return path, False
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


def bind_vad_onnx(vad_model, session):
    import torch

    def compute_scores(self, feats, cache=None):
        if cache is None:
            cache = {}
        cache_in_names = self._onnx_cache_in_names
        cache_out_names = self._onnx_cache_out_names
        caches = cache.get("_onnx_caches")
        if caches is None:
            caches = [
                np.zeros(self._onnx_cache_shapes[name], dtype=np.float32)
                for name in cache_in_names
            ]
        feed = {"speech": feats.detach().cpu().numpy().astype(np.float32)}
        for name, value in zip(cache_in_names, caches):
            feed[name] = value
        outputs = dict(
            zip([o.name for o in session.get_outputs()], session.run(None, feed)))
        scores = torch.from_numpy(outputs["logits"])
        cache["_onnx_caches"] = [outputs[name] for name in cache_out_names]
        self.vad_opts.nn_eval_block_size = scores.shape[1]
        cache["stats"].frm_cnt += scores.shape[1]
        if cache["stats"].scores is None:
            cache["stats"].scores = scores
        else:
            cache["stats"].scores = torch.cat(
                (cache["stats"].scores, scores), dim=1)

    cache_in = [i.name for i in session.get_inputs() if i.name.startswith("in_cache")]
    cache_out = [o.name for o in session.get_outputs() if o.name.startswith("out_cache")]
    shapes = {}
    for inp in session.get_inputs():
        if inp.name.startswith("in_cache"):
            shapes[inp.name] = [d if isinstance(d, int) else 1 for d in inp.shape]
    vad_model._onnx_session = session
    vad_model._onnx_cache_in_names = cache_in
    vad_model._onnx_cache_out_names = cache_out
    vad_model._onnx_cache_shapes = shapes
    vad_model.ComputeScores = types.MethodType(compute_scores, vad_model)


class TritonPythonModel:
    def initialize(self, args):
        config = args.get("model_config") or {}
        if isinstance(config, str):
            config = json.loads(config)
        params = config.get("parameters") or {}
        self.device_id = resolve_device_id(params, args.get("model_instance_name"))
        silence = _param(params, "max_end_silence_time")
        self.max_end_silence_time = int(silence) if silence is not None else None

        self.model, self.kwargs = build_component(PT_DIR)
        self.fs = self.kwargs["frontend"].fs
        self.session = make_session(ONNX_DIR, self.device_id)
        bind_vad_onnx(self.model, self.session)
        pb_utils.Logger.log_info(
            "VAD ONNX loaded, providers=%s, max_end_silence_time=%s"
            % (self.session.get_providers(), self.max_end_silence_time))

    def _run(self, path):
        kwargs = dict(self.kwargs)
        kwargs["fs"] = self.fs
        kwargs["data_type"] = "sound"
        if self.max_end_silence_time is not None:
            kwargs["max_end_silence_time"] = self.max_end_silence_time
        res, _ = unwrap(self.model.inference(
            data_in=[path], key=["audio"], **kwargs))
        return res[0].get("value", []) if res else []

    def execute(self, requests):
        responses = []
        for request in requests:
            raws = pb_utils.get_input_tensor_by_name(
                request, "audio").as_numpy().reshape(-1)

            seg_arrays, counts = [], []
            for raw in raws:
                path, cleanup = materialize_audio(raw)
                try:
                    segments = self._run(path)
                except Exception:
                    pb_utils.Logger.log_error(traceback.format_exc())
                    raise
                finally:
                    if cleanup:
                        try:
                            os.unlink(path)
                        except OSError:
                            pass

                segments = segments[:MAX_SEG]
                arr = np.zeros((MAX_SEG, 2), dtype=np.int32)
                for i, (s, e) in enumerate(segments):
                    arr[i, 0] = int(s)
                    arr[i, 1] = int(e)
                seg_arrays.append(arr)
                counts.append(len(segments))

            seg_batch = np.stack(seg_arrays, axis=0)
            count_batch = np.array(counts, dtype=np.int32).reshape(-1, 1)
            responses.append(pb_utils.InferenceResponse([
                pb_utils.Tensor("segments", seg_batch),
                pb_utils.Tensor("segment_count", count_batch),
            ]))
        return responses

    def finalize(self):
        pass
