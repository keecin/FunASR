# -*- coding: utf-8 -*-
"""Punc (CT-Transformer, ONNX Runtime): asr_json -> sentences.

神经网络图走 ONNX Runtime（CANN/CPU），PyTorch 只保留 tokenizer/frontend/
句子边界等非图逻辑。

parameters: device_ids / device_id（逻辑卡号，必须有 CANN）
"""
import json
import os
import re
import traceback
import types

import numpy as np
import triton_python_backend_utils as pb_utils

PUNC_MODEL_ID = "iic/punc_ct-transformer_cn-en-common-vocab471067-large"
# model.py 位于 model_repo/punc/1/model.py；
# model_repo/punc/1/iic/<model_id> 软链到 paraformer_weights/models-onnx/iic/<model_id>（punc 只用 ONNX）。
MODEL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(MODEL_ROOT, "1", PUNC_MODEL_ID)
PT_DIR = MODEL_DIR
ONNX_DIR = os.path.join(MODEL_DIR, "model.onnx")


def _param(params, key, default=None):
    v = params.get(key)
    if not v:
        return default
    if "string_value" in v:
        return v["string_value"]
    if "int64_value" in v:
        return v["int64_value"]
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
    model.eval().to(device)
    kwargs["device"] = device
    return model, kwargs


def unwrap(res):
    if isinstance(res, tuple):
        return (res[0] if res else []), (res[1] if len(res) > 1 else {})
    return res, {}


def bind_punc_onnx(punc_model, session):
    import torch

    def punc_forward(self, text, text_lengths, **kwargs):
        feed = {
            "inputs": text.detach().cpu().numpy().astype(np.int32),
            "text_lengths": text_lengths.detach().cpu().numpy().astype(np.int32),
        }
        outputs = dict(
            zip([o.name for o in session.get_outputs()], session.run(None, feed)))
        return torch.from_numpy(outputs["logits"]), None

    punc_model._onnx_session = session
    punc_model.punc_forward = types.MethodType(punc_forward, punc_model)


class TritonPythonModel:
    def initialize(self, args):
        cfg = json.loads(args.get("model_config", "{}"))
        params = cfg.get("parameters") or {}
        self.device_id = resolve_device_id(
            params, args.get("model_instance_name"))
        self.model, self.kwargs = build_component(PT_DIR, "cpu")
        self.session = make_session(ONNX_DIR, self.device_id)
        bind_punc_onnx(self.model, self.session)
        pb_utils.Logger.log_info(
            "PUNC ONNX loaded, providers=%s device_id=%d"
            % (self.session.get_providers(), self.device_id))

    @staticmethod
    def _wrap(text, timestamps, sentences):
        return [{
            "key": "audio",
            "text": text,
            "timestamp": timestamps,
            "sentences": sentences,
        }]

    def _process(self, asr_json):
        from funasr.utils.timestamp_tools import timestamp_sentence

        data = json.loads(asr_json) if isinstance(asr_json, str) else asr_json
        raw_text = data.get("text", "")
        timestamps = data.get("timestamps", [])

        if not raw_text.strip():
            return self._wrap("", timestamps, [])

        res, _ = unwrap(self.model.inference(
            data_in=[raw_text], key=["text"], **self.kwargs))
        if not res:
            return self._wrap(raw_text, timestamps, [])

        r = res[0]
        punc_text = str(r.get("text", raw_text))
        punc_array = r.get("punc_array")
        if punc_array is not None and timestamps and len(punc_array) != len(timestamps):
            pb_utils.Logger.log_warn(
                "PUNC alignment: len(punc_array)=%d != len(timestamps)=%d; "
                "sentence timestamps may be inaccurate"
                % (len(punc_array), len(timestamps)))

        sentences = []
        if punc_array is not None and timestamps:
            try:
                sl = timestamp_sentence(punc_array, timestamps, raw_text)
            except Exception:
                pb_utils.Logger.log_error(traceback.format_exc())
                sl = []
            for s in sl:
                txt = s.get("text", "")
                if isinstance(txt, list):
                    txt = "".join(txt)
                sentences.append({
                    "start": int(s.get("start", 0)),
                    "end": int(s.get("end", 0)),
                    "text": str(txt),
                })

        if not sentences:
            sentences = [{
                "start": int(timestamps[0][0]) if timestamps else 0,
                "end": int(timestamps[-1][1]) if timestamps else 0,
                "text": punc_text,
            }]

        return self._wrap(punc_text, timestamps, sentences)

    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                raws = pb_utils.get_input_tensor_by_name(
                    request, "asr_json").as_numpy().reshape(-1)
                outs = []
                for raw in raws:
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8")
                    outs.append(json.dumps(self._process(raw), ensure_ascii=False))
                arr = np.array([o.encode("utf-8") for o in outs],
                               dtype=object).reshape(-1, 1)
                responses.append(pb_utils.InferenceResponse(
                    [pb_utils.Tensor("sent_json", arr)]))
            except Exception:
                pb_utils.Logger.log_error(traceback.format_exc())
                responses.append(pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(traceback.format_exc())))
        return responses

    def finalize(self):
        pass
