"""Triton Python backend: emotion2vec 语音情感识别（PyTorch, NPU）。

输入 : wav TYPE_FP32 [-1]（16k 单声道 float32）
输出 : emotion TYPE_STRING [1]、scores TYPE_STRING [1]（各类别置信度 JSON）

使用 FunASR emotion2vec_plus_large（SER 模型）：
- 输入原始波形（模型内部自带卷积特征提取，不复用 SenseVoice 的 fbank 前端）；
- utterance 级分类，标签形如 `生气/angry`、`中立/neutral`，这里归一化为大写枚举；
- 输出 emotion 为 top1，scores 为归一化后的各类别概率。
模型目录由 prepare_weights.sh 软链到 model_repo/emotion2vec/1/iic/emotion2vec_plus_large。
"""

import json
import os
import traceback

import numpy as np
import torch
import torch_npu  # noqa: F401  (注册 NPU 后端)
import triton_python_backend_utils as pb_utils
from funasr import AutoModel

# emotion2vec_plus 的标签（形如 `生气/angry`）归一化为统一枚举。
UNK_LABELS = {"<unk>", "unk", "unknown"}


def resolve_model_dir(args):
    env = os.environ.get("EMOTION2VEC_MODEL_DIR", "")
    if env:
        return env
    iic_dir = os.path.join(args["model_repository"], "1", "iic")
    if os.path.isdir(iic_dir):
        children = sorted(
            p for p in (os.path.join(iic_dir, n) for n in os.listdir(iic_dir))
            if os.path.isdir(p)
        )
        if children:
            return children[0]
    raise RuntimeError(
        f"emotion2vec model dir not found under {iic_dir}; run prepare_weights.sh first"
    )


def canonical_label(label):
    name = str(label).split("/")[-1].strip()
    if name.lower() in UNK_LABELS:
        return "UNKNOWN"
    return name.upper()


def string_tensor(name, value):
    return pb_utils.Tensor(name, np.array([[value.encode("utf-8")]], dtype=object))


class TritonPythonModel:
    def initialize(self, args):
        model_config = json.loads(args["model_config"])
        params = model_config.get("parameters", {})
        device_mapping_text = params.get("device_mapping", {}).get("string_value", "0")
        device_mapping = [int(x.strip()) for x in device_mapping_text.split(",") if x.strip()]

        npu_count = torch.npu.device_count() if torch.npu.is_available() else 1
        instance_id = int(args["model_instance_name"].rsplit("_", 1)[-1])
        device_id = (
            device_mapping[instance_id]
            if instance_id < len(device_mapping)
            else instance_id % max(npu_count, 1)
        )
        device_id = device_id % max(npu_count, 1)
        self.device = f"npu:{device_id}"

        model_dir = resolve_model_dir(args)
        pb_utils.Logger.log_info(
            f"[emotion2vec] loading {model_dir} device={self.device} "
            f"instance={args['model_instance_name']} device_mapping={device_mapping_text}"
        )
        auto_model = AutoModel(
            model=model_dir,
            ncpu=1,
            device=self.device,
            disable_update=True,
            disable_pbar=True,
        )
        self.model = auto_model
        pb_utils.Logger.log_info("[emotion2vec] model loaded")

    def _infer(self, wav):
        result = self.model.generate(
            input=wav,
            granularity="utterance",
            extract_embedding=False,
            batch_size=1,
            disable_pbar=True,
        )
        if not result:
            raise RuntimeError("emotion2vec returned empty result")
        labels = result[0]["labels"]
        scores = result[0]["scores"]
        if not labels or not scores:
            raise RuntimeError("emotion2vec returned empty labels/scores")

        pairs = {}
        for label, score in zip(labels, scores):
            pairs[canonical_label(label)] = float(score)
        best = max(pairs.items(), key=lambda kv: kv[1])[0]
        return best, pairs

    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                wav = pb_utils.get_input_tensor_by_name(request, "wav").as_numpy()
                wav = np.asarray(wav, dtype=np.float32)
                if wav.ndim == 2:
                    wav = wav[0]
                wav = wav.reshape(-1)

                emotion, scores = self._infer(wav)
                outputs = [
                    string_tensor("emotion", emotion),
                    string_tensor("scores", json.dumps(scores, ensure_ascii=False)),
                ]
                responses.append(pb_utils.InferenceResponse(outputs))
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                msg = f"[emotion2vec] {type(exc).__name__}: {exc}"
                responses.append(pb_utils.InferenceResponse([], error=pb_utils.TritonError(msg)))
        return responses

    def finalize(self):
        pass
