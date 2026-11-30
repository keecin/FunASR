"""Triton Python backend: SenseVoice 前端 fbank 特征提取（CPU）。

输入 : wav TYPE_FP32 [-1]（16k 单声道 float32）
输出 : speech TYPE_FP32 [-1,560]、speech_lengths int32 [1]、language int32 [1]、textnorm int32 [1]

与 Paraformer 版 feature_extractor 同构，直接复用 FunASR WavFrontend（n_mels=80, lfr 7/6 -> 560）。
模型目录由 prepare_weights.sh 软链到 model_repo/feature_extractor/1/iic/SenseVoiceSmall。
"""

import os
import traceback

import numpy as np
import torch
import triton_python_backend_utils as pb_utils
import yaml
from funasr.frontends.wav_frontend import WavFrontend
from funasr.utils.load_utils import extract_fbank

LID = {"auto": 0, "zh": 3, "en": 4, "yue": 7, "ja": 11, "ko": 12, "nospeech": 13}
TEXTNORM = {"withitn": 14, "woitn": 15}


def resolve_model_dir(args):
    env = os.environ.get("SENSEVOICE_MODEL_DIR", "")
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
        f"SenseVoice model dir not found under {iic_dir}; run prepare_weights.sh first"
    )


class TritonPythonModel:
    def initialize(self, args):
        model_dir = resolve_model_dir(args)
        with open(os.path.join(model_dir, "config.yaml"), "rb") as f:
            config = yaml.safe_load(f)
        frontend_conf = dict(config.get("frontend_conf", {}))
        frontend_conf["dither"] = 0.0
        frontend_conf["cmvn_file"] = os.path.join(model_dir, "am.mvn")
        self.frontend = WavFrontend(**frontend_conf)
        torch.set_num_threads(1)

        self.language_id = LID.get(os.environ.get("SENSEVOICE_LANGUAGE", "auto"), 0)
        self.textnorm_id = TEXTNORM.get(os.environ.get("SENSEVOICE_TEXTNORM", "withitn"), 14)
        pb_utils.Logger.log_info(
            f"[feature_extractor] model_dir={model_dir} "
            f"language_id={self.language_id} textnorm_id={self.textnorm_id}"
        )

    def execute(self, requests):
        responses = []
        # One response per request; a failure in one request must not affect others.
        for request in requests:
            try:
                wav = pb_utils.get_input_tensor_by_name(request, "wav").as_numpy()
                wav = np.asarray(wav, dtype=np.float32)
                if wav.ndim == 2:
                    # Triton adds the batch dim; this pipeline processes one audio per request.
                    wav = wav[0]
                wav = wav.reshape(-1)

                speech, lengths = extract_fbank(wav, data_type="sound", frontend=self.frontend)
                speech_np = speech.cpu().numpy().astype(np.float32)
                # max_batch_size>0 时输出需含 batch 维：[1, T, 560]
                if speech_np.ndim == 2:
                    speech_np = speech_np[None, ...]
                speech_len = int(np.asarray(lengths).reshape(-1)[0])

                outputs = [
                    pb_utils.Tensor("speech", speech_np),
                    pb_utils.Tensor("speech_lengths", np.array([[speech_len]], dtype=np.int32)),
                    pb_utils.Tensor("language", np.array([[self.language_id]], dtype=np.int32)),
                    pb_utils.Tensor("textnorm", np.array([[self.textnorm_id]], dtype=np.int32)),
                ]
                responses.append(pb_utils.InferenceResponse(outputs))
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                msg = f"[feature_extractor] {type(exc).__name__}: {exc}"
                responses.append(pb_utils.InferenceResponse([], error=pb_utils.TritonError(msg)))
        return responses

    def finalize(self):
        pass
