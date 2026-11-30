"""Triton Python backend: SenseVoice 编码 + CTC（PyTorch, NPU）。

输入 : speech float32 [-1,560]、speech_lengths int32 [1]、language int32 [1]、textnorm int32 [1]
输出 : ctc_logits float32 [-1,25055]、encoder_out_lens int32 [1]

与 Paraformer paraformer_npu 同构：直接调用 FunASR 模型内部 encode 路径，输出 logits 交给 decode。
SenseVoice 需在特征前拼接 query：textnorm(1) + language(1) + event/emo(2)，共 +4 帧。
模型目录由 prepare_weights.sh 软链到 model_repo/sensevoice/1/iic/SenseVoiceSmall。
"""

import json
import os
import traceback

import numpy as np
import torch
import torch_npu  # noqa: F401  (注册 NPU 后端)
import triton_python_backend_utils as pb_utils
from funasr import AutoModel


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
            f"[sensevoice] loading {model_dir} device={self.device} "
            f"instance={args['model_instance_name']} device_mapping={device_mapping_text}"
        )
        auto_model = AutoModel(model=model_dir, ncpu=1, device=self.device, disable_update=True)
        self.model = auto_model.model
        self.model.eval()
        self.blank_id = getattr(self.model, "blank_id", 0)
        pb_utils.Logger.log_info("[sensevoice] model loaded")

    def _infer(self, speech, speech_lengths, language, textnorm):
        s = torch.from_numpy(speech).to(self.device).float()
        if s.ndim == 2:
            s = s.unsqueeze(0)
        lengths = torch.as_tensor(speech_lengths.astype(np.int64), device=self.device)
        lang_t = torch.as_tensor(language.astype(np.int64), device=self.device)
        tn_t = torch.as_tensor(textnorm.astype(np.int64), device=self.device)

        language_query = self.model.embed(lang_t).unsqueeze(1)
        textnorm_query = self.model.embed(tn_t).unsqueeze(1)
        event_emo_query = self.model.embed(
            torch.tensor([[1, 2]], dtype=torch.long, device=self.device)
        ).repeat(s.size(0), 1, 1)

        input_query = torch.cat((language_query, event_emo_query), dim=1)
        x = torch.cat((textnorm_query, s), dim=1)
        x = torch.cat((input_query, x), dim=1)
        lengths = lengths + 4

        with torch.no_grad():
            encoder_out, encoder_out_lens = self.model.encoder(x, lengths)
            if isinstance(encoder_out, tuple):
                encoder_out = encoder_out[0]
            logits = self.model.ctc.ctc_lo(encoder_out)
        return logits, encoder_out_lens

    def execute(self, requests):
        responses = []
        # One response per request; a failure in one request must not affect others.
        for request in requests:
            try:
                speech = pb_utils.get_input_tensor_by_name(request, "speech").as_numpy().astype(np.float32)
                sl = pb_utils.get_input_tensor_by_name(request, "speech_lengths").as_numpy().reshape(-1)
                lang = pb_utils.get_input_tensor_by_name(request, "language").as_numpy().reshape(-1)
                tn = pb_utils.get_input_tensor_by_name(request, "textnorm").as_numpy().reshape(-1)

                logits, lens = self._infer(speech, sl, lang, tn)
                # 保留 batch 维：[1, T', 25055]
                logits_np = logits.cpu().numpy().astype(np.float32)
                lens_np = np.array([[int(lens[0].cpu())]], dtype=np.int32)

                responses.append(
                    pb_utils.InferenceResponse(
                        [
                            pb_utils.Tensor("ctc_logits", logits_np),
                            pb_utils.Tensor("encoder_out_lens", lens_np),
                        ]
                    )
                )
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                msg = f"[sensevoice] {type(exc).__name__}: {exc}"
                responses.append(pb_utils.InferenceResponse([], error=pb_utils.TritonError(msg)))
        return responses

    def finalize(self):
        pass
