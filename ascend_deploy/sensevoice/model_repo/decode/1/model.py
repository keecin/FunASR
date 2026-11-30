"""Triton Python backend: SenseVoice CTC 解码（CPU）。

输入 : ctc_logits TYPE_FP32 [-1,25055]、encoder_out_lens TYPE_INT32 [1]
输出 : text/emotion/language/events TYPE_STRING [1]

与 Paraformer 的 decode 同构：argmax -> unique_consecutive -> 去 blank(0) -> sentencepiece decode -> 解析标签。
emotion 由 SenseVoice 输出中的 `<|HAPPY|>`/`<|SAD|>`/... 标签解析得到。
模型目录由 prepare_weights.sh 软链到 model_repo/decode/1/iic/SenseVoiceSmall。
"""

import os
import re
import traceback

import numpy as np
import triton_python_backend_utils as pb_utils
from funasr.tokenizer.sentencepiece_tokenizer import SentencepiecesTokenizer

TAG_RE = re.compile(r"<\|([^|]+)\|>")
EMOTION_TAGS = {
    "HAPPY", "SAD", "ANGRY", "NEUTRAL",
    "FEARFUL", "DISGUSTED", "SURPRISED", "EMO_UNKNOWN",
}
ITN_TAGS = {"withitn", "woitn"}
EVENT_TAGS = {
    "speech", "bgm", "laughter", "applause", "cry", "sneeze",
    "breath", "cough", "sing", "speech_noise", "event_unk",
}
# <|nospeech|> is a language id (lid_dict), not an event.
LANGUAGE_TAGS = {"nospeech"}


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


def parse_sensevoice(raw_text):
    raw_text = raw_text or ""
    tags = TAG_RE.findall(raw_text)
    text = TAG_RE.sub("", raw_text).strip()
    language = None
    emotion = None
    events = []
    for tag in tags:
        upper = tag.upper()
        if upper in EMOTION_TAGS:
            emotion = emotion or upper
            continue
        if tag in ITN_TAGS:
            continue
        normalized = tag.strip("/").lower()
        if normalized in EVENT_TAGS:
            if normalized not in events and not tag.startswith("/"):
                events.append(normalized)
            continue
        if language is None and (
            tag in LANGUAGE_TAGS or re.fullmatch(r"[a-z]{2,3}(/[a-z]{2,3})?", tag)
        ):
            language = tag
    return {"text": text, "emotion": emotion or "", "language": language or "", "events": ",".join(events)}


def string_tensor(name, value):
    return pb_utils.Tensor(name, np.array([[value.encode("utf-8")]], dtype=object))


class TritonPythonModel:
    def initialize(self, args):
        model_dir = resolve_model_dir(args)
        bpe = os.environ.get("SENSEVOICE_BPE_MODEL") or os.path.join(
            model_dir, "chn_jpn_yue_eng_ko_spectok.bpe.model"
        )
        self.tokenizer = SentencepiecesTokenizer(bpemodel=bpe)
        self.blank_id = int(os.environ.get("SENSEVOICE_BLANK_ID", "0"))
        pb_utils.Logger.log_info(f"[decode] model_dir={model_dir} tokenizer={bpe} blank_id={self.blank_id}")

    def execute(self, requests):
        responses = []
        # One response per request; a failure in one request must not affect others.
        for request in requests:
            try:
                logits = pb_utils.get_input_tensor_by_name(request, "ctc_logits").as_numpy()
                lens = pb_utils.get_input_tensor_by_name(request, "encoder_out_lens").as_numpy().reshape(-1)
                if logits.ndim == 3:
                    logits = logits[0]
                t = int(lens[0]) if len(lens) else logits.shape[0]
                t = min(max(t, 0), logits.shape[0])

                yseq = logits[:t].argmax(axis=-1)
                if yseq.size:
                    keep = np.concatenate([[True], yseq[1:] != yseq[:-1]])
                    yseq = yseq[keep]
                token_int = [int(x) for x in yseq if int(x) != self.blank_id]

                raw_text = self.tokenizer.decode(token_int)
                parsed = parse_sensevoice(raw_text)
                outputs = [
                    string_tensor("text", parsed["text"]),
                    string_tensor("emotion", parsed["emotion"]),
                    string_tensor("language", parsed["language"]),
                    string_tensor("events", parsed["events"]),
                ]
                responses.append(pb_utils.InferenceResponse(outputs))
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                msg = f"[decode] {type(exc).__name__}: {exc}"
                responses.append(pb_utils.InferenceResponse([], error=pb_utils.TritonError(msg)))
        return responses

    def finalize(self):
        pass
