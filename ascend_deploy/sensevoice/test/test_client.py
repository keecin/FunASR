#!/usr/bin/env python3
"""SenseVoice Triton 测试客户端：向 ensemble pipeline 发送 float32 WAV。

输入名 WAV (TYPE_FP32, [-1])，输出 text/emotion/language/events。

用法:
  python3 test_client.py /path/a.wav
  python3 test_client.py /path/a.mp3 --url 127.0.0.1:8700
  python3 test_client.py /path/a.wav --text-only
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

try:
    import tritonclient.http as httpclient
except ImportError:  # pragma: no cover
    sys.stderr.write("[ERROR] 缺少 tritonclient，请安装: pip install tritonclient[http]\n")
    raise


def _decode(value):
    return value.decode("utf-8") if isinstance(value, (bytes, np.bytes_)) else value


def load_wav(path: str, target_sr: int = 16000) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        import soxr

        audio = soxr.resample(audio, sr, target_sr)
    return np.asarray(audio, dtype=np.float32).reshape(-1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Triton SenseVoice test client")
    parser.add_argument("audio", nargs="+", help="音频文件路径（逐个发送）")
    parser.add_argument("--url", default="127.0.0.1:8700")
    parser.add_argument("--model", default="sensevoice_pipeline")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--text-only", action="store_true")
    args = parser.parse_args()

    client = httpclient.InferenceServerClient(
        url=args.url, connection_timeout=10.0, network_timeout=args.timeout
    )
    if not client.is_server_ready():
        sys.stderr.write(f"[ERROR] Triton 未就绪: {args.url}\n")
        return 1

    out_names = ["text"] if args.text_only else [
        "text", "emotion", "emotion_scores", "sensevoice_emotion", "language", "events",
    ]
    outputs = [httpclient.InferRequestedOutput(n) for n in out_names]

    for p in args.audio:
        path = Path(p)
        if not path.is_file():
            sys.stderr.write(f"[ERROR] 文件不存在: {p}\n")
            return 1
        wav = load_wav(str(path))
        # max_batch_size=1 的模型仍需 batch 维：shape=[1, N]
        inp = httpclient.InferInput("WAV", [1, wav.shape[0]], "FP32")
        inp.set_data_from_numpy(wav.reshape(1, -1))
        result = client.infer(args.model, inputs=[inp], outputs=outputs)
        values = {n: _decode(result.as_numpy(n).reshape(-1)[0]) for n in out_names}
        if args.text_only:
            print(values["text"])
        else:
            print(json.dumps(values, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
