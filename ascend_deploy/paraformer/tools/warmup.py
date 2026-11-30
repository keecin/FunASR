#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""启动预热：向指定 ensemble 发送样例音频，覆盖各实例、减少首包编译抖动。

默认只用最短的 asr_example.wav 预热（快），加 --all 覆盖 test/samples 下全部样例
（含多人/长音频，首次编译较慢）。

用法:
  python3 tools/warmup.py --url 127.0.0.1:8600 --models pipeline_asr
  python3 tools/warmup.py --url 127.0.0.1:8600 --models pipeline_asr,pipeline_asr_spk --all
"""
import argparse
import base64
import glob
import os
import time

import requests


def wait_ready(url, tries=180):
    for _ in range(tries):
        try:
            if requests.get("http://%s/v2/health/ready" % url, timeout=5).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def infer(url, model, audio, timeout):
    payload = {"inputs": [{"name": "audio", "shape": [1, 1],
                           "datatype": "BYTES",
                           "data": [base64.b64encode(audio).decode()]}]}
    t0 = time.time()
    r = requests.post("http://%s/v2/models/%s/infer" % (url, model),
                      json=payload, timeout=timeout)
    return r, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="127.0.0.1:8600")
    ap.add_argument("--models", default="pipeline_asr")
    ap.add_argument("--rounds", type=int, default=4,
                    help="每个文件的请求次数（asr 实例数为 4，默认覆盖一轮）")
    ap.add_argument("--all", action="store_true", help="使用 test/samples 下全部样例")
    ap.add_argument("--audio", default="", help="指定音频路径，逗号分隔")
    ap.add_argument("--timeout", type=float, default=600.0)
    a = ap.parse_args()

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    audio_dir = os.path.join(repo, "test", "samples")
    if a.audio.strip():
        files = [p.strip() for p in a.audio.split(",") if p.strip()]
    elif a.all:
        files = sorted(glob.glob(os.path.join(audio_dir, "*.wav")))
    else:
        short = os.path.join(audio_dir, "asr_example.wav")
        files = [short] if os.path.isfile(short) else sorted(
            glob.glob(os.path.join(audio_dir, "*.wav")))[:1]
    if not files:
        print("[warmup] no sample wav found, skip")
        return 0

    if not wait_ready(a.url):
        print("[warmup] server NOT READY")
        return 1

    models = [m.strip() for m in a.models.split(",") if m.strip()]
    for model in models:
        for f in files:
            data = open(f, "rb").read()
            for rnd in range(a.rounds):
                try:
                    r, dt = infer(a.url, model, data, a.timeout)
                    status = "OK" if r.status_code == 200 else "HTTP %s" % r.status_code
                    print("[warmup] %-18s %-16s round=%d %6.2fs %s"
                          % (model, os.path.basename(f), rnd + 1, dt, status))
                except Exception as e:  # noqa: BLE001
                    print("[warmup] %-18s %-16s round=%d error: %s"
                          % (model, os.path.basename(f), rnd + 1, e))
        print("[warmup] %s warmed up with %d file(s)" % (model, len(files)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
