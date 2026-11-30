#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paraformer 并发压测（闭环：固定并发，持续发送，统计吞吐与时延）。

用法:
  python3 test/benchmark.py --url 127.0.0.1:8600 --model pipeline_asr \
      --concurrency 40 --duration 60
  python3 test/benchmark.py --audio /path/to.wav --concurrency 16 --duration 30

输出:
  requests / failed / req/s / p50 / p95 / p99 / audio_s_per_s
"""
import argparse
import base64
import os
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor

import requests


def audio_duration(path):
    with wave.open(path, "rb") as w:
        return w.getnframes() / float(w.getframerate())


def load_payload(path, batch_size=1):
    raw = open(path, "rb").read()
    b64 = base64.b64encode(raw).decode()
    return {"inputs": [{"name": "audio", "shape": [batch_size, 1],
                        "datatype": "BYTES", "data": [b64] * batch_size}]}


def one(url, model, payload, timeout):
    t0 = time.time()
    r = requests.post("http://%s/v2/models/%s/infer" % (url, model),
                      json=payload, timeout=timeout)
    dt = time.time() - t0
    if r.status_code != 200:
        raise RuntimeError("HTTP %s: %s" % (r.status_code, r.text[:300]))
    return dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="127.0.0.1:8600")
    ap.add_argument("--model", default="pipeline_asr")
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--audio", default=os.path.join(
        repo, "test", "samples", "cross.wav"))
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=40)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--warmup", type=int, default=8,
                    help="压测前预热请求数（覆盖各实例）")
    ap.add_argument("--timeout", type=float, default=600.0)
    a = ap.parse_args()

    dur_audio = audio_duration(a.audio)
    payload = load_payload(a.audio, a.batch_size)

    print("warmup %d requests ..." % a.warmup, flush=True)
    for _ in range(a.warmup):
        one(a.url, a.model, payload, a.timeout)

    lat, errs = [], []
    lock = threading.Lock()
    stop = time.time() + a.duration

    def worker():
        local = []
        while time.time() < stop:
            try:
                local.append(one(a.url, a.model, payload, a.timeout))
            except Exception as e:  # noqa: BLE001
                with lock:
                    errs.append(str(e))
                break
        with lock:
            lat.extend(local)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        list(ex.map(lambda _: worker(), range(a.concurrency)))
    elapsed = time.time() - t0

    lat.sort()
    n = len(lat)
    ok = n
    fail = len(errs)
    total = ok + fail

    def pct(p):
        return lat[min(int(n * p), n - 1)] if n else 0.0

    print("audio=%.2fs batch=%d concurrency=%d duration=%.0fs"
          % (dur_audio, a.batch_size, a.concurrency, a.duration))
    print("requests=%d success=%d failed=%d req/s=%.2f"
          % (total, ok, fail, ok / elapsed if elapsed else 0))
    print("p50=%.3fs p95=%.3fs p99=%.3fs"
          % (pct(0.50), pct(0.95), pct(0.99)))
    print("audio_s_per_s=%.1f"
          % (ok * dur_audio * a.batch_size / elapsed if elapsed else 0))
    if errs:
        print("first_error: %s" % errs[0])


if __name__ == "__main__":
    main()
