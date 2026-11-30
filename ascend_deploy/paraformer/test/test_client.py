#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paraformer HTTP 客户端（AutoModel 形状输出）。

用法:
  python3 test/test_client.py <wav> --model pipeline_asr --url 127.0.0.1:8600
"""
import argparse
import base64
import json
import time

import requests


def infer(url, model, wav, batch_size=1):
    raw = open(wav, "rb").read()
    b64 = base64.b64encode(raw).decode()
    payload = {"inputs": [{"name": "audio", "shape": [batch_size, 1],
                           "datatype": "BYTES", "data": [b64] * batch_size}]}
    t0 = time.time()
    r = requests.post("http://%s/v2/models/%s/infer" % (url, model),
                      json=payload, timeout=900)
    dt = time.time() - t0
    if r.status_code != 200:
        raise RuntimeError("HTTP %s: %s" % (r.status_code, r.text[:800]))
    out = r.json()["outputs"][0]["data"][0]
    if isinstance(out, str):
        try:
            out = base64.b64decode(out).decode("utf-8")
        except Exception:
            pass
    data = json.loads(out)
    # 兼容 list（AutoModel 形状）与 dict（旧格式）
    if isinstance(data, list):
        data = data[0] if data else {}
    return data, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--model", default="pipeline_asr",
                    choices=["pipeline_asr", "pipeline_asr_spk"])
    ap.add_argument("--url", default="127.0.0.1:8600")
    ap.add_argument("--batch-size", type=int, default=1)
    args = ap.parse_args()

    res, dt = infer(args.url, args.model, args.wav, args.batch_size)
    si = res.get("sentence_info") or res.get("sentences") or []
    print("model=%s batch=%d elapsed=%.2fs" % (args.model, args.batch_size, dt))
    print("key=%s" % res.get("key"))
    print("text:", res.get("text", ""))
    print("timestamps=%d" % len(res.get("timestamp") or []))
    print("sentences=%d speakers=%s" % (
        len(si), sorted({s.get("spk", -1) for s in si})))
    for s in si:
        print("  spk=%s [%s-%s] %s" % (
            s.get("spk"), s.get("start"), s.get("end"), s.get("text", "")))


if __name__ == "__main__":
    main()
