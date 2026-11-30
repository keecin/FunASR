# Paraformer Triton API 使用手册

> 发布包：`paraformer.tar.gz`
> 服务：`pipeline_asr`（无说话人）/ `pipeline_asr_spk`（带说话人）
> 协议：Triton KServe v2 HTTP

> 说明：文中示例命令与相对路径默认在发布包根目录（如 `/data/paraformer`）下执行。

## 1. 通用约定

| 项 | 说明 |
|---|---|
| Base URL | `http://<host>:8600`（HTTP 端口可配置） |
| 推理接口 | `POST /v2/models/<模型名>/infer` |
| 请求格式 | JSON，`Content-Type: application/json` |
| 输入 | `audio`，`datatype: BYTES`，`shape: [1, 1]`，`data[0]` 为 WAV 文件字节的 base64 |
| 输出 | `outputs[0].data[0]`，JSON 字符串（可能为 base64 包装） |
| 超时建议 | 长音频建议客户端超时 ≥ 600s |

> `max_batch_size` 固定为 1，请求 shape 必须是 `[1, 1]`，一次请求携带一条音频。

## 2. 模型选择

| 场景 | 模型名 | 链路 | 输出 |
|---|---|---|---|
| 无说话人 | `pipeline_asr` | vad → asr → punc | 文本、时间戳、分句 |
| 带说话人 | `pipeline_asr_spk` | vad → asr → punc → spk | 文本、时间戳、分句、说话人 |

`pipeline_asr` 仅在默认（无说话人）模式可用；`pipeline_asr_spk` 仅在服务端以 `--with-spk`
启动时可用。即同一时刻只提供其中一条 ensemble。

## 3. 健康检查

```http
GET /v2/health/ready
GET /v2/health/live
```

返回 `200` 表示就绪/存活；启动与预热期间可能返回非 200，客户端应等待或重试。

## 4. 推理接口

### 4.1 请求

```http
POST /v2/models/pipeline_asr/infer
Content-Type: application/json
```

```json
{
  "inputs": [
    {
      "name": "audio",
      "shape": [1, 1],
      "datatype": "BYTES",
      "data": ["<WAV 文件字节的 base64>"]
    }
  ]
}
```

### 4.2 响应

```json
{
  "model_name": "pipeline_asr",
  "model_version": "1",
  "outputs": [
    {
      "name": "result",
      "datatype": "BYTES",
      "shape": [1, 1],
      "data": ["<JSON 字符串或 base64 包装的 JSON>"]
    }
  ]
}
```

`pipeline_asr` 的 `data[0]` 解码后：

```json
[
  {
    "key": "audio",
    "text": "完整识别文本",
    "timestamp": [[0, 1200], [1200, 2600]],
    "sentences": [
      {"start": 0, "end": 1200, "text": "第一句"},
      {"start": 1200, "end": 2600, "text": "第二句"}
    ]
  }
]
```

`pipeline_asr_spk` 的 `data[0]` 解码后：

```json
[
  {
    "key": "audio",
    "text": "完整识别文本",
    "timestamp": [[0, 1200], [1200, 2600]],
    "sentence_info": [
      {"start": 0, "end": 1200, "text": "第一句", "spk": 0},
      {"start": 1200, "end": 2600, "text": "第二句", "spk": 1}
    ]
  }
]
```

### 4.3 输出字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `key` | string | 固定为 `audio` |
| `text` | string | 完整识别文本 |
| `timestamp` | array | 全局时间戳 `[[start_ms, end_ms], ...]` |
| `sentences` | array | `pipeline_asr` 分句：`start`/`end`/`text` |
| `sentence_info` | array | `pipeline_asr_spk` 分句：`start`/`end`/`text`/`spk` |
| `spk` | int | 说话人编号，从 0 开始 |

## 5. 错误响应

```json
{"error": "错误描述"}
```

| HTTP | 常见原因 |
|---|---|
| 400 | 请求体格式错误、`shape`/`datatype` 不对、base64 非法 |
| 404 | 模型名不存在（检查是否以 `--with-spk` 启动） |
| 503 | 模型未就绪（启动/预热未完成） |
| 500 | 推理失败（音频损坏、显存不足、模型异常等） |

## 6. 调用示例

### 6.1 curl

```bash
B64=$(base64 -w0 test/samples/asr_example.wav)
cat > /tmp/asr_req.json <<EOF
{"inputs":[{"name":"audio","shape":[1,1],"datatype":"BYTES","data":["$B64"]}]}
EOF

curl -s -X POST http://127.0.0.1:8600/v2/models/pipeline_asr/infer \
  -H 'Content-Type: application/json' \
  --data-binary @/tmp/asr_req.json -o /tmp/asr_resp.json

python3 - <<'PY'
import base64, json
r = json.load(open('/tmp/asr_resp.json'))
d = r['outputs'][0]['data'][0]
try:
    d = base64.b64decode(d).decode('utf-8')
except Exception:
    pass
print(json.dumps(json.loads(d), ensure_ascii=False, indent=2))
PY
```

### 6.2 Python

```python
import base64
import json
import requests

audio = open("test/samples/asr_example.wav", "rb").read()
payload = {
    "inputs": [{
        "name": "audio",
        "shape": [1, 1],
        "datatype": "BYTES",
        "data": [base64.b64encode(audio).decode()],
    }]
}
r = requests.post(
    "http://127.0.0.1:8600/v2/models/pipeline_asr/infer",
    json=payload, timeout=900,
)
r.raise_for_status()
out = r.json()["outputs"][0]["data"][0]
try:
    out = base64.b64decode(out).decode("utf-8")
except Exception:
    pass
print(json.dumps(json.loads(out), ensure_ascii=False, indent=2))
```

### 6.3 包内客户端

```bash
# 无说话人
python3 test/test_client.py test/samples/asr_example.wav \
  --model pipeline_asr --url 127.0.0.1:8600
# 带说话人
python3 test/test_client.py test/samples/test_multi.wav \
  --model pipeline_asr_spk --url 127.0.0.1:8600
```

## 7. 性能与指标

- `test/benchmark.py` 输出 `requests / success / failed / req/s / p50 / p95 / p99 / audio_s_per_s`；
- Triton 指标端口默认 `8602`，可访问 `http://<host>:8602/metrics`；
- 闭环并发数不等于 TPS，容量评估建议结合开环压测。
