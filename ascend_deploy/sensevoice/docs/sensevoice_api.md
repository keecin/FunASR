# SenseVoice API 使用文档

本服务基于 TritonServer 提供 SenseVoice 推理，推荐直接调用 ensemble 流水线
`sensevoice_pipeline`，一次请求完成「特征提取 → 声学模型 → 解码」并返回
文本、情感、语种与事件标签。

## 1. 服务信息

| 项 | 值 |
|----|----|
| 协议 | HTTP / gRPC（Triton Inference Server） |
| 默认地址 | `http://<host>:8700`（HTTP）/ `<host>:8701`（gRPC） |
| 模型名 | `sensevoice_pipeline` |
| 输入 | `WAV`，`FP32`，shape `[1, N]` |
| 输出 | `text`、`emotion`、`emotion_scores`、`sensevoice_emotion`、`language`、`events`，`BYTES`，shape `[1, 1]` |
| 批处理 | 单条（`max_batch_size=1`），每条请求音频长度可变 |

## 2. 调用地址

| 用途 | HTTP 接口 |
|------|-----------|
| 推理 | `POST /v2/models/sensevoice_pipeline/infer` |
| 服务就绪 | `GET /v2/health/ready` |
| 模型就绪 | `GET /v2/models/sensevoice_pipeline/ready` |
| 模型元数据 | `GET /v2/models/sensevoice_pipeline` |
| 服务元数据 | `GET /v2` |

## 3. 输入要求

- 音频采样率 **16000 Hz**，单声道；
- 数据类型 **float32**，取值范围约 `[-1, 1]`；
- 发送时需带 batch 维：`shape = [1, N]`（N 为采样点数）；
- 非 16k 音频请在客户端先重采样。

## 4. 输出字段

| 名称 | 类型 | 说明 |
|------|------|------|
| `text` | UTF-8 字符串 | 转写文本（已去除 `<|...|>` 标签） |
| `emotion` | 字符串 | **emotion2vec_plus_large** 情感标签（top1），见下表 |
| `emotion_scores` | 字符串 | emotion2vec 各类别置信度 JSON，如 `{"NEUTRAL":1.0,"ANGRY":2.2e-13,...}` |
| `sensevoice_emotion` | 字符串 | SenseVoice 内置情感标签（对照用，可能为空） |
| `language` | 字符串 | 识别语种：`zh/en/yue/ja/ko/...`，无法判断时为空 |
| `events` | 字符串 | 事件标签，逗号分隔：`speech/laughter/applause/bgm/cry/...` |

情感标签（`emotion`，来自 emotion2vec_plus_large）：

```
ANGRY, DISGUSTED, FEARFUL, HAPPY, NEUTRAL, OTHER, SAD, SURPRISED, UNKNOWN
```

> `emotion` 与 SenseVoice 同一次请求并行得到：ASR 分支出 `text/language/events` 和内置
> `sensevoice_emotion`，emotion2vec 分支出 `emotion/emotion_scores`。

## 5. Python 示例（HTTP）

依赖：`numpy`、`soundfile`、`tritonclient[http]`（容器内一般已预装）。

```python
import numpy as np
import soundfile as sf
import tritonclient.http as httpclient

URL = "127.0.0.1:8700"
MODEL = "sensevoice_pipeline"

def load_wav(path, sr=16000):
    audio, orig_sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if orig_sr != sr:
        import soxr
        audio = soxr.resample(audio, orig_sr, sr)
    return np.asarray(audio, dtype=np.float32).reshape(-1)

client = httpclient.InferenceServerClient(url=URL)
assert client.is_server_ready()

wav = load_wav("test/long.wav")
inp = httpclient.InferInput("WAV", [1, wav.shape[0]], "FP32")
inp.set_data_from_numpy(wav.reshape(1, -1))

out_names = ["text", "emotion", "emotion_scores", "sensevoice_emotion", "language", "events"]
outputs = [httpclient.InferRequestedOutput(n) for n in out_names]
result = client.infer(MODEL, inputs=[inp], outputs=outputs)

for n in out_names:
    print(n, result.as_numpy(n).reshape(-1)[0].decode("utf-8"))
```

输出示例：

```json
{"text": "富士康在印度工厂出现大规模感染，目前工厂产量已下降超50%。", "emotion": "NEUTRAL", "emotion_scores": "{\"NEUTRAL\": 1.0, \"ANGRY\": 2.2e-13, ...}", "sensevoice_emotion": "NEUTRAL", "language": "zh", "events": "speech"}
```

## 6. 原始 HTTP 请求体

若自行构造 HTTP 请求（如非 Python 客户端），请求 JSON 结构如下：

```json
{
  "inputs": [
    {
      "name": "WAV",
      "shape": [1, 16000],
      "datatype": "FP32",
      "data": [0.0, 0.01, -0.02, "..."]
    }
  ],
  "outputs": [
    {"name": "text"},
    {"name": "emotion"},
    {"name": "emotion_scores"},
    {"name": "sensevoice_emotion"},
    {"name": "language"},
    {"name": "events"}
  ]
}
```

返回 JSON 结构：

```json
{
  "model_name": "sensevoice_pipeline",
  "outputs": [
    {"name": "text", "datatype": "BYTES", "shape": [1, 1], "data": ["..."]},
    {"name": "emotion", "datatype": "BYTES", "shape": [1, 1], "data": ["NEUTRAL"]},
    {"name": "emotion_scores", "datatype": "BYTES", "shape": [1, 1], "data": ["{\"NEUTRAL\":1.0,...}"]},
    {"name": "sensevoice_emotion", "datatype": "BYTES", "shape": [1, 1], "data": ["NEUTRAL"]},
    {"name": "language", "datatype": "BYTES", "shape": [1, 1], "data": ["zh"]},
    {"name": "events", "datatype": "BYTES", "shape": [1, 1], "data": ["speech"]}
  ]
}
```

> `BYTES` 输出在 JSON 中以字符串数组返回，各项实际长度为 1。

## 7. gRPC 调用（可选）

使用 `tritonclient.grpc`，输入/输出名与 HTTP 一致：

```python
import tritonclient.grpc as grpcclient

client = grpcclient.InferenceServerClient(url="127.0.0.1:8701")
inp = grpcclient.InferInput("WAV", [1, wav.shape[0]], "FP32")
inp.set_data_from_numpy(wav.reshape(1, -1))
result = client.infer("sensevoice_pipeline", inputs=[inp], outputs=outputs)
```

## 8. 错误处理

- 请求错误（音频长度不合法、输入名/类型不对等）时，HTTP 返回非 200，body 含
  Triton 错误信息；
- 服务未就绪时先检查 `/v2/health/ready` 与模型 `/ready`；
- 单请求只支持一条音频；批量场景请在客户端并发请求。
