# test

SenseVoice Triton 部署的测试脚本与测试音频。

依赖（numpy/soundfile/soxr/tritonclient）已随容器提供，无需额外安装。

## 测试音频

| 文件 | 时长 | 说明 |
|------|------|------|
| `long.wav` | 8s | 中文短音频（16k 单声道） |
| `tts.wav` | ~58.6s | 中文长音频（16k 单声道，TTS 合成） |

## 用法

先启动服务（默认 http 8700）：

```bash
cd .. && ./start_server.sh
```

再发送音频（在 `test/` 目录下执行）：

```bash
python3 test_client.py long.wav
python3 test_client.py tts.wav
python3 test_client.py long.wav --url 127.0.0.1:8700
python3 test_client.py long.wav --text-only
```

输出示例：

```json
{"text": "富士康在印度工厂出现大规模感染，目前工厂产量已下降超50%。", "emotion": "NEUTRAL", "language": "zh", "events": "speech"}
```

- `emotion`：SenseVoice 情感标签（HAPPY/SAD/ANGRY/NEUTRAL/...）；
- `language`：识别出的语种（zh/en/yue/ja/ko/...）；
- `events`：事件标签（speech/laughter/applause/bgm/...）。
