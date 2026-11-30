# test

Paraformer Triton 部署的测试脚本与样例音频。

依赖（numpy/requests 等）已随镜像提供，无需额外安装。

## 测试音频

| 文件 | 说明 |
|------|------|
| `samples/asr_example.wav` | 中文短音频（16k 单声道） |
| `samples/cross.wav` | 中文典型音频（压测默认） |
| `samples/test_multi.wav` | 多人对话音频（验证说话人分离） |

## 功能验证

先启动服务（默认 http 8600）。无说话人部署用 `pipeline_asr`，带说话人部署用 `pipeline_asr_spk`。

```bash
# 无说话人
python3 test/test_client.py test/samples/asr_example.wav \
  --model pipeline_asr --url 127.0.0.1:8600

# 带说话人（需服务端以 --with-spk 启动）
python3 test/test_client.py test/samples/test_multi.wav \
  --model pipeline_asr_spk --url 127.0.0.1:8600
```

输出示例（无说话人）：

```
model=pipeline_asr batch=1 elapsed=0.35s
key=audio
text: 今天是星期一，天气很好。
timestamps=12
sentences=3 speakers=[-1]
```

带说话人时 `speakers` 会列出识别到的说话人编号（从 0 开始），并逐句打印 `spk`。

## 性能压测

```bash
python3 test/benchmark.py --url 127.0.0.1:8600 --model pipeline_asr \
  --audio test/samples/cross.wav --concurrency 40 --duration 60
```

输出 `requests / success / failed / req/s / p50 / p95 / p99 / audio_s_per_s`。
带说话人压测把 `--model` 改为 `pipeline_asr_spk`。
