#!/usr/bin/env bash
# 启动 Paraformer TritonServer（PyTorch/NPU 形态，ensemble 流水线）。
# 默认无说话人；--with-spk 启用说话人。Triton 前台运行，日志输出到终端。
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODEL_REPO="$HERE/model_repo"

# ---- 默认参数（可用命令行参数覆盖）----
export OMP_NUM_THREADS=1
WITH_SPK=0
HTTP_PORT=8600
GRPC_PORT=8601
METRICS_PORT=8602

usage() {
    cat <<EOF
用法: $(basename "$0") [选项]

默认（无说话人）加载 vad/asr/punc + pipeline_asr。

选项:
  --with-spk             改为加载 vad/asr/punc/spk + pipeline_asr_spk（带说话人）
  --http-port PORT       HTTP 端口（默认 ${HTTP_PORT}）
  --grpc-port PORT       gRPC 端口（默认 ${GRPC_PORT}）
  --metrics-port PORT    Metrics 端口（默认 ${METRICS_PORT}）
  -h, --help             显示帮助

示例:
  $(basename "$0")
  $(basename "$0") --with-spk
  $(basename "$0") --with-spk --http-port 8600 --grpc-port 8601 --metrics-port 8602
EOF
}

need_val() { [ $# -ge 2 ] || { echo "error: $1 requires a value" >&2; exit 2; }; }

while [ $# -gt 0 ]; do
    case "$1" in
        --with-spk) WITH_SPK=1 ;;
        --http-port) need_val "$@"; HTTP_PORT=$2; shift ;;
        --grpc-port) need_val "$@"; GRPC_PORT=$2; shift ;;
        --metrics-port) need_val "$@"; METRICS_PORT=$2; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown option: $1 (use --help)" >&2; exit 2 ;;
    esac
    shift
done

source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true

# 模型资产（权重/ONNX/软链）由 prepare_weights.sh 负责，本脚本只负责启动服务。
if [ "$WITH_SPK" = "1" ]; then
    MODELS="vad asr punc spk pipeline_asr_spk"
    WARM_MODELS="pipeline_asr_spk"
else
    MODELS="vad asr punc pipeline_asr"
    WARM_MODELS="pipeline_asr"
fi
LOAD_ARGS=""
for m in $MODELS; do
    LOAD_ARGS="$LOAD_ARGS --load-model=$m"
done

echo "[start_server] with_spk=$WITH_SPK ports=$HTTP_PORT/$GRPC_PORT/$METRICS_PORT"
echo "[start_server] load models: $MODELS"

# Triton 前台运行（日志输出到终端）；就绪后由后台子进程做一次预热，不占用前台。
(
    code=""
    for _ in $(seq 1 180); do
        code=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${HTTP_PORT}/v2/health/ready" || true)
        [ "$code" = "200" ] && break
        sleep 2
    done
    if [ "${code:-}" = "200" ]; then
        cd "$HERE" || exit 0
        python3 "$HERE/tools/warmup.py" --url "127.0.0.1:$HTTP_PORT" --models "$WARM_MODELS" || true
        echo "服务已就绪: http://127.0.0.1:$HTTP_PORT  (with_spk=$WITH_SPK)"
    else
        echo "[warmup] server NOT READY after 360s, skip warmup" >&2
    fi
) &

exec /opt/tritonserver/bin/tritonserver \
    --model-repository="$MODEL_REPO" \
    --http-port="$HTTP_PORT" --grpc-port="$GRPC_PORT" --metrics-port="$METRICS_PORT" \
    --model-control-mode=explicit $LOAD_ARGS
