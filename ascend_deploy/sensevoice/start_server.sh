#!/bin/bash
# 启动 TritonServer（SenseVoice PyTorch/NPU 形态）。
# 参考 /home/paraformer/cars-paraformer/start_server.sh。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

HTTP_PORT=8700
GRPC_PORT=8701
METRICS_PORT=8702

usage() {
    cat <<'EOF'
Start the SenseVoice TritonServer (PyTorch/NPU).

Usage:
  ./start_server.sh [OPTIONS]

Options:
  --http-port PORT       HTTP port      (default: 8700)
  --grpc-port PORT       gRPC port      (default: 8701)
  --metrics-port PORT    Metrics port   (default: 8702)
  -h, --help             show this help

Examples:
  ./start_server.sh
  ./start_server.sh --http-port 8830 --grpc-port 8831 --metrics-port 8832
EOF
}

die() { echo "error: $*" >&2; exit 2; }
require_value() { [ $# -ge 2 ] || die "$1 requires a value"; }

while [ $# -gt 0 ]; do
    case "$1" in
        --http-port) require_value "$@"; HTTP_PORT=$2; shift 2 ;;
        --grpc-port) require_value "$@"; GRPC_PORT=$2; shift 2 ;;
        --metrics-port) require_value "$@"; METRICS_PORT=$2; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown option: $1 (use --help)" ;;
    esac
done

export OMP_NUM_THREADS=1

if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

exec /opt/tritonserver/bin/tritonserver \
    --model-repository "${SCRIPT_DIR}/model_repo/" \
    --http-port="${HTTP_PORT}" \
    --grpc-port="${GRPC_PORT}" \
    --metrics-port="${METRICS_PORT}"
