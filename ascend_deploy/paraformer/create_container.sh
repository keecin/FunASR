#!/usr/bin/env bash
# 创建（并可选进入）Paraformer Ascend 容器。
# 在 DATA_DIR 下解压发布包后执行；DATA_DIR 挂载到容器 /data，容器内路径与宿主机一致。
# 容器以 --privileged 启动，全部 /dev/davinciN 可见；具体用哪张卡在
# model_repo/<comp>/config.pbtxt 的 parameters.device_ids 中配置。
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CONTAINER_NAME="${CONTAINER_NAME:-paraformer}"
IMAGE="${IMAGE:-tritonserver-ascend:910c-v3}"
DATA_DIR="${DATA_DIR:-/data}"
WORKDIR="${WORKDIR:-}"
FORCE=0

usage() {
    cat <<'USAGE'
创建 Paraformer Ascend 容器。

用法:
  bash create_container.sh [--name NAME] [--image IMAGE] [--force]

默认:
  name  = paraformer
  image = tritonserver-ascend:910c-v3   (910B: tritonserver-ascend:910b-v3)

挂载:
  DATA_DIR (默认 /data) -> /data
  /usr/local/Ascend/driver -> /usr/local/Ascend/driver
工作目录:
  /data/<发布包相对路径>（例如 /data/paraformer）

示例:
  mkdir -p /data/paraformer
  tar -xzf paraformer.tar.gz -C /data/paraformer --strip-components=1
  cd /data/paraformer && bash create_container.sh
USAGE
}

die() { echo "error: $*" >&2; exit 2; }
require_value() { [ $# -ge 2 ] || die "$1 requires a value"; }

while [ $# -gt 0 ]; do
    case "$1" in
        --name) require_value "$@"; CONTAINER_NAME=$2; shift 2 ;;
        --image) require_value "$@"; IMAGE=$2; shift 2 ;;
        --force) FORCE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown option: $1 (use --help)" ;;
    esac
done

command -v docker >/dev/null 2>&1 || die "docker not found"
mkdir -p "$DATA_DIR"
if [ -z "$WORKDIR" ]; then
    case "$HERE" in
        "$DATA_DIR"/*) WORKDIR="/data/${HERE#"$DATA_DIR"/}" ;;
        *) WORKDIR="/data/$(basename "$HERE")" ;;
    esac
fi
case "$HERE" in
    "$DATA_DIR"/*) : ;;
    *) echo "[create_container] warning: 发布包不在 DATA_DIR=$DATA_DIR 下，容器内可能看不到 $HERE" >&2 ;;
esac
docker image inspect "$IMAGE" >/dev/null 2>&1 || {
    echo "error: 镜像不存在: $IMAGE" >&2
    echo "       请先从 https://gitcode.com/Ascend-SACT/tritonserver-ascend 获取镜像并 docker load" >&2
    exit 2
}
if docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
    if [ "$FORCE" = "1" ]; then
        echo "[create_container] removing existing container: $CONTAINER_NAME"
        docker rm -f "$CONTAINER_NAME" >/dev/null
    else
        die "容器已存在: $CONTAINER_NAME (用 --name 或 --force)"
    fi
fi

echo "[create_container] name=$CONTAINER_NAME image=$IMAGE"
echo "[create_container] data=$DATA_DIR -> /data"
echo "[create_container] workdir=$WORKDIR"

cid=$(docker run -itd --name "$CONTAINER_NAME" \
    --privileged \
    --network host --ipc=host --shm-size=16g \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v "$DATA_DIR:/data" \
    -w "$WORKDIR" \
    "$IMAGE" bash)
echo "[create_container] started: $cid"

if [ -t 0 ] && [ -t 1 ]; then
    exec docker exec -it "$CONTAINER_NAME" bash
else
    echo "[create_container] enter with: docker exec -it $CONTAINER_NAME bash"
fi
