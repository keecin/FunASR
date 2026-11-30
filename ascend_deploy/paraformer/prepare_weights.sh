#!/usr/bin/env bash
# 准备 Paraformer 链路所需的全部模型资产（下载 + 导出 + 软链）：
#   1) 下载（或复用本地已下载的）PyTorch 权重到 <root>/models-pytorch/iic/<model_id>；
#   2) 校验各组件关键文件是否齐全；
#   3) 生成 vad/punc 的 ONNX 到 <root>/models-onnx/iic/<model_id>/model.onnx
#      （调用 tools/export_onnx.py，并把 config/tokens 等元数据复制到 onnx 目录）；
#   4) 在 model_repo/<comp>/1/iic/<model_id> 建立相对软链，指向该组件真正使用的模型目录：
#        - vad / punc：只使用 ONNX 图，软链到 <root>/models-onnx/iic/<model_id>
#        - asr / spk ：使用 PyTorch 权重，软链到 <root>/models-pytorch/iic/<model_id>
# 因此这里负责“下载 + 转 ONNX + 软链”全流程。
#
# 权重根目录布局:
#   <root>/models-pytorch/iic/<model_id>/             下载的 PyTorch 权重
#   <root>/models-onnx/iic/<model_id>/model.onnx      导出的 ONNX
#
# 注意：生成 ONNX 需要容器内环境（funasr/torch/onnxruntime）；若在无该环境的宿主机运行，
#       可加 --no-export 仅下载并建软链，稍后在容器内重跑 prepare_weights.sh（不带 --no-export）生成 ONNX。
#
# 运行 `bash prepare_weights.sh --help` 查看全部选项。
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT="$HERE/paraformer_weights"
FORCE=0
EXPORT=1

# comp=model_id；comp 对应 model_repo 下的组件目录
MODELS="vad=iic/speech_fsmn_vad_zh-cn-16k-common-pytorch"
MODELS="$MODELS,asr=iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
MODELS="$MODELS,punc=iic/punc_ct-transformer_cn-en-common-vocab471067-large"
MODELS="$MODELS,spk=iic/speech_campplus_sv_zh-cn_16k-common"

usage() {
    cat <<'EOF'
准备 Paraformer 链路模型资产（vad/asr/punc/spk）：下载/复用 PyTorch 权重、校验文件、
生成 vad/punc 的 ONNX，并在 model_repo 建立各组件所需的相对软链。

Usage:
  bash prepare_weights.sh [OPTIONS]

Options:
  --dest DIR       权重根目录（默认: <repo>/paraformer_weights）
  --force          已存在的模型目录也重新下载，并强制重新导出 ONNX
  --no-export      跳过 ONNX 生成（无 funasr/onnx 环境时用，稍后在容器内生成）
  -h, --help       显示帮助

布局:
  <dest>/models-pytorch/iic/<model_id>/       下载的 PyTorch 权重
  <dest>/models-onnx/iic/<model_id>/model.onnx       导出的 ONNX（tools/export_onnx.py 生成）
  model_repo/<comp>/1/iic/<model_id>  ->   该组件使用的目录（vad/punc 指 models-onnx，asr/spk 指 models-pytorch）

模型（comp=model_id）:
  vad = iic/speech_fsmn_vad_zh-cn-16k-common-pytorch
  asr = iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch
  punc= iic/punc_ct-transformer_cn-en-common-vocab471067-large
  spk = iic/speech_campplus_sv_zh-cn_16k-common

示例:
  bash prepare_weights.sh
  bash prepare_weights.sh --force
  bash prepare_weights.sh --dest /data/paraformer_weights

无网络环境:
  在能联网的机器执行 `bash prepare_weights.sh --dest <U盘>/paraformer_weights`（会一并生成 ONNX），
  把 paraformer_weights 整个目录拷到部署根后，在现场重跑本脚本（已存在会跳过下载/导出，只重建软链）。
EOF
}

die() { echo "error: $*" >&2; exit 2; }
require_value() { [ $# -ge 2 ] || die "$1 requires a value"; }

while [ $# -gt 0 ]; do
    case "$1" in
        --dest) require_value "$@"; ROOT=$2; shift 2 ;;
        --force) FORCE=1; shift ;;
        --no-export) EXPORT=0; shift ;;
        -h|--help) usage; exit 0 ;;
        -*) die "unknown option: $1 (use --help)" ;;
        *) die "unexpected argument: $1 (use --help)" ;;
    esac
done

PT_ROOT="$ROOT/models-pytorch"
ONNX_ROOT="$ROOT/models-onnx"
mkdir -p "$PT_ROOT/iic" "$ONNX_ROOT/iic"
echo "[prepare_weights] root=$ROOT force=$FORCE export=$EXPORT"

export PT_ROOT FORCE MODELS
python3 - <<'PY'
import os

pt_root = os.environ["PT_ROOT"]
force = os.environ["FORCE"] == "1"
org = "iic"

pairs = []
for item in os.environ["MODELS"].split(","):
    item = item.strip()
    if not item:
        continue
    comp, model_id = item.split("=", 1)
    pairs.append((comp.strip(), model_id.strip()))


def has_files(path):
    if not os.path.isdir(path):
        return False
    return any(name != ".keep" for name in os.listdir(path))


for comp, model_id in pairs:
    local_name = model_id.split("/")[-1]
    target = os.path.join(pt_root, org, local_name)
    if has_files(target) and not force:
        print(f"[skip] {comp}: {local_name} already exists ({target}); use --force to re-download")
        continue
    print(f"[download] {comp}: {model_id} -> {target}")
    try:
        from modelscope import snapshot_download
    except ImportError:
        raise SystemExit(
            "error: modelscope 未安装。请先 pip install modelscope，"
            "或在无网络环境把 paraformer_weights 目录拷到现场后重跑本脚本。"
        )
    snapshot_download(model_id, local_dir=target)
print("[prepare_weights] download done")
PY

# 校验各组件关键文件（PyTorch 权重目录）
MODELS="$MODELS" PT_ROOT="$PT_ROOT" python3 - <<'PY'
import os
import sys

pt_root = os.environ["PT_ROOT"]
required = {
    "vad": ["model.pt", "config.yaml", "am.mvn"],
    "asr": ["model.pt", "config.yaml", "am.mvn", "tokens.json", "seg_dict"],
    "punc": ["model.pt", "config.yaml", "tokens.json"],
    "spk": ["config.yaml", "campplus_cn_common.bin"],
}
ok = True
for item in os.environ["MODELS"].split(","):
    item = item.strip()
    if not item:
        continue
    comp, model_id = item.split("=", 1)
    mid = model_id.split("/")[-1]
    d = os.path.join(pt_root, "iic", mid)
    for f in required.get(comp, []):
        if not os.path.exists(os.path.join(d, f)):
            print(f"error: missing {f} under {d} (download incomplete?)", file=sys.stderr)
            ok = False
if not ok:
    sys.exit(2)
print("[prepare_weights] file check passed")
PY

# 生成 vad/punc 的 ONNX（需要 funasr/torch/onnxruntime）。
# 逐个组件判断：已存在则跳过，仅对缺失（或 --force）的组件重新导出。
VAD_NAME=speech_fsmn_vad_zh-cn-16k-common-pytorch
PUNC_NAME=punc_ct-transformer_cn-en-common-vocab471067-large

export_onnx_component() {
    local comp=$1 mid=$2
    local out="$ONNX_ROOT/iic/$mid/model.onnx"
    if [ "$FORCE" != "1" ] && [ -f "$out" ]; then
        echo "[prepare_weights] $comp ONNX 已存在，跳过（--force 可强制重导）"
        return 0
    fi
    echo "[prepare_weights] 生成 $comp ONNX -> $out"
    python3 "$HERE/tools/export_onnx.py" \
        --component "$comp" --pytorch-model-dir "$PT_ROOT" --output-dir "$ONNX_ROOT"
    # 复制运行期元数据到 onnx 目录，使其无需 model.pt 即可构建前端/分词器
    local src="$PT_ROOT/iic/$mid" dst="$ONNX_ROOT/iic/$mid" f
    for f in config.yaml configuration.json am.mvn tokens.json seg_dict jieba.c.dict jieba_usr_dict; do
        if [ -f "$src/$f" ]; then cp -f "$src/$f" "$dst/$f"; fi
    done
}

if [ "$EXPORT" = "1" ]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
    export_onnx_component vad  "$VAD_NAME"
    export_onnx_component punc "$PUNC_NAME"
else
    echo "[prepare_weights] --no-export: 跳过 ONNX 生成"
fi

# 建立 model_repo/<comp>/1/iic/<model_id> 相对软链，指向该组件真正使用的目录
for item in $(printf '%s' "$MODELS" | tr ',' ' '); do
    comp="${item%%=*}"
    model_id="${item#*=}"
    mid="${model_id##*/}"
    link_dir="$HERE/model_repo/$comp/1/iic"
    mkdir -p "$link_dir"
    link="$link_dir/$mid"
    case "$comp" in
        vad|punc) target="$ONNX_ROOT/iic/$mid" ;;       # 只使用 ONNX
        *)        target="$PT_ROOT/iic/$mid" ;;         # asr/spk 使用 PyTorch
    esac
    if [ -L "$link" ]; then
        rm -f "$link"
    elif [ -e "$link" ]; then
        echo "[skip] $link is a real directory, keep it"
        continue
    fi
    ln -sr "$target" "$link"
    echo "[prepare_weights] linked $link -> $(readlink "$link")"
done

echo "[prepare_weights] done"
echo "weight root: $ROOT"
echo "  pytorch : $PT_ROOT/iic"
echo "  models-onnx: $ONNX_ROOT/iic (由 tools/export_onnx.py 生成)"
