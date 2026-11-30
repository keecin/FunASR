#!/usr/bin/env bash
# Download SenseVoice weights into a local directory (NOT into model_repo)
# and create the relative model symlinks required by model_repo.
# Layout: <dest>/<org>/<name>, e.g. sensevoice_models/iic/SenseVoiceSmall.
# Run `bash prepare_weights.sh --help` for all options.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
DEST="$HERE/sensevoice_models"
FORCE=0
MODEL_ID="iic/SenseVoiceSmall"
MODEL_NAME="SenseVoiceSmall"
LINK_MODELS=("feature_extractor" "sensevoice" "decode")

usage() {
    cat <<'EOF'
Download SenseVoice weights (default: iic/SenseVoiceSmall) into a local
directory (default: <repo>/sensevoice_models/iic/SenseVoiceSmall), then create
relative model symlinks at model_repo/<model>/1/iic/SenseVoiceSmall so Triton
can load them.

Usage:
  bash prepare_weights.sh [OPTIONS]

Options:
  --dest DIR        weight root (default: <repo>/sensevoice_models)
  --model-id REPO   ModelScope repo id (default: iic/SenseVoiceSmall)
  --name NAME       local model dir name / symlink name (default: SenseVoiceSmall)
  --force           re-download even if the model dir already exists
  -h, --help        show this help

Examples:
  bash prepare_weights.sh
  bash prepare_weights.sh --force
  bash prepare_weights.sh --dest /data/sensevoice_models
EOF
}

die() { echo "error: $*" >&2; exit 2; }
require_value() { [ $# -ge 2 ] || die "$1 requires a value"; }

while [ $# -gt 0 ]; do
    case "$1" in
        --dest) require_value "$@"; DEST=$2; shift 2 ;;
        --model-id) require_value "$@"; MODEL_ID=$2; shift 2 ;;
        --name) require_value "$@"; MODEL_NAME=$2; shift 2 ;;
        --force) FORCE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        -*) die "unknown option: $1 (use --help)" ;;
        *) die "unexpected argument: $1 (use --help)" ;;
    esac
done

# Keep the ModelScope org layer: <dest>/<org>/<name> (e.g. iic/SenseVoiceSmall).
if [[ "$MODEL_ID" == */* ]]; then
    MODEL_ORG="${MODEL_ID%%/*}"
else
    MODEL_ORG=""
fi
if [ -n "$MODEL_ORG" ]; then
    MODEL_DIR="$DEST/$MODEL_ORG/$MODEL_NAME"
else
    MODEL_DIR="$DEST/$MODEL_NAME"
fi

mkdir -p "$(dirname "$MODEL_DIR")"
echo "[prepare_weights] dest=$DEST model=$MODEL_ID force=$FORCE"
echo "[prepare_weights] model_dir=$MODEL_DIR"

if [ -d "$MODEL_DIR" ] && [ -n "$(ls -A "$MODEL_DIR" 2>/dev/null)" ] && [ "$FORCE" -ne 1 ]; then
    echo "[skip] $MODEL_NAME already exists ($MODEL_DIR); use --force to re-download"
else
    echo "[download] $MODEL_ID -> $MODEL_DIR"
    MODEL_ID="$MODEL_ID" MODEL_DIR="$MODEL_DIR" python3 - <<'PY'
import os
from modelscope import snapshot_download

snapshot_download(
    os.environ["MODEL_ID"],
    local_dir=os.environ["MODEL_DIR"],
)
PY
fi

# Sanity check for files consumed by the Triton models.
for f in model.pt config.yaml am.mvn chn_jpn_yue_eng_ko_spectok.bpe.model tokens.json; do
    if [ ! -e "$MODEL_DIR/$f" ]; then
        die "missing $f under $MODEL_DIR (download incomplete?)"
    fi
done

# Create relative symlinks model_repo/<model>/1/iic/SenseVoiceSmall -> <dest>/<org>/<name>.
for m in "${LINK_MODELS[@]}"; do
    link_dir="$HERE/model_repo/$m/1/iic"
    mkdir -p "$link_dir"
    link="$link_dir/$MODEL_NAME"
    if [ -e "$link" ] || [ -L "$link" ]; then
        echo "[skip] $link exists -> $(readlink "$link" 2>/dev/null || echo '<real dir>')"
        continue
    fi
    ln -sr "$MODEL_DIR" "$link"
    echo "[prepare_weights] linked $link -> $(readlink "$link")"
done

echo "[prepare_weights] done"
