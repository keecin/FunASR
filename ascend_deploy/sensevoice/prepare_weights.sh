#!/usr/bin/env bash
# Download SenseVoice + emotion2vec weights into a local directory (NOT into
# model_repo) and create the relative model symlinks required by model_repo.
# Layout: <dest>/<org>/<name>, e.g. sensevoice_models/iic/SenseVoiceSmall
#         and sensevoice_models/iic/emotion2vec_plus_large.
# Run `bash prepare_weights.sh --help` for all options.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
DEST="$HERE/sensevoice_models"
FORCE=0
MODEL_ID="iic/SenseVoiceSmall"
MODEL_NAME="SenseVoiceSmall"
EMOTION_MODEL_ID="iic/emotion2vec_plus_large"
EMOTION_MODEL_NAME="emotion2vec_plus_large"

usage() {
    cat <<'EOF'
Download SenseVoice and emotion2vec weights into a local directory
(default: <repo>/sensevoice_models/<org>/<name>), then create relative model
symlinks under model_repo so Triton can load them.

Models:
  ASR     : iic/SenseVoiceSmall
  Emotion : iic/emotion2vec_plus_large  (used for the API emotion field)

Usage:
  bash prepare_weights.sh [OPTIONS]

Options:
  --dest DIR               weight root (default: <repo>/sensevoice_models)
  --model-id REPO          SenseVoice repo id (default: iic/SenseVoiceSmall)
  --name NAME              SenseVoice local dir / symlink name (default: SenseVoiceSmall)
  --emotion-model-id REPO  emotion2vec repo id (default: iic/emotion2vec_plus_large)
  --emotion-name NAME      emotion2vec local dir / symlink name (default: emotion2vec_plus_large)
  --force                  re-download even if a model dir already exists
  -h, --help               show this help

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
        --emotion-model-id) require_value "$@"; EMOTION_MODEL_ID=$2; shift 2 ;;
        --emotion-name) require_value "$@"; EMOTION_MODEL_NAME=$2; shift 2 ;;
        --force) FORCE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        -*) die "unknown option: $1 (use --help)" ;;
        *) die "unexpected argument: $1 (use --help)" ;;
    esac
done

# Keep the ModelScope org layer: <dest>/<org>/<name>.
resolve_dir() {
    local id="$1" name="$2" org=""
    if [[ "$id" == */* ]]; then
        org="${id%%/*}"
    fi
    if [ -n "$org" ]; then
        echo "$DEST/$org/$name"
    else
        echo "$DEST/$name"
    fi
}

download_model() {
    local id="$1" name="$2" dir="$3"
    mkdir -p "$(dirname "$dir")"
    if [ -d "$dir" ] && [ -n "$(ls -A "$dir" 2>/dev/null)" ] && [ "$FORCE" -ne 1 ]; then
        echo "[skip] $name already exists ($dir); use --force to re-download"
        return 0
    fi
    echo "[download] $id -> $dir"
    MODEL_ID="$id" MODEL_DIR="$dir" python3 - <<'PY'
import os
from modelscope import snapshot_download

snapshot_download(
    os.environ["MODEL_ID"],
    local_dir=os.environ["MODEL_DIR"],
)
PY
}

check_files() {
    local dir="$1"; shift
    for f in "$@"; do
        if [ ! -e "$dir/$f" ]; then
            die "missing $f under $dir (download incomplete?)"
        fi
    done
}

link_model() {
    local repo_model="$1" name="$2" target="$3"
    local link_dir="$HERE/model_repo/$repo_model/1/iic"
    mkdir -p "$link_dir"
    local link="$link_dir/$name"
    if [ -e "$link" ] || [ -L "$link" ]; then
        echo "[skip] $link exists -> $(readlink "$link" 2>/dev/null || echo '<real dir>')"
        return 0
    fi
    ln -sr "$target" "$link"
    echo "[prepare_weights] linked $link -> $(readlink "$link")"
}

SENSEVOICE_DIR="$(resolve_dir "$MODEL_ID" "$MODEL_NAME")"
EMOTION_DIR="$(resolve_dir "$EMOTION_MODEL_ID" "$EMOTION_MODEL_NAME")"

echo "[prepare_weights] dest=$DEST force=$FORCE"
echo "[prepare_weights] sensevoice_dir=$SENSEVOICE_DIR"
echo "[prepare_weights] emotion2vec_dir=$EMOTION_DIR"

download_model "$MODEL_ID" "$MODEL_NAME" "$SENSEVOICE_DIR"
check_files "$SENSEVOICE_DIR" \
    model.pt config.yaml am.mvn chn_jpn_yue_eng_ko_spectok.bpe.model tokens.json

download_model "$EMOTION_MODEL_ID" "$EMOTION_MODEL_NAME" "$EMOTION_DIR"
check_files "$EMOTION_DIR" model.pt config.yaml tokens.txt

for m in feature_extractor sensevoice decode; do
    link_model "$m" "$MODEL_NAME" "$SENSEVOICE_DIR"
done
link_model emotion2vec "$EMOTION_MODEL_NAME" "$EMOTION_DIR"

echo "[prepare_weights] done"
