#!/usr/bin/env bash
# 部署环境检查/巡检（容器内执行）：打印 python/版本/NPU/ONNX providers 与权重/ONNX 清单。
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)

source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true

echo "== python"
python3 -V

echo "== 版本与设备"
python3 - <<'PY'
import torch, torch_npu, onnxruntime as ort, funasr
print("torch      ", torch.__version__)
print("torch_npu  ", torch_npu.__version__)
print("onnxruntime", ort.__version__)
print("funasr     ", funasr.__version__)
print("npu_count  ", torch.npu.device_count())
print("providers  ", ort.get_available_providers())
PY

echo "== PyTorch 权重（paraformer_weights/models-pytorch/iic）"
for d in "$REPO"/paraformer_weights/models-pytorch/iic/*/; do
    [ -d "$d" ] || continue
    echo -n "$(basename "$d"): "
    ls "$d" 2>/dev/null | head -4 | tr '\n' ' '
    echo
done

echo "== ONNX 模型（paraformer_weights/models-onnx/iic）"
found=0
for f in "$REPO"/paraformer_weights/models-onnx/iic/*/model.onnx; do
    [ -f "$f" ] || continue
    echo "$f"
    found=1
done
[ "$found" = "1" ] || echo "(未找到，请先运行 bash prepare_weights.sh)"

echo "== 完成"
