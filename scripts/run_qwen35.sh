#!/usr/bin/env bash
# Qwen3.5-9B, bản chỉ ảnh: setup | smoke | full | compare. Xem đầu configs/experiments/img_qwen35_9b_t0.yaml.
# Môi trường và model nằm ở ổ riêng của Pod (LOCAL, mặc định /root/qwen35, cần ~40 GB trống): Pod bị xóa thì mất, volume không đổi.
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=configs/experiments/img_qwen35_9b_t0.yaml
SMOKE=configs/experiments/img_qwen35_smoke_ids.txt
LOCAL=${LOCAL:-/root/qwen35}
MODEL=Qwen/Qwen3.5-9B
REV=c202236235762e1c871ad0ccb60c8ee5ba337b9a
case "$LOCAL" in /workspace*) echo "LOCAL không được nằm trong /workspace (volume chung gần đầy)"; exit 2 ;; esac
export HF_HOME="$LOCAL/hf" UV_PYTHON_INSTALL_DIR="$LOCAL/python" UV_CACHE_DIR="$LOCAL/uv_cache" TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/src"
mkdir -p logs
STEP=${1:?setup | smoke | full | compare}

if [ "$STEP" = setup ]; then
  mkdir -p "$LOCAL"
  free=$(df -BG --output=avail "$LOCAL" | tail -1 | tr -dc 0-9)
  [ "$free" -ge 40 ] || [ -x "$LOCAL/env/bin/python" ] || { echo "Ổ $LOCAL chỉ còn ${free} GB, cần 40 GB"; exit 2; }
  command -v uv >/dev/null || python3 -m pip install -q uv
  [ -x "$LOCAL/env/bin/python" ] || uv venv -q --python 3.12 "$LOCAL/env"
  uv pip install -q --python "$LOCAL/env/bin/python" -r requirements/gpu-qwen35.txt
  "$LOCAL/env/bin/python" -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL', revision='$REV'))"
  uv pip freeze --python "$LOCAL/env/bin/python" > logs/qwen35_pip_freeze.txt
  "$LOCAL/env/bin/python" -c "import torch, vllm, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"
  exit 0
fi

PY="$LOCAL/env/bin/python"
[ -x "$PY" ] || { echo "Chạy: bash scripts/run_qwen35.sh setup"; exit 2; }
export HF_HUB_OFFLINE=1   # chỉ dùng đúng bản model đã tải
export PATH="$LOCAL/env/bin:$PATH"   # vLLM gọi ninja trong môi trường này
if [ "$STEP" != compare ] && [ -n "$(git status --porcelain -- src scripts configs requirements)" ]; then
  echo "Có thay đổi chưa commit trong src/scripts/configs/requirements: commit trước khi chạy"; exit 2
fi
if [ "$STEP" != compare ] && [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
  echo "GPU đang có job khác: không chạy"; exit 2
fi
case "$STEP" in
  smoke)   "$PY" -m sciverx verify --config "$CFG" --claims "$SMOKE"
           "$PY" scripts/compare_runs.py --config "$CFG" --claims "$SMOKE" --smoke ;;
  full)    "$PY" -m sciverx verify --config "$CFG" ;;
  compare) "$PY" scripts/compare_runs.py --config "$CFG" ;;
  *) echo "STEP không hợp lệ: $STEP"; exit 2 ;;
esac
