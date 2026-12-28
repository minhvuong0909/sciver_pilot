#!/usr/bin/env bash
# Cho Qwen2.5-VL-7B và Qwen3-VL-32B đọc cùng 30 biểu đồ trên Pod A40. Chi tiết: scripts/read_chart30.py.
# Cần đúng nhánh có sciverx/verifier/white_background.py (ảnh bị nền đen được đặt lên nền trắng cho cả hai model).
# Trước đó: giải nén chart30.zip vào outputs/ (phải có outputs/chart30/data.jsonl).
#
#   STEP=setup                   bash scripts/run_chart30.sh   tạo môi trường MỚI cho Qwen3-VL (không đụng môi trường cũ)
#   STEP=download                bash scripts/run_chart30.sh   tải Qwen3-VL-32B-FP8 (~35,5 GB) vào hf_cache
#   STEP=check                   bash scripts/run_chart30.sh   kiểm 30 ảnh, tạo đầu vào chung cho hai model
#   STEP=read  MODEL=qwen3vl_32b GPU_OK=1 bash scripts/run_chart30.sh
#   STEP=read  MODEL=qwen25vl_7b GPU_OK=1 bash scripts/run_chart30.sh
#   STEP=compare                 bash scripts/run_chart30.sh
#   STEP=sheet                   bash scripts/run_chart30.sh   tạo phiếu chấm giấu tên model (scripts/grade_chart30.py)
# GPU_OK=1 nghĩa là đã hỏi người cầm máy. Bị ngắt giữa chừng: chạy lại đúng lệnh, ảnh đã đọc được giữ nguyên.
# 32B không vừa bộ nhớ: STEP=download MODEL=qwen3vl_8b, STEP=read MODEL=qwen3vl_8b, STEP=compare B=qwen3vl_8b.
set -euo pipefail
cd "$(dirname "$0")/.."

STEP=${STEP:?Đặt STEP=setup|download|check|read|compare|sheet}
SCIVER_PY=${SCIVER_PY:-/workspace/envs/sciver/bin/python}
Q3_ENV=${Q3_ENV:-/workspace/envs/qwen3vl}
export HF_HOME=${HF_HOME:-/workspace/hf_cache} TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
S=scripts/read_chart30.py

py_for() { case "$1" in qwen25vl_7b) echo "$SCIVER_PY";; qwen3vl_32b|qwen3vl_8b) echo "$Q3_ENV/bin/python";;
  *) echo "MODEL phải là qwen25vl_7b, qwen3vl_32b hoặc qwen3vl_8b" >&2; return 2;; esac; }
need_py() { [ -x "$1" ] || { echo "Không thấy $1 (chưa chạy STEP=setup, hoặc đặt lại SCIVER_PY / Q3_ENV)" >&2; exit 2; }; }

if [ "$STEP" = read ] && [ "${GPU_OK:-}" != 1 ]; then
  echo "Bước này dùng GPU: hỏi người cầm máy trước, rồi thêm GPU_OK=1" >&2; exit 2
fi
[ -z "${MODEL:-}" ] || py_for "$MODEL" >/dev/null || exit 2
mkdir -p logs
exec > >(tee -a "logs/chart30_${STEP}_${MODEL:-all}_$(date +%Y%m%d_%H%M%S).log") 2>&1

case "$STEP" in
  setup)
    need_py "$SCIVER_PY"
    if [ -e "$Q3_ENV" ] && [ ! -f "$Q3_ENV/.chart30" ]; then
      echo "$Q3_ENV đã có và không do script này tạo; đặt Q3_ENV sang thư mục khác"; exit 2
    fi
    [ -f "$Q3_ENV/.chart30" ] || { "$SCIVER_PY" -m venv "$Q3_ENV"; touch "$Q3_ENV/.chart30"; }
    "$Q3_ENV/bin/python" -m pip install --no-cache-dir "vllm==0.11.2" "transformers==4.57.3" "pydantic>=2" pyyaml
    "$Q3_ENV/bin/python" -m pip check || echo "(pip check có cảnh báo; xem ở trên)"
    "$Q3_ENV/bin/python" -m pip freeze > logs/chart30_qwen3vl_freeze.txt
    "$Q3_ENV/bin/python" -c "import torch, vllm; assert torch.cuda.is_available(), 'torch không thấy GPU'; print('vllm', vllm.__version__, 'torch', torch.__version__)"
    ;;
  download)
    M=${MODEL:-qwen3vl_32b}; PY=$(py_for "$M"); need_py "$PY"
    df -h "$HF_HOME" || true
    echo "(df có thể không tính hạn mức của network volume: xem dung lượng còn lại trên trang RunPod)"
    "$PY" "$S" download --model "$M"
    ;;
  check)
    need_py "$SCIVER_PY"          # môi trường của pipeline: cùng bản Pillow tạo JPEG
    "$SCIVER_PY" "$S" prepare
    ;;
  read)
    PY=$(py_for "${MODEL:?Đặt MODEL=qwen25vl_7b hoặc qwen3vl_32b}"); need_py "$PY"
    HF_HUB_OFFLINE=1 "$PY" "$S" read --model "$MODEL"
    ;;
  compare)
    need_py "$SCIVER_PY"
    "$SCIVER_PY" "$S" compare --a "${A:-qwen25vl_7b}" --b "${B:-qwen3vl_32b}"
    ;;
  sheet)
    need_py "$SCIVER_PY"
    "$SCIVER_PY" scripts/grade_chart30.py make --old "${A:-qwen25vl_7b}" --new "${B:-qwen3vl_32b}"
    ;;
  *) echo "STEP không hợp lệ: $STEP"; exit 2;;
esac
