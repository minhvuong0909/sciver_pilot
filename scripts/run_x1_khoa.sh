#!/usr/bin/env bash
# X1 trên máy Khoa (WSL2 + RTX 5070 Ti 16 GB, vLLM 0.10.2), temperature 1.0 — kế hoạch X1 bản 1.1.
#
# Môi trường: pip install -r requirements/gpu-sm120.txt  (xem đầu file đó), rồi pip install -e .
# Dữ liệu: data/raw/SciVer phải là CÙNG bản dữ liệu Khoa dùng cho E0 (HF commit 5695ac3, bước 0c).
# Kết quả thô của Khoa (bước 0b) phải có ở đường dẫn ghi trong b0.raw_json của config.
#
#   STEP=prep    bash scripts/run_x1_khoa.sh   # CPU: chuẩn bị 291 claim, đếm token, kiểm đối xứng (3a–3c)
#   STEP=parity  IDS=ids.txt bash scripts/run_x1_khoa.sh   # GPU: chạy thử T=0, so với Original (4b)
#   STEP=g1      bash scripts/run_x1_khoa.sh   # GPU: G1 (không có ảnh, chạy trước)
#   STEP=img     bash scripts/run_x1_khoa.sh   # GPU: IMG (sau khi 4a/4b ổn)
#   STEP=report  bash scripts/run_x1_khoa.sh   # CPU: nhập E0 làm B0, báo cáo B0 / IMG / G1
#
# Biến tùy chọn:
#   CFG=configs/experiments/x1_khoa_t1.yaml
#   MAX_RESTARTS=40          số lần khởi động lại khi engine sập (mã thoát 3)
#   EXPANDABLE_SEGMENTS=1    bật lại PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (mặc định TẮT:
#                            nghi phạm số 1 của lỗi "device not ready", kế hoạch 4a)
#
# Chạy lại đúng lệnh sau khi bị ngắt: verify tiếp tục từ chỗ dừng (theo request_hash).
set -uo pipefail
cd "$(dirname "$0")/.."

CFG=${CFG:-configs/experiments/x1_khoa_t1.yaml}
PARITY_CFG=${PARITY_CFG:-configs/experiments/x1_khoa_t0_parity.yaml}
STEP=${STEP:-prep}
MAX_RESTARTS=${MAX_RESTARTS:-40}
export VLLM_ENABLE_V1_MULTIPROCESSING=0 TOKENIZERS_PARALLELISM=false
if [ "${EXPANDABLE_SEGMENTS:-0}" = "1" ]; then
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
else
  unset PYTORCH_CUDA_ALLOC_CONF
fi

mkdir -p logs
LOG="logs/x1_khoa_${STEP}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

step() { echo; echo "=== [$(date '+%F %T')] $*"; }
env_info() {
  step "Môi trường"
  echo "nhánh: $(git rev-parse --abbrev-ref HEAD) | commit: $(git rev-parse --short HEAD) | chưa commit: $(git status --porcelain | wc -l) file"
  echo "config: $CFG | PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-<không đặt>}"
  echo "WSL/kernel: $(uname -r)"
  nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv 2>/dev/null || echo "không có nvidia-smi"
  python -c "import importlib.metadata as m
for p in ('vllm','torch','transformers'):
    try: print(p, m.version(p))
    except Exception: print(p, 'chưa cài')"
}

# verify với khởi động lại: mã 3 = engine sập (đã lưu crash_state) → chạy lại; mã khác → dừng
verify_resilient() {
  local cfg=$1; shift
  for i in $(seq 1 "$MAX_RESTARTS"); do
    echo "--- verify lần $i/$MAX_RESTARTS bắt đầu $(date '+%F %T')"
    python -m sciverx verify --config "$cfg" "$@"
    local rc=$?
    echo "--- verify lần $i kết thúc mã $rc $(date '+%F %T')"
    [ $rc -eq 0 ] && return 0
    [ $rc -ne 3 ] && return $rc
    sleep 30
  done
  echo "THẤT BẠI: quá $MAX_RESTARTS lần khởi động lại"; return 3
}

env_info
case "$STEP" in
  prep)
    step "1. Chuẩn bị 291 claim và bảng G1 (CPU)"
    for s in select sources gold normalize; do python -m sciverx "$s" --config "$CFG" || exit 1; done
    step "2. Đếm token, lấy danh sách claim ảnh lớn (3c)"
    python -m sciverx count-tokens --config "$CFG" || exit 1
    step "3. Kiểm đối xứng với code SciVer gốc (3a–3b)"
    [ -d third_party/SciVer ] || git clone https://github.com/QDRhhhh/SciVer third_party/SciVer
    git -C third_party/SciVer checkout -q 0a97282
    python -m sciverx parity-check --config "$CFG"
    echo "Danh sách claim ảnh lớn: data/processed/validation/token_counts/x1_khoa_t1_IMG_largest_images.txt"
    echo "Ghép ~20 claim (ảnh lớn + claim 594 nếu có + vài claim ngẫu nhiên) vào một file ids.txt cho STEP=parity"
    ;;
  parity)
    : "${IDS:?Đặt IDS=<file danh sách claim_id> (bước 4b)}"
    step "4b. Chạy thử T=0 trên $(grep -cv '^\s*#' "$IDS") claim, so với Original T=0 của Khoa"
    verify_resilient "$PARITY_CFG" --claims "$IDS" || exit $?
    python -m sciverx b0-import --config "$PARITY_CFG" --claims "$IDS" || exit 1
    python -m sciverx report --config "$PARITY_CFG" --claims "$IDS"
    echo "Đạt khi: không sập, không câu trả lời rỗng, và IMG không lệch Original nhiều hơn mức code gốc tự lệch"
    echo "(chạy lại code gốc trên cùng claim, McNemar p ≥ 0,05; xem đầu $PARITY_CFG). KHÔNG dùng ngưỡng agree ≥ 0,95"
    ;;
  g1|img)
    cond=$(echo "$STEP" | tr a-z A-Z)
    # Danh sách loại chốt trước (eval.exclude_claims_file): phải có và đã commit trước khi chạy GPU
    EXCL=$(python -c "import sys; from sciverx.config import load_config; print((load_config(sys.argv[1]).get('eval') or {}).get('exclude_claims_file') or '')" "$CFG") || exit 1
    if [ -n "$EXCL" ]; then
      [ -f "$EXCL" ] || { echo "Thiếu $EXCL: lập danh sách loại (scripts/g1_exclude_candidates.py + kiểm tay H2) rồi commit"; exit 2; }
      git ls-files --error-unmatch "$EXCL" >/dev/null 2>&1 && git diff --quiet HEAD -- "$EXCL" \
        || { echo "$EXCL chưa commit hoặc có thay đổi chưa commit; commit trước khi chạy $cond"; exit 2; }
    fi
    step "5. Chạy $cond (T và số lượt theo config)"
    verify_resilient "$CFG" --conditions "$cond" || exit 3     # cùng run_id với lượt chạy đầy đủ
    echo "Nhớ đưa lên repo: CSV kết quả từng claim, verifier_requests.jsonl, manifest.json, log (Giai đoạn 5)"
    ;;
  report)
    step "Nhập E0 của Khoa làm B0 (T=1.0)"
    python -m sciverx b0-import --config "$CFG" || exit 1
    step "Báo cáo B0 / IMG / G1"
    python -m sciverx report --config "$CFG"
    ;;
  *) echo "STEP không hợp lệ: $STEP"; exit 2 ;;
esac
echo; echo "Log: $LOG"
