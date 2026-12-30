#!/usr/bin/env bash
# X1 bước 1 trên máy GPU thuê (Linux, NVIDIA ≥ 40 GB), T=0: B0 (code SciVer gốc), parity IMG, G1, báo cáo.
# Mọi lượt được so đều chạy trên CHÍNH máy này. Xem docs/x1_cloud/README.md.
#
# Chạy từ thư mục gốc repo, môi trường "sciver" (bash scripts/setup_gpu.sh; pip install -e .):
#   STEP=prep   bash scripts/run_x1_cloud.sh   chỉ cho config mới (vd x1_cloud_full_t0): chọn claim, bảng G1 (CPU)
#   STEP=check  bash scripts/run_x1_cloud.sh   môi trường, GPU, dữ liệu prep (sha256), danh sách loại
#   STEP=b0     bash scripts/run_x1_cloud.sh   code gốc T=0 trên 291 claim (mốc so sánh)
#   STEP=parity bash scripts/run_x1_cloud.sh   code gốc chạy lại + IMG trên 20 claim, so theo tiêu chí parity
#   STEP=g1     bash scripts/run_x1_cloud.sh   verify T=0, mọi table_conditions của config (291 claim: G1; full: IMG + G1)
#   STEP=pot    bash scripts/run_x1_cloud.sh   PoT (config có mục pot, vd pot_cloud_t0.yaml)
#   X5: CFG=configs/experiments/x5_cloud_t0.yaml rồi STEP=g1 (IMG, G1, X5 cùng lượt; M4 chạy trước X5)
#   X5I: CFG=configs/experiments/x5i_cloud_t0.yaml rồi STEP=g1 (IMG, G1, X5, X5I; ảnh bảng + ghi chú)
#   C1: CFG=configs/experiments/c1_cloud_t0.yaml rồi STEP=g1 (IMG, đọc biểu đồ, C1; 515 claim chỉ biểu đồ)
#   X5IC_FIX, X5IC_ROUND, X5IC_FAKE, X5IC_ROUND_FAKE: CFG=configs/experiments/x5ic_7b_t0.yaml rồi STEP=g1 (7B làm mọi bước)
#   C1_HUMAN (note đúng, người đọc biểu đồ): CFG=configs/experiments/human_notes_t0.yaml rồi STEP=check, g1, report
#   IMG_WHITE: CFG=configs/experiments/img_white_t0.yaml rồi STEP=g1 (IMG, IMG_WHITE; chỉ claim có ảnh bị nền đen)
#   STEP=report bash scripts/run_x1_cloud.sh   nhập B0, so G1 với B0
# Biến tùy chọn: CFG, PARITY_CFG, PARITY_IDS, SCIVER_DIR.
# Chạy lại đúng lệnh sau khi bị ngắt: verify chạy tiếp từ chỗ dừng; B0 bỏ qua nếu đã có kết quả.
set -uo pipefail
cd "$(dirname "$0")/.."

STEP=${STEP:?Đặt STEP=prep|check|b0|parity|g1|pot|report}
CFG=${CFG:-configs/experiments/x1_cloud_g1_t0.yaml}
PARITY_CFG=${PARITY_CFG:-configs/experiments/x1_cloud_t0_parity.yaml}
PARITY_IDS=${PARITY_IDS:-configs/experiments/x1_khoa_t0_parity_ids.txt}
SCIVER_DIR=${SCIVER_DIR:-third_party/SciVer}
SCIVER_COMMIT=0a97282
B0_RERUN=outputs/b0_cloud/t0_parity_rerun/Qwen2.5-VL-7B-Instruct.json
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" TOKENIZERS_PARALLELISM=false
# Thư mục prep và file kết quả B0 lấy từ config (x1_cloud_full_t0 dùng data/processed_full)
cfg_get() { python -c "import sys; from sciverx.config import load_config; from sciverx.m1_prepare import work_dir
c = load_config(sys.argv[1]); print(work_dir(c) if sys.argv[2] == 'work' else c['b0']['raw_json'])" "$CFG" "$1"; }
WORK=$(cfg_get work) || exit 1
B0_RUN1=$(cfg_get b0)  || exit 1

mkdir -p logs
LOG="logs/x1_cloud_${STEP}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
step() { echo; echo "=== [$(date '+%F %T')] $*"; }

env_info() {
  step "Môi trường"
  echo "nhánh: $(git rev-parse --abbrev-ref HEAD) | commit: $(git rev-parse --short HEAD) | chưa commit: $(git status --porcelain | wc -l) file"
  echo "config: $CFG | prep: $WORK | B0: $B0_RUN1"
  nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv 2>/dev/null || echo "không có nvidia-smi"
  python -c "import importlib.metadata as m
for p in ('vllm','torch','transformers'):
    try: print(p, m.version(p))
    except Exception: print(p, 'chưa cài')"
  echo "sha256 dữ liệu prep (so với log H2 và máy đã chạy prep):"
  sha256sum "$WORK/gold.jsonl" "$WORK/claims_input.jsonl" "$WORK/tables/G1.jsonl" 2>/dev/null \
    || { [ "$STEP" = prep ] || { echo "THIẾU dữ liệu prep trong $WORK (291 claim: giải nén prep_ketqua.tar.gz, không chạy lại prep; config mới: STEP=prep)"; exit 2; }; }
}

sciver_repo() {
  [ -d "$SCIVER_DIR" ] || git clone https://github.com/QDRhhhh/SciVer "$SCIVER_DIR"
  git -C "$SCIVER_DIR" checkout -q "$SCIVER_COMMIT" && echo "SciVer @ $(git -C "$SCIVER_DIR" rev-parse --short HEAD)"
}

require_committed_exclude() {
  local excl
  excl=$(python -c "import sys; from sciverx.config import load_config; print((load_config(sys.argv[1]).get('eval') or {}).get('exclude_claims_file') or '')" "$CFG") || exit 1
  [ -n "$excl" ] || return 0
  [ -f "$excl" ] || { echo "Thiếu $excl: commit danh sách loại (H2) trước"; exit 2; }
  git ls-files --error-unmatch "$excl" >/dev/null 2>&1 && git diff --quiet HEAD -- "$excl" \
    || { echo "$excl chưa commit hoặc có thay đổi chưa commit; commit trước khi chạy"; exit 2; }
  echo "danh sách loại: $excl ($(grep -cv '^\s*#' "$excl") claim), sha256 $(sha256sum "$excl" | cut -c1-16)…"
  local human   # bảng do người ghi cũng phải chốt (commit) trước khi chạy
  human=$(python -c "import sys; from sciverx.config import load_config; print((load_config(sys.argv[1]).get('c1_human') or {}).get('tables_file') or '')" "$CFG") || exit 1
  [ -n "$human" ] || return 0
  git ls-files --error-unmatch "$human" >/dev/null 2>&1 && git diff --quiet HEAD -- "$human" \
    || { echo "$human chưa có hoặc chưa commit; commit trước khi chạy"; exit 2; }
}

run_dir() {  # thư mục lượt chạy (run_id) của một config
  python -c "import sys; from sciverx.config import load_config; from sciverx.evaluation.report import run_dir_of; print(run_dir_of(load_config(sys.argv[1])))" "$1"
}

env_info
case "$STEP" in
  prep)
    if [ "$WORK" = data/processed/validation ]; then
      echo "Không chạy prep cho $WORK: dữ liệu 291 claim đã khóa (H2, sha256). Giải nén prep_ketqua.tar.gz."; exit 2
    fi
    step "Chuẩn bị claim và bảng G1 (CPU) vào $WORK"
    for s in select sources gold normalize; do python -m sciverx "$s" --config "$CFG" || exit 1; done
    python scripts/g1_exclude_candidates.py --config "$CFG" --out "$WORK/exclude_candidates.txt" || exit 1
    python scripts/count_transparent_images.py --config "$CFG" || exit 1   # ảnh nền đen (báo kèm, không chặn)
    echo "Tiếp: kiểm tay bảng chưa có H2 (scripts/review_g1_tables.py --config $CFG), lập và commit eval.exclude_claims_file"
    ;;
  check)
    require_committed_exclude
    sciver_repo
    step "Đếm token (không cần GPU) và kiểm đối xứng prompt/ảnh với code gốc trên 291 claim"
    python -m sciverx count-tokens --config "$CFG" || exit 1
    python -m sciverx parity-check --config "$CFG" || exit 1
    ;;
  b0)
    sciver_repo
    step "B0: code SciVer gốc, T=0, 291 claim"
    python -m sciverx b0-subset --config "$CFG" || exit 1
    python scripts/b0_run_sciver.py --sciver-dir "$SCIVER_DIR" --subset "$WORK/b0/subset.json" \
      --out "$B0_RUN1" --temperature 0 || exit 3
    echo "So nhanh với máy Khoa (Original T=0 = 75,9% trên 291 claim): xem dòng B0 ở STEP=report"
    ;;
  parity)
    [ -f "$B0_RUN1" ] || { echo "Chạy STEP=b0 trước"; exit 2; }
    sciver_repo
    step "Parity 1/3: code gốc chạy lại T=0 trên $(grep -cv '^\s*#' "$PARITY_IDS") claim"
    python scripts/b0_run_sciver.py --sciver-dir "$SCIVER_DIR" --subset "$WORK/b0/subset.json" \
      --out "$B0_RERUN" --temperature 0 --claims "$PARITY_IDS" || exit 3
    step "Parity 2/3: IMG của pipeline T=0 trên cùng claim"
    python -m sciverx verify --config "$PARITY_CFG" --claims "$PARITY_IDS" || exit 3
    step "Parity 3/3: so theo tiêu chí (McNemar IMG lệch B0 với B0 tự lệch, p ≥ 0,05)"
    python scripts/x1_parity_cmp.py --claims "$PARITY_IDS" --b0 "$B0_RUN1" --b0-rerun "$B0_RERUN" \
      --img "$(run_dir "$PARITY_CFG")/IMG/verifier_outputs.jsonl"
    echo "FAIL → dừng, không chạy G1; gửi log này và thư mục outputs/runs/*x1_cloud_t0_parity*"
    ;;
  g1)
    require_committed_exclude
    step "Verify T=0: mọi table_conditions của $CFG"
    python -m sciverx verify --config "$CFG" || exit 3
    ;;
  pot)
    require_committed_exclude
    step "PoT: lượt 1 viết code, sandbox, lượt 2 kết luận (sau STEP=g1 của cùng config)"
    python -m sciverx pot --config "$CFG" || exit 3
    step "Chẩn đoán PoT (CPU): phễu, nơi hỏng, tốc độ"
    python -m sciverx pot-diagnose --config "$CFG" || exit 1
    echo "Xem: $(run_dir "$CFG")/eval/pot_diagnostics.md và pot_claims.csv"
    ;;
  report)
    require_committed_exclude
    step "Nhập B0 (code gốc T=0, cùng máy) và so G1 với B0"
    python -m sciverx b0-import --config "$CFG" || exit 1
    python -m sciverx report --config "$CFG" || exit 1
    echo "Kết quả: $(run_dir "$CFG")/eval/verdict_report.md, mục 3 (G1_vs_B0, G1_vs_IMG)"
    if python -c "import sys; from sciverx.config import load_config; sys.exit('X5IC_FIX' not in load_config(sys.argv[1])['verifier']['table_conditions'])" "$CFG"; then
      step "Bộ so sánh từng claim và từng biểu đồ (CPU)"
      python -m sciverx compare-log --config "$CFG" \
        || echo "CẢNH BÁO: compare-log lỗi; báo cáo ở trên vẫn dùng được. Chạy lại riêng: python -m sciverx compare-log --config $CFG"
    fi
    ;;
  *) echo "STEP không hợp lệ: $STEP"; exit 2 ;;
esac
echo; echo "Log: $LOG"
