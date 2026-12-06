"""Tạo trang HTML để kiểm tay phân loại lỗi của verifier.

Ví dụ (máy Khoa, từ thư mục gốc repo):
    python scripts/review_errors.py \
        --errors docs/error_review/original_t0_errors.csv \
        --responses ~/capstone-sciver/logging/val_original_t0.csv \
        --data-root data/raw/SciVer \
        --out outputs/error_review/original_t0.html

Xem docs/error_review/README.md.
"""

from sciverx.evaluation.error_review import main

if __name__ == "__main__":
    raise SystemExit(main())
