"""Tạo trang HTML để kiểm tay H2: bảng chữ G1 so với ảnh bảng, xuất danh sách loại.

Chạy sau STEP=prep, không cần GPU. Ví dụ (từ thư mục gốc repo, máy đã có data/raw/SciVer
và data/processed/validation):
    python scripts/review_g1_tables.py --config configs/experiments/x1_khoa_g1_t0.yaml \
        --out outputs/h2_review/h2_table_review.html

Xem docs/h2_review/README.md.
"""

from sciverx.evaluation.table_review import main

if __name__ == "__main__":
    raise SystemExit(main())
