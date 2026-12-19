"""Tạo trang HTML để kiểm tay claim PoT sửa được (fixed) hoặc làm hỏng (broke) so với IMG.

Ví dụ (từ thư mục gốc repo, cần dataset SciVer validation có ảnh):
    python scripts/review_pot.py \
        --run ../pot_results/20261218_pot_A40/outputs/runs/20261218_pot_cloud_t0_validation_4f70558a \
        --data-root data/raw/SciVer \
        --out outputs/pot_review/pot_a40.html

Xem docs/pot/README.md, mục "Kiểm tay claim fixed/broke".
"""

from sciverx.evaluation.pot_review import main

if __name__ == "__main__":
    raise SystemExit(main())
