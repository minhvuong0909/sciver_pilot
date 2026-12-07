"""Gợi ý danh sách claim loại khỏi phân tích chính của G1 (chạy sau STEP=prep, không cần GPU).

Đọc gold.jsonl, claims_input.jsonl và tables/<cond>.jsonl trong thư mục làm việc, ghi các
claim có bảng dạng chữ không dùng được (thiếu, status khác ok, rỗng, không có tiêu đề) theo
đúng định dạng của `eval.exclude_claims_file`:

    python scripts/g1_exclude_candidates.py --config configs/experiments/x1_khoa_g1_t0.yaml \
        --out configs/experiments/x1_khoa_g1_t0_exclude.txt

Đây chỉ là lọc tự động. Sau khi kiểm tay H2, thêm các claim có bảng sai mà máy không bắt
được (vd bảng chữ chỉ là bảng con), rồi commit file TRƯỚC khi chạy G1.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sciverx.config import load_config
from sciverx.evaluation.gold_access import load_gold
from sciverx.evaluation.paired_sets import text_table_issues
from sciverx.m1_prepare import tables_path, work_dir
from sciverx.schemas import ClaimInput, TableRecord
from sciverx.utils.io import read_jsonl


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--condition", default="G1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    golds = load_gold(work_dir(cfg) / "gold.jsonl")
    paper_of = {c.claim_id: c.paper_id for c in read_jsonl(work_dir(cfg) / "claims_input.jsonl", ClaimInput)}
    issues = text_table_issues(golds, paper_of, read_jsonl(tables_path(cfg, a.condition), TableRecord))
    lines = [f"# Claim loại khỏi phân tích chính ({a.condition}), lọc tự động: {len(issues)}/{len(golds)} claim.",
             "# Thêm claim có bảng sai phát hiện khi kiểm tay H2; ghi lý do sau dấu #.",
             *(f"{cid}  # auto: {'; '.join(r)}" for cid, r in issues.items())]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[g1-exclude] {len(issues)} of {len(golds)} claims -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
