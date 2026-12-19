"""Đếm chỗ bị sửa trong claim sai của một lượt PoT (chỉ để phân tích; dùng đáp án của dataset).

    python scripts/count_perturbations.py --run <thư mục lượt chạy> --data-root data/raw/SciVer

Lấy claim Refuted trong `eval/pot_claims.csv` (mặc định bỏ claim trong danh sách loại), so
`origin_statement` với claim (`sciverx.evaluation.perturbation.classify`), in số theo loại sửa và vị trí,
kèm độ chính xác của IMG và POT trong từng nhóm.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from sciverx.data.loader import load_split
from sciverx.evaluation.perturbation import classify


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--data-root", default="data/raw/SciVer")
    ap.add_argument("--include-excluded", action="store_true")
    ap.add_argument("--out", help="ghi từng claim ra JSON")
    a = ap.parse_args(argv)
    q = load_split(a.data_root, "validation")
    with open(Path(a.run) / "eval" / "pot_claims.csv", encoding="utf-8-sig", newline="") as f:
        claims = list(csv.DictReader(f))
    rows = []
    for r in claims:
        x = q[int(r["claim_id"].rsplit("-", 1)[1])]
        if str(x["label"]) != "False" or (r["excluded"] == "True" and not a.include_excluded):
            continue
        c = classify(x["origin_statement"], x["claim"])
        rows.append({**c, "claim_id": r["claim_id"], "img_correct": r["img_correct"] == "True",
                     "pot_correct": r["pot_correct"] == "True"})
    groups = defaultdict(list)
    for r in rows:
        groups[f"kind={r['kind']}"].append(r)
        groups[f"where={r['where']}"].append(r)
    # chỉ ASCII: console Windows (cp1252) không in được tiếng Việt
    print(f"[perturbation] {len(rows)} refuted claims; kind {dict(Counter(r['kind'] for r in rows))}; "
          f"where {dict(Counter(r['where'] for r in rows))}")
    for k in sorted(groups):
        v = groups[k]
        print(f"  {k:<22} n={len(v):<4} IMG {100 * sum(r['img_correct'] for r in v) / len(v):5.1f}  "
              f"POT {100 * sum(r['pot_correct'] for r in v) / len(v):5.1f}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
