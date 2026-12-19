"""Đo phạm vi PoT trước khi thuê GPU (chỉ CPU, sau STEP=prep của config PoT).

- bảng bằng chứng dựng được khung (có cột, hàng, ít nhất một ô có số);
- claim có ít nhất một bảng dựng được khung;
- claim có con số trong câu (m5_numeric.parse.quantities, bỏ năm) hoặc từ so sánh;
- giao của hai điều trên: giới hạn trên số claim PoT có thể giúp.
Báo riêng nhóm chỉ bảng / bảng + biểu đồ, có và không trừ danh sách loại.

    python scripts/pot_coverage.py --config configs/experiments/pot_cloud_t0.yaml
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from sciverx.config import load_config
from sciverx.evaluation.gold_access import load_gold
from sciverx.evaluation.retrieval_metrics import evidence_kind
from sciverx.m1_prepare import work_dir
from sciverx.m5_numeric.parse import quantities
from sciverx.pot.stage import _tables_by_paper, frames_for
from sciverx.schemas import ClaimInput, OracleEvidenceLocator
from sciverx.utils.claim_list import exclude_file_path, load_claim_list
from sciverx.utils.io import read_jsonl

_COMPARE = re.compile(r"\b(higher|lower|larger|smaller|more|less|best|worst|outperform\w*|exceed\w*|increase\w*|"
                      r"decrease\w*|improve\w*|drop\w*|times|twice|half|highest|lowest|maximum|minimum|average|"
                      r"better|worse|surpass\w*|reduc\w*)\b", re.I)


def coverage(cfg: dict) -> dict:
    golds = load_gold(work_dir(cfg) / "gold.jsonl")
    claims = [c for c in read_jsonl(work_dir(cfg) / "claims_input.jsonl", ClaimInput)
              if any(v["item_type"] == "table" for v in golds[c.claim_id].visual_items)]
    tables = _tables_by_paper(cfg, "G1")
    path = exclude_file_path(cfg)
    excl = set(load_claim_list(path, cfg["split"])) if path else set()
    rows = []
    n_tab = n_tab_ok = 0
    for c in claims:
        loc = OracleEvidenceLocator.from_gold(golds[c.claim_id])
        fr = frames_for(loc, tables.get(c.paper_id, {}))
        n_items = sum(v["item_type"] == "table" for v in loc.visual_items)
        n_tab += n_items
        n_tab_ok += len(fr)
        has_num = bool(quantities(c.text))
        rows.append({"claim_id": c.claim_id, "kind": evidence_kind(golds[c.claim_id]), "excluded": c.claim_id in excl,
                     "frames": len(fr), "tables": n_items, "has_number": has_num,
                     "has_compare_word": bool(_COMPARE.search(c.text))})

    def stats(sel: list[dict]) -> dict:
        n = len(sel) or 1
        usable = [r for r in sel if r["frames"]]
        num = [r for r in sel if r["has_number"]]
        cmp_ = [r for r in sel if r["has_number"] or r["has_compare_word"]]
        both = [r for r in usable if r["has_number"] or r["has_compare_word"]]
        return {"n": len(sel), "pct_usable_tables": round(100 * len(usable) / n, 1),
                "pct_has_number": round(100 * len(num) / n, 1),
                "pct_number_or_compare": round(100 * len(cmp_) / n, 1),
                "pct_usable_and_numeric": round(100 * len(both) / n, 1)}

    out = {"n_tables": n_tab, "n_tables_usable": n_tab_ok, "groups": {}}
    for kind in ("all", "table_only", "table+chart"):
        sel = [r for r in rows if kind == "all" or r["kind"] == kind]
        out["groups"][kind] = {"all_claims": stats(sel), "after_exclusion": stats([r for r in sel if not r["excluded"]])}
    out["claims"] = rows
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None, help="mặc định <work>/pot_coverage.json")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    res = coverage(cfg)
    out = Path(a.out) if a.out else work_dir(cfg) / "pot_coverage.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    # chỉ ASCII: console Windows (cp1252) không in được tiếng Việt
    print(f"[pot-coverage] tables usable {res['n_tables_usable']}/{res['n_tables']}")
    for kind, g in res["groups"].items():
        for view, s in g.items():
            print(f"[pot-coverage] {kind:11s} {view:15s} n={s['n']:4d} usable={s['pct_usable_tables']}% "
                  f"number={s['pct_has_number']}% number|compare={s['pct_number_or_compare']}% "
                  f"usable&numeric={s['pct_usable_and_numeric']}%")
    print(f"[pot-coverage] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
