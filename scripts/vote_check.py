"""Kiểm luật bỏ phiếu VOTE3 đã chốt (Claude, 19/12/2026 11:20 UTC, trước khi xem nhóm bảng + biểu đồ).

VOTE3: dự đoán Yes khi ít nhất 2 trong 3 điều kiện IMG, X5, X5I (pred_new) nói Yes; ngược lại No.
Ý tưởng sinh ra sau khi xem 291 claim chỉ có bảng (khám phá). Kiểm xác nhận trên claim BẢNG + BIỂU ĐỒ của
cùng lượt x5i_cloud_t0. Tiêu chí: VOTE3 vs B0, McNemar chính xác hai phía p < 0,05 và Δ > 0; báo kèm theo
nhãn và VOTE3 vs IMG. Không thử tổ hợp khác trên nhóm này.

    python scripts/vote_check.py --run-dir outputs/runs/20261219_x5i_cloud_t0_validation_c630eadb \
        --gold data/processed_tables/validation/gold.jsonl --group table+chart
"""

from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path


def kind(g: dict) -> str:
    t = {v["item_type"] for v in g["visual_items"]}
    has_t, has_c = "table" in t, bool(t - {"table"})
    return "table+chart" if has_t and has_c else ("table_only" if has_t else "chart_only")


def preds(path: Path) -> dict[str, bool | None]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("sample_name", "t0") in ("t0", "b0"):
                out[r["claim_id"]] = r.get("pred_new")
    return out


def mcnemar(a_ok: list[bool], b_ok: list[bool]) -> tuple[int, int, float]:
    """(chỉ A đúng, chỉ B đúng, p hai phía chính xác)."""
    f = sum(x and not y for x, y in zip(a_ok, b_ok))
    g = sum(y and not x for x, y in zip(a_ok, b_ok))
    n, k = f + g, min(f, g)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n)
    return f, g, p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--gold", required=True, type=Path)
    ap.add_argument("--group", default="table+chart")
    ap.add_argument("--exclude", type=Path, help="danh sách loại chốt trước (báo thêm một dòng)")
    a = ap.parse_args()
    gold = {g["claim_id"]: g for g in map(json.loads, a.gold.read_text(encoding="utf-8").splitlines()) if g}
    P = {c: preds(a.run_dir / c / "verifier_outputs.jsonl") for c in ("B0", "IMG", "X5", "X5I")}
    excl = set()
    if a.exclude:
        excl = {ln.split("#")[0].strip() for ln in a.exclude.read_text(encoding="utf-8").splitlines()} - {""}
    for name, drop in (("mọi claim của nhóm", set()), ("sau danh sách loại", excl)) if excl else (("mọi claim của nhóm", set()),):
        ids = [i for i, g in gold.items() if kind(g) == a.group and i not in drop
               and all(P[c].get(i) is not None for c in P)]
        vote = {i: sum(bool(P[c][i]) for c in ("IMG", "X5", "X5I")) >= 2 for i in ids}
        print(f"\n== {a.group}, {name}: n = {len(ids)}")
        for lab, sel in (("tất cả", ids), ("Entailed", [i for i in ids if gold[i]["label"]]),
                         ("Refuted", [i for i in ids if not gold[i]["label"]])):
            acc = {c: 100 * sum(P[c][i] == gold[i]["label"] for i in sel) / max(len(sel), 1) for c in P}
            v = 100 * sum(vote[i] == gold[i]["label"] for i in sel) / max(len(sel), 1)
            print(f"[{lab}] n={len(sel)} | " + " ".join(f"{c} {acc[c]:.1f}" for c in P) + f" | VOTE3 {v:.1f}")
            for ref in ("B0", "IMG"):
                f, g, p = mcnemar([vote[i] == gold[i]["label"] for i in sel], [P[ref][i] == gold[i]["label"] for i in sel])
                print(f"   VOTE3 vs {ref}: Δ {v - acc[ref]:+.1f}, chỉ VOTE3 đúng {f}, chỉ {ref} đúng {g}, McNemar p {p:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
