"""So hai điều kiện trên một NỬA claim, chia theo bài: int(sha256(paper_id), 16) % 2.

Chốt 19/12/2026 13:20 UTC (trước khi xem nhãn từng claim): nửa 0 (A) dùng chẩn đoán C1, nửa 1 (B) dùng kiểm bản sửa
C1 bản 2 (configs/experiments/c1v2_cloud_t0.yaml). In accuracy, Δ, McNemar chính xác hai phía và CI 95% bootstrap theo
bài (1.000 lần, seed 2026), cho tổng và từng nhãn.

    python scripts/half_check.py --run-dir outputs/runs/<run> --work data/processed_full/validation --a C1 --b IMG --half 1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from math import comb
from pathlib import Path


def half_of(paper_id: str) -> int:
    return int(hashlib.sha256(paper_id.encode()).hexdigest(), 16) % 2


def read_preds(path: Path) -> dict[str, bool | None]:
    """Chỉ bỏ claim lỗi chạy. Không đọc được đáp án thì giữ None: tính là sai, như verdict_report."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("sample_name", "t0") in ("t0", "b0"):
                out.pop(r["claim_id"], None)                   # bản ghi sau thắng
                if r.get("status", "ok") != "error":
                    out[r["claim_id"]] = r.get("pred_new")
    return out


def mcnemar_p(f: int, g: int) -> float:
    n, k = f + g, min(f, g)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n)


def boot_ci(ids: list[str], paper: dict[str, str], diff: dict[str, int], n: int = 1000, seed: int = 2026):
    by: dict[str, list[str]] = {}
    for i in ids:
        by.setdefault(paper[i], []).append(i)
    papers, rng, vals = sorted(by), random.Random(seed), []
    for _ in range(n):
        pick = [i for p in (rng.choice(papers) for _ in papers) for i in by[p]]
        vals.append(100 * sum(diff[i] for i in pick) / len(pick))
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path, help="thư mục prep có gold.jsonl và claims_input.jsonl")
    ap.add_argument("--a", default="C1")
    ap.add_argument("--b", default="IMG")
    ap.add_argument("--half", type=int, default=1)
    x = ap.parse_args()
    gold = {g["claim_id"]: g["label"] for g in map(json.loads, (x.work / "gold.jsonl").read_text(encoding="utf-8").splitlines())}
    paper = {c["claim_id"]: c["paper_id"] for c in map(json.loads, (x.work / "claims_input.jsonl").read_text(encoding="utf-8").splitlines())}
    A, B = read_preds(x.run_dir / x.a / "verifier_outputs.jsonl"), read_preds(x.run_dir / x.b / "verifier_outputs.jsonl")
    for name, keep in ((f"nửa {x.half}", lambda i: half_of(paper[i]) == x.half), ("mọi claim (tham khảo)", lambda i: True)):
        ids = [i for i in A if i in B and keep(i)]
        print(f"\n== {name}: n = {len(ids)}")
        for lab, sel in (("tất cả", ids), ("Entailed", [i for i in ids if gold[i]]), ("Refuted", [i for i in ids if not gold[i]])):
            if not sel:
                print(f"[{lab}] n=0")
                continue
            oka = {i: int(A[i] == gold[i]) for i in sel}
            okb = {i: int(B[i] == gold[i]) for i in sel}
            f = sum(oka[i] and not okb[i] for i in sel)
            g = sum(okb[i] and not oka[i] for i in sel)
            acc_a, acc_b = 100 * sum(oka.values()) / len(sel), 100 * sum(okb.values()) / len(sel)
            lo, hi = boot_ci(sel, paper, {i: oka[i] - okb[i] for i in sel})
            print(f"[{lab}] n={len(sel)} {x.b} {acc_b:.1f} -> {x.a} {acc_a:.1f} | Δ {acc_a - acc_b:+.1f} "
                  f"CI [{lo:+.1f}, {hi:+.1f}] | chỉ {x.a} đúng {f}, chỉ {x.b} đúng {g}, McNemar p {mcnemar_p(f, g):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
