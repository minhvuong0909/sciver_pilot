"""So lượt IMG của một model mới với lượt IMG của model mốc, trên CÙNG request (CPU).

    python scripts/compare_runs.py --config configs/experiments/img_qwen35_9b_t0.yaml
    python scripts/compare_runs.py --config … --claims <file 20 claim> --smoke   # chỉ kiểm kỹ thuật, KHÔNG in đúng/sai

Mốc và sha256 của nó lấy từ mục `compare` của config. Tiêu chí ghi ở đầu config.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sciverx.config import load_config
from sciverx.evaluation.gold_access import load_gold
from sciverx.evaluation.report import run_dir_of
from sciverx.evaluation.retrieval_metrics import evidence_kind
from sciverx.evaluation.verdict_report import compare, error_claims
from sciverx.m1_prepare import work_dir
from sciverx.schemas import ClaimInput, VerifierOutput, VerifierRequest
from sciverx.utils.claim_list import load_claim_list
from sciverx.utils.io import read_jsonl


def same_requests(new: list[VerifierRequest], old: list[VerifierRequest]) -> list[str]:
    """Claim của lượt mới có request khác (hoặc không có) ở lượt mốc. request_hash gồm prompt, nội dung và ảnh."""
    ref = {r.claim_id: r.request_hash for r in old}
    return [r.claim_id for r in new if ref.get(r.claim_id) != r.request_hash]


def smoke_problems(outs: list[VerifierOutput], n: int) -> list[str]:
    """Lỗi kỹ thuật ở bộ thử 20 claim (ngưỡng ở đầu config)."""
    p = []
    if len(outs) != n:
        p.append(f"thiếu câu trả lời: {len(outs)}/{n}")
    if k := sum("<think>" in o.response for o in outs):
        p.append(f"{k} câu có <think>: chưa tắt được chế độ suy nghĩ")
    if k := sum(o.status == "error" for o in outs):
        p.append(f"{k} câu lỗi chạy")
    if (k := sum(o.status in ("parse_error", "empty") for o in outs)) > 1:
        p.append(f"{k} câu không đọc được kết luận (tối đa 1)")
    if k := sum(o.finish_reason == "length" for o in outs):
        p.append(f"{k} câu bị cắt")
    return p


def wins(row: dict) -> bool:
    return row["diff"] > 0 and row["mcnemar_p"] < 0.05 and row["ci_low"] > 0


def line(name: str, r: dict) -> str:
    return (f"| {name} | {r['n']} | {100 * r['acc_a']:.1f} | {100 * r['acc_b']:.1f} | {100 * r['diff']:+.1f} "
            f"| [{100 * r['ci_low']:.1f}; {100 * r['ci_high']:.1f}] | {r['mcnemar_p']:.4f} | {r['b_only_correct']} / {r['a_only_correct']} |")


def report(old, new, golds, paper_of, prereg: set[str], names: tuple[str, str]) -> tuple[str, bool]:
    bad = error_claims({"a": old, "b": new})

    def row(keep=lambda c: True, use="pred_new", pre=prereg):
        pick = lambda outs: [o for o in outs if keep(o.claim_id)]  # noqa: E731
        return compare(pick(old), pick(new), golds, paper_of, use=use, exclude=bad, prereg=pre).get("t0")

    main = row()
    rows = [("**922 claim, chấm chặt (CHÍNH)**", main), ("922 claim, chấm kiểu SciVer", row(use="pred_old")),
            ("đủ 1.000 claim, chấm chặt", row(pre=set()))]
    for title, key in (("bằng chứng", lambda c: evidence_kind(golds[c])), ("nhãn", lambda c: "Entailed" if golds[c].label else "Refuted"),
                       ("loại claim", lambda c: golds[c].claim_type)):
        for v in sorted({str(key(o.claim_id)) for o in new}):
            rows.append((f"{title}: {v}", row(lambda c, v=v, key=key: str(key(c)) == v)))
    out = [f"# {names[1]} so với {names[0]}, bản chỉ ảnh, T=0", "",
           f"| Nhóm | n | {names[0]} | {names[1]} | Chênh | CI 95% | p | Sửa / hỏng |", "|---|---|---|---|---|---|---|---|"]
    out += [line(n, r) for n, r in rows if r]
    out += ["", f"Claim lỗi chạy bị loại khỏi cả hai bên: {len(bad)}. " + " · ".join(
        f"{n}: không đọc được {sum(o.status in ('parse_error', 'empty') for o in o_)}, bị cắt {sum(o.finish_reason == 'length' for o in o_)}"
        for n, o_ in zip(names, (old, new)))]
    ok = wins(main)
    out += ["", "**Tiêu chí chính:** " + (f"{names[1]} hơn {names[0]}." if ok else "chưa kết luận được.")
            + " Đây là khác biệt do model, không phải do phương pháp của nhóm."]
    return "\n".join(out) + "\n", ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--claims")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--baseline", help="thư mục lượt mốc nếu khác config (sha256 vẫn phải khớp)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.claims:
        cfg["claim_ids"] = load_claim_list(a.claims, cfg["split"])   # như cli --claims: cùng run_id với lượt verify
    c, run = cfg["compare"], run_dir_of(cfg)
    base = Path(a.baseline or c["baseline_run"])
    raw = (base / "IMG/verifier_outputs.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != c["baseline_sha256"]:
        raise SystemExit(f"{base}: file mốc không khớp sha256 trong config")
    reqs = read_jsonl(run / "IMG/verifier_requests.jsonl", VerifierRequest)
    diff = same_requests(reqs, read_jsonl(base / "IMG/verifier_requests.jsonl", VerifierRequest))
    print(f"request trùng mốc: {len(reqs) - len(diff)}/{len(reqs)}")
    if diff:
        raise SystemExit(f"request khác mốc, không so: {diff[:5]}")
    new = read_jsonl(run / "IMG/verifier_outputs.jsonl", VerifierOutput)
    if a.smoke:
        problems = smoke_problems(new, len(reqs))
        print("BỘ THỬ: " + ("ĐẠT" if not problems else "KHÔNG ĐẠT: " + "; ".join(problems)))
        print("token trả lời dài nhất:", max(o.output_tokens or 0 for o in new))
        return 1 if problems else 0
    if len(new) != len(reqs) or len(reqs) != 1000:
        raise SystemExit(f"chưa đủ: {len(new)} câu trả lời, {len(reqs)} request, cần 1.000")
    golds = load_gold(work_dir(cfg) / "gold.jsonl")
    paper_of = {x.claim_id: x.paper_id for x in read_jsonl(work_dir(cfg) / "claims_input.jsonl", ClaimInput)}
    old = read_jsonl(base / "IMG/verifier_outputs.jsonl", VerifierOutput)
    text, _ = report(old, new, golds, paper_of, set(load_claim_list(cfg["eval"]["exclude_claims_file"], cfg["split"])),
                     (c["baseline_name"], cfg["verifier"]["model"].split("/")[-1]))
    dst = run / "eval/so_voi_moc.md"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text, encoding="utf-8")
    print(text + f"→ {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
