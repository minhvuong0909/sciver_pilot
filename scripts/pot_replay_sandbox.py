"""Chạy lại sandbox PoT trên code model ĐÃ viết của một lượt đã chạy (chỉ cần CPU, không gọi model).

Dùng để đo một thay đổi ở sandbox hoặc cách tách code (vd tra ô, cắt dòng dở) làm phễu PoT đổi thế nào,
trước khi tốn GPU. Không ghi vào thư mục lượt chạy; chỉ ghi file kết quả `--out`.

    python scripts/pot_replay_sandbox.py --config configs/experiments/pot_cloud_t0.yaml \
        --run <thư mục lượt chạy> --out outputs/pot_replay/replay.json

Cần dữ liệu prep của đúng config (`STEP=prep`, so sha256 với log của lượt chạy). Code của lượt tự sửa chỉ
có cho các claim mà lượt gốc đã gửi đi tự sửa; claim mới hỏng do thay đổi thì không có lượt tự sửa để thay.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from sciverx.config import load_config
from sciverx.evaluation.gold_access import load_gold
from sciverx.m1_prepare import work_dir
from sciverx.pot.sandbox import extract_code
from sciverx.pot.stage import _attempt, frames_for, pot_cfg
from sciverx.schemas import ClaimInput, OracleEvidenceLocator
from sciverx.utils.io import read_jsonl
from sciverx.verifier.stage import _tables_by_paper, filter_claims


def _outputs(path: Path) -> dict[str, dict]:
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                o = json.loads(line)
                out[o["claim_id"]] = o
    return out


def _kind(err: str | None) -> str:
    return (err or "").split(":")[0][:40] or "-"


def replay(cfg: dict, run: Path) -> dict:
    golds = load_gold(work_dir(cfg) / "gold.jsonl")
    locs = {cid: OracleEvidenceLocator.from_gold(g) for cid, g in golds.items()}
    claims = [c for c in filter_claims(read_jsonl(work_dir(cfg) / "claims_input.jsonl", ClaimInput), cfg)
              if any(v["item_type"] == "table" for v in locs[c.claim_id].visual_items)]
    tables = _tables_by_paper(cfg, "G1")
    timeout = pot_cfg(cfg)["timeout_s"]
    codes, reps = _outputs(run / "POT" / "code_outputs.jsonl"), _outputs(run / "POT" / "repair_outputs.jsonl")
    old = _outputs(run / "POT" / "pot_trace.jsonl")
    per = {}
    for c in claims:
        fr = frames_for(locs[c.claim_id], tables.get(c.paper_id, {}))
        o = codes.get(c.claim_id)
        if not fr or o is None:
            continue
        code = extract_code(o["response"]) if o["status"] != "error" else None
        a1 = _attempt(code, fr, timeout, None if code else "no code block", truncated=o["finish_reason"] == "length")
        use, repaired = a1, False
        if not (a1["exec_ok"] and a1["result"]) and c.claim_id in reps:
            r = reps[c.claim_id]
            code2 = extract_code(r["response"]) if r["status"] != "error" else None
            a2 = _attempt(code2, fr, timeout, None if code2 else "no code block",
                          truncated=r["finish_reason"] == "length")
            if a2["exec_ok"] and a2["result"]:
                use, repaired = a2, True
        prev = old.get(c.claim_id, {})
        per[c.claim_id] = {"nonempty": bool(use["exec_ok"] and use["result"]), "repaired": repaired,
                           "error": _kind(use["error"]), "n_loose": use["n_loose"],
                           "n_swapped": sum(bool(lk.get("swapped")) for lk in use["lookups"]),
                           "n_cut_lines": use.get("n_cut_lines", 0),
                           "was_nonempty": bool(prev.get("exec_ok") and prev.get("result")),
                           "same_result": prev.get("result") == use["result"]}
    n = len(per)
    return {"n_with_frames": n,
            "n_nonempty": sum(p["nonempty"] for p in per.values()),
            "n_nonempty_before": sum(p["was_nonempty"] for p in per.values()),
            "n_repaired": sum(p["repaired"] for p in per.values()),
            "n_loose_claims": sum(p["n_loose"] > 0 for p in per.values()),
            "n_swapped_claims": sum(p["n_swapped"] > 0 for p in per.values() if p["nonempty"]),
            "n_cut_claims": sum(p["n_cut_lines"] > 0 for p in per.values() if p["nonempty"]),
            "gained": sorted(k for k, p in per.items() if p["nonempty"] and not p["was_nonempty"]),
            "lost": sorted(k for k, p in per.items() if p["was_nonempty"] and not p["nonempty"]),
            "changed_result": sorted(k for k, p in per.items() if p["nonempty"] and p["was_nonempty"]
                                     and not p["same_result"]),
            "errors": dict(Counter(p["error"] for p in per.values() if not p["nonempty"]).most_common()),
            "claims": per}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Chạy lại sandbox PoT trên code đã có của một lượt chạy.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True, help="thư mục lượt chạy có POT/code_outputs.jsonl")
    ap.add_argument("--out", default="outputs/pot_replay/replay.json")
    a = ap.parse_args(argv)
    res = replay(load_config(a.config), Path(a.run))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    # chỉ ASCII: console Windows (cp1252) không in được tiếng Việt
    print(f"[pot-replay] {res['n_with_frames']} claims with frames: non-empty {res['n_nonempty_before']} -> "
          f"{res['n_nonempty']} (gained {len(res['gained'])}, lost {len(res['lost'])}, "
          f"changed result {len(res['changed_result'])}); loose {res['n_loose_claims']}, swapped {res['n_swapped_claims']}, "
          f"cut {res['n_cut_claims']}; errors {res['errors']} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
