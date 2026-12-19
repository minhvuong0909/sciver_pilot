"""Chẩn đoán lượt PoT: PoT hỏng ở bước nào, cứu được / làm hỏng claim nào, điểm nghẽn tốc độ.

Chạy SAU `pot` (chỉ CPU): `python -m sciverx pot-diagnose --config <config>`. Đọc trong thư mục lượt chạy:
IMG/, POT/, POT_NOEXEC/ (verifier_outputs.jsonl, timing.jsonl), POT/pot_trace.jsonl; nhãn từ gold.jsonl
(chỉ ở bước đánh giá này, không bao giờ đi vào model); danh sách loại; <work>/transparent_images.json nếu có.
Ghi vào <run_dir>/eval/:
  pot_claims.csv        một dòng mỗi claim: nhóm, loại, nhãn, từng bước PoT, dự đoán IMG/POT/POT_NOEXEC, kết cục
  pot_diagnostics.json  phễu, phân loại lỗi, nơi PoT hỏng, tốc độ
  pot_diagnostics.md    bản đọc nhanh
Định nghĩa:
  - kết luận của phép tính (computed): có giá trị False trong result → "refute"; chỉ có True → "support";
    không có giá trị đúng/sai → không có kết luận;
  - kết cục so với IMG: fixed (IMG sai, POT đúng), broke (IMG đúng, POT sai), same_right, same_wrong;
  - nơi PoT sai (claim POT sai): no_table / no_code / code_error:<loại> / empty_result / no_verdict /
    computation_wrong (phép tính cho kết luận sai) / model_ignored (phép tính đúng, model kết luận khác).
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from sciverx.evaluation.gold_access import load_gold
from sciverx.evaluation.retrieval_metrics import evidence_kind
from sciverx.evaluation.verdict_report import load_conditions
from sciverx.m1_prepare import work_dir
from sciverx.utils.claim_list import exclude_file_path, load_claim_list


def computed_verdict(result: dict) -> str | None:
    vals = []
    for v in (result or {}).values():
        if isinstance(v, bool):
            vals.append(v)
        elif isinstance(v, dict):
            vals += [x for x in v.values() if isinstance(x, bool)]
    if not vals:
        return None
    return "refute" if not all(vals) else "support"


def error_kind(err: str | None) -> str:
    if not err:
        return ""
    head = err.split(":")[0].strip()
    if err.startswith("timeout"):
        return "timeout"
    if "not allowed" in err:
        return "unsafe_code"
    return head[:40] or "other"


def _outcome(img_ok: bool | None, pot_ok: bool | None) -> str:
    if img_ok is None or pot_ok is None:
        return ""
    return {(False, True): "fixed", (True, False): "broke", (True, True): "same_right",
            (False, False): "same_wrong"}[(img_ok, pot_ok)]


def build_rows(run_dir: Path, cfg: dict, sample: str = "t0") -> list[dict]:
    golds = load_gold(work_dir(cfg) / "gold.jsonl")
    conds = load_conditions(run_dir)
    out = {name: {o.claim_id: o for o in outs if o.sample_name == sample} for name, outs in conds.items()}
    trace_path = run_dir / "POT" / "pot_trace.jsonl"
    trace = {}
    if trace_path.exists():
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                t = json.loads(line)
                if t["sample_name"] == sample:
                    trace[t["claim_id"]] = t
    path = exclude_file_path(cfg)
    excl = set(load_claim_list(path, cfg["split"])) if path and path.exists() else set()
    tpath = work_dir(cfg) / "transparent_images.json"
    black = set(json.loads(tpath.read_text(encoding="utf-8")).get("claims_with_black_table_image", [])) \
        if tpath.exists() else None
    rows = []
    for cid in sorted(out.get("POT", {}), key=lambda c: (c.rsplit("-", 1)[0], int(c.rsplit("-", 1)[1]))):
        g = golds[cid]
        t = trace.get(cid)
        res = (t or {}).get("result") or {}
        verdict = computed_verdict(res) if t and t.get("exec_ok") else None
        row = {"claim_id": cid, "group": evidence_kind(g), "claim_type": g.claim_type,
               "label": "Entailed" if g.label else "Refuted", "excluded": cid in excl,
               "black_table_image": None if black is None else cid in black,
               "has_table_frame": t is not None, "code": bool(t and t.get("code")),
               "exec_ok": bool(t and t.get("exec_ok")), "error_kind": error_kind((t or {}).get("error")),
               "n_lookups": len((t or {}).get("lookups") or []), "n_loose": (t or {}).get("n_loose", 0),
               "result_nonempty": bool(t and t.get("exec_ok") and res), "computed": verdict or ""}
        for name in ("IMG", "POT", "POT_NOEXEC"):
            o = out.get(name, {}).get(cid)
            pred = None if o is None else o.pred_new
            row[f"{name.lower()}_pred"] = "" if pred is None else ("yes" if pred else "no")
            row[f"{name.lower()}_correct"] = None if o is None else (pred is not None and pred == g.label)
            row[f"{name.lower()}_out_tokens"] = None if o is None else o.output_tokens
            row[f"{name.lower()}_truncated"] = None if o is None else o.finish_reason == "length"
        pot = out["POT"][cid]
        row["pot_reused_from_img"] = pot.reused_from == "IMG"
        row["outcome_vs_img"] = _outcome(row["img_correct"], row["pot_correct"])
        row["computed_correct"] = None if not verdict else (verdict == "support") == g.label
        row["model_followed_computed"] = (None if not verdict or row["pot_pred"] == "" else
                                          (row["pot_pred"] == "yes") == (verdict == "support"))
        row["pot_failure"] = failure_stage(row) if row["pot_correct"] is False else ""
        rows.append(row)
    return rows


def failure_stage(r: dict) -> str:
    if not r["has_table_frame"]:
        return "no_table"
    if not r["code"]:
        return "no_code"
    if not r["exec_ok"]:
        return f"code_error:{r['error_kind']}"
    if not r["result_nonempty"]:
        return "empty_result"
    if not r["computed"]:
        return "no_verdict"
    return "computation_wrong" if r["computed_correct"] is False else "model_ignored"


def summarize(rows: list[dict], run_dir: Path) -> dict:
    def funnel(sel: list[dict]) -> dict:
        n = len(sel)
        f = {"n": n}
        for k in ("has_table_frame", "code", "exec_ok", "result_nonempty"):
            f[k] = sum(bool(r[k]) for r in sel)
        f["block_inserted"] = sum(r["result_nonempty"] and not r["pot_reused_from_img"] for r in sel)
        f["changed_vs_img"] = sum(r["pot_pred"] != r["img_pred"] for r in sel)
        f.update(Counter(r["outcome_vs_img"] for r in sel if r["outcome_vs_img"]))
        f["acc_img"] = round(100 * sum(bool(r["img_correct"]) for r in sel) / n, 1) if n else None
        f["acc_pot"] = round(100 * sum(bool(r["pot_correct"]) for r in sel) / n, 1) if n else None
        return f

    main = [r for r in rows if not r["excluded"]]
    groups = {"all (after exclusion)": main, "all_claims": rows}
    for key in ("group", "claim_type", "label"):
        for v in sorted({r[key] for r in main}):
            groups[f"{key}={v}"] = [r for r in main if r[key] == v]
    if any(r["black_table_image"] is not None for r in rows):
        groups["black_table_image"] = [r for r in main if r["black_table_image"]]
    with_verdict = [r for r in main if r["computed"]]
    timing = {}
    for name in ("POT", "IMG", "POT_NOEXEC"):
        p = run_dir / name / "timing.jsonl"
        if p.exists():
            recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
            by = defaultdict(list)
            for rec in recs:
                by[rec["label"]].append(rec)
            for label, rs in by.items():
                secs = sum(r["seconds"] for r in rs)
                n = sum(r["n"] for r in rs)
                timing[label] = {"requests": n, "seconds": round(secs, 1),
                                 "req_per_s": round(n / secs, 3) if secs else None,
                                 "slowest_chunk_s": max(r["seconds"] for r in rs),
                                 "output_tokens": sum(r["output_tokens"] for r in rs),
                                 "max_output_tokens": max(r["max_output_tokens"] for r in rs),
                                 "truncated": sum(r["truncated"] for r in rs),
                                 "max_gpu_mem_mb": max((r["gpu_mem_mb"] or 0 for r in rs), default=0) or None}
    return {
        "funnel": {k: funnel(v) for k, v in groups.items() if v},
        "pot_failure_stage": dict(Counter(r["pot_failure"] for r in main if r["pot_failure"]).most_common()),
        "code_errors": dict(Counter(r["error_kind"] for r in main if r["error_kind"]).most_common()),
        "computation": {"n_with_verdict": len(with_verdict),
                        "computed_correct": sum(bool(r["computed_correct"]) for r in with_verdict),
                        "model_followed": sum(bool(r["model_followed_computed"]) for r in with_verdict),
                        "followed_and_correct_computation": sum(bool(r["model_followed_computed"] and r["computed_correct"])
                                                                for r in with_verdict)},
        "loose_matches": {"claims": sum(r["n_loose"] > 0 for r in main),
                          "fixed": sum(r["n_loose"] > 0 and r["outcome_vs_img"] == "fixed" for r in main),
                          "broke": sum(r["n_loose"] > 0 and r["outcome_vs_img"] == "broke" for r in main)},
        "truncated": {c: sum(bool(r[f"{c}_truncated"]) for r in main) for c in ("img", "pot", "pot_noexec")},
        "timing": timing}


def to_markdown(s: dict) -> str:
    L = ["# Chẩn đoán PoT\n", "## 1. Phễu PoT và kết cục so với IMG\n",
         "| Nhóm | n | có khung bảng | có code | chạy được | kết quả không rỗng | chèn vào prompt | đổi kết luận | "
         "fixed | broke | IMG % | POT % |", "|---" * 13 + "|"]
    for k, f in s["funnel"].items():
        L.append(f"| {k} | {f['n']} | {f['has_table_frame']} | {f['code']} | {f['exec_ok']} | {f['result_nonempty']} | "
                 f"{f['block_inserted']} | {f['changed_vs_img']} | {f.get('fixed', 0)} | {f.get('broke', 0)} | "
                 f"{f['acc_img']} | {f['acc_pot']} |")
    L += ["\n## 2. POT sai ở bước nào (claim POT sai, sau khi loại)\n", "| Bước | Số claim |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in s["pot_failure_stage"].items()]
    c = s["computation"]
    L += ["\n## 3. Phép tính có đúng không, model có theo không\n",
          f"- Claim có kết luận từ phép tính: {c['n_with_verdict']}",
          f"- Phép tính cho kết luận đúng nhãn: {c['computed_correct']}",
          f"- Model kết luận theo phép tính: {c['model_followed']} "
          f"(trong đó phép tính đúng: {c['followed_and_correct_computation']})",
          f"- Khớp nhãn lỏng: {s['loose_matches']['claims']} claim (fixed {s['loose_matches']['fixed']}, "
          f"broke {s['loose_matches']['broke']})",
          f"- Lỗi code: {s['code_errors'] or 'không có'}",
          f"- Bị cắt (chạm max_tokens): {s['truncated']}",
          "\n## 4. Tốc độ theo lượt (điểm nghẽn)\n",
          "| Lượt | request | giây | req/s | lô chậm nhất (s) | token ra | token ra lớn nhất | bị cắt | GPU MB lớn nhất |",
          "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {k} | {t['requests']} | {t['seconds']} | {t['req_per_s']} | {t['slowest_chunk_s']} | {t['output_tokens']} | "
          f"{t['max_output_tokens']} | {t['truncated']} | {t['max_gpu_mem_mb']} |" for k, t in s["timing"].items()]
    L += ["\nĐọc: phễu tụt mạnh ở bước nào thì đó là điểm hỏng chính (vd ít claim có code → prompt viết code; "
          "nhiều code_error:LookupError → khớp nhãn; nhiều model_ignored → khối bằng chứng chưa thuyết phục; "
          "nhiều computation_wrong → code tra sai ô hoặc sai phép). Nhãn chỉ dùng ở đây để chấm, không đi vào model."]
    return "\n".join(L) + "\n"


def run(cfg: dict, args) -> int:
    from sciverx.evaluation.report import run_dir_of
    run_dir = run_dir_of(cfg)
    if not (run_dir / "POT" / "verifier_outputs.jsonl").exists():
        print(f"[pot-diagnose] chưa có POT/verifier_outputs.jsonl trong {run_dir}")
        return 2
    rows = build_rows(run_dir, cfg)
    s = summarize(rows, run_dir)
    ev = run_dir / "eval"
    ev.mkdir(parents=True, exist_ok=True)
    with open(ev / "pot_claims.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (ev / "pot_diagnostics.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    (ev / "pot_diagnostics.md").write_text(to_markdown(s), encoding="utf-8")
    main = s["funnel"].get("all (after exclusion)", {})
    # chỉ ASCII: console Windows (cp1252) không in được tiếng Việt
    print(f"[pot-diagnose] {len(rows)} claims; fixed {main.get('fixed', 0)}, broke {main.get('broke', 0)}; "
          f"failure stages {s['pot_failure_stage']} -> {ev / 'pot_diagnostics.md'}")
    return 0
