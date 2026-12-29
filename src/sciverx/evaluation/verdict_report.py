"""Báo cáo kết luận của verifier: so các điều kiện trong một lượt chạy (vd B0, IMG, G1).

Đọc `<run_dir>/<điều kiện>/verifier_outputs.jsonl` (B0 do `b0-import` ghi). Với mỗi
điều kiện và mỗi cách chấm (pred_new chính, pred_old để đối chiếu paper):
- accuracy, macro-F1 từng lượt sinh (t0, t1_s1..3, b0); TB ± SD qua 3 seed; % nhất
  quán; accuracy bỏ phiếu đa số;
- % ok / parse_error / empty / error, % bị cắt;
- accuracy theo claim_type và theo nhãn (ở "lượt chính": t0, nếu không có thì b0);
- accuracy theo loại bằng chứng (table_only / table+chart / chart_only), cho từng lượt.
So với điều kiện tham chiếu (mặc định IMG), và luôn so G1 với IMG, trên CÙNG claim, cả tập và từng loại bằng chứng: McNemar chính xác và CI 95%
bootstrap theo bài, cho từng "góc nhìn" chung (t0, từng seed, majority); B0 (một lượt,
temperature 1.0, không seed) được so với từng lượt temperature 1.0 và với t0 của bên kia.
"""

from __future__ import annotations

from pathlib import Path
from statistics import NormalDist, mean, pstdev

from sciverx.chart_readings import X5IC_ALL
from sciverx.evaluation.retrieval_metrics import evidence_kind
from sciverx.evaluation.stats import cluster_bootstrap_diff, mcnemar_exact
from sciverx.evaluation.verdict_metrics import accuracy_f1, condition_summary, majority
from sciverx.schemas import GoldInfo, VerifierOutput
from sciverx.utils.claim_list import load_claim_list  # noqa: F401  (giữ tên cũ cho nơi gọi)
from sciverx.utils.io import read_jsonl

SEEDS = ("t1_s1", "t1_s2", "t1_s3")
ORDER = ("B0", "IMG", "IMG_WHITE", "IMG_ZOOM", "IMG_NOCTX", "G0", "G1", "X5", "X5I", "C1", "X5IC", "X5IC_FIX", "X5IC_ROUND",
         "X5IC_FAKE", "X5IC_ROUND_FAKE", "E0", "E1", "POT", "POT_NOEXEC")


def load_conditions(run_dir: Path) -> dict[str, list[VerifierOutput]]:
    found = {p.parent.name: read_jsonl(p, VerifierOutput) for p in Path(run_dir).glob("*/verifier_outputs.jsonl")}
    return {k: found[k] for k in sorted(found, key=lambda c: (ORDER.index(c) if c in ORDER else 99, c))}


def views(outputs: list[VerifierOutput], use: str) -> dict[str, dict[str, bool | None]]:
    """Tên góc nhìn → claim_id → dự đoán. Gồm từng lượt sinh và 'majority' (≥ 3 seed)."""
    v: dict[str, dict[str, bool | None]] = {}
    for o in outputs:
        v.setdefault(o.sample_name, {})[o.claim_id] = getattr(o, use)
    seeds = [s for s in SEEDS if s in v]
    if len(seeds) >= 3:
        ids = set.intersection(*(set(v[s]) for s in seeds))
        v["majority"] = {c: majority([v[s][c] for s in seeds]) for c in ids}
    return v


def main_view(v: dict) -> str:
    for name in ("t0", "b0", "majority", *SEEDS):
        if name in v:
            return name
    return next(iter(v))


def _acc_by(preds: dict[str, bool | None], golds: dict[str, GoldInfo], key) -> dict[str, dict]:
    groups: dict[str, list[str]] = {}
    for c in preds:
        groups.setdefault(str(key(golds[c])), []).append(c)
    return {g: accuracy_f1([preds[c] for c in ids], [golds[c].label for c in ids]) for g, ids in sorted(groups.items())}


def summarize_condition(outputs: list[VerifierOutput], golds: dict[str, GoldInfo]) -> dict:
    out: dict = {"n_outputs": len(outputs)}
    base = condition_summary(outputs, golds, "pred_new", SEEDS)
    out["status_pct"] = base.get("status_pct", {})
    out["truncated_pct"] = base.get("truncated_pct", 0.0)
    for use in ("pred_new", "pred_old"):
        v = views(outputs, use)
        res: dict = {"samples": {name: accuracy_f1(list(p.values()), [golds[c].label for c in p])
                                 for name, p in v.items()}}
        accs = [res["samples"][s]["accuracy"] for s in SEEDS if s in res["samples"]]
        if len(accs) > 1:
            res["seed_mean"], res["seed_sd"] = mean(accs), pstdev(accs)
            ids = set.intersection(*(set(v[s]) for s in SEEDS if s in v))
            res["consistent_pct"] = 100 * sum(len({v[s][c] for s in SEEDS if s in v}) == 1 for c in ids) / len(ids)
        mv = main_view(v)
        res["main_view"] = mv
        res["by_claim_type"] = _acc_by(v[mv], golds, lambda g: g.claim_type)
        res["by_label"] = _acc_by(v[mv], golds, lambda g: "Entailed" if g.label else "Refuted")
        res["by_evidence"] = {name: _acc_by(p, golds, evidence_kind) for name, p in v.items()}
        out[use] = res
    return out


def error_claims(conds: dict[str, list[VerifierOutput]]) -> set[str]:
    """Claim có lỗi chạy (status=error: engine sập, run_error…) ở BẤT KỲ điều kiện / lượt nào."""
    return {o.claim_id for outs in conds.values() for o in outs if o.status == "error"}


def d_prime(pred: dict[str, bool | None], ids: list[str], golds: dict[str, GoldInfo]) -> float | None:
    """Độ phân biệt claim đúng với claim sai: z(tỉ lệ "yes" ở Entailed) - z(tỉ lệ "yes" ở Refuted), hiệu chỉnh +0,5/+1.
    Chỉ trả lời "yes" nhiều hơn thì accuracy từng nhãn đổi nhưng d' gần như không đổi. None nếu chỉ có một nhãn."""
    z = []
    for want in (True, False):
        c = [i for i in ids if golds[i].label is want]
        if not c:
            return None
        z.append(NormalDist().inv_cdf((sum(pred[i] is True for i in c) + 0.5) / (len(c) + 1)))
    return z[0] - z[1]


def compare(a_out: list[VerifierOutput], b_out: list[VerifierOutput], golds: dict[str, GoldInfo],
            paper_of: dict[str, str] | None, use: str = "pred_new", n_boot: int = 1000, seed: int = 2026,
            exclude: set[str] | None = None, prereg: set[str] | None = None) -> dict:
    """So B với A (A = tham chiếu). Trả {góc_nhìn: {acc_a, acc_b, diff, ci, mcnemar}}.
    Kế hoạch X1 bước 2d: phân tích chính LOẠI các claim trong `exclude` (lỗi chạy ở bất kỳ điều
    kiện nào) và trong `prereg` (danh sách chốt trước, vd bảng chữ không đạt H2) khỏi cả hai
    bên; acc_a_keep / acc_b_keep / diff_keep báo kèm khi GIỮ claim lỗi chạy (lỗi = sai) nhưng
    vẫn loại `prereg`. n_excluded_error / n_excluded_prereg đếm riêng từng loại."""
    exclude = exclude or set()
    prereg = prereg or set()
    va, vb = views(a_out, use), views(b_out, use)
    pairs = [(n, n) for n in va if n in vb]
    if "b0" in vb and "b0" not in va:      # B0 (một lượt, temp 1.0) so với từng lượt của tham chiếu
        pairs += [(n, "b0") for n in (*SEEDS, "t0") if n in va]
    if "b0" in va and "b0" not in vb:
        pairs += [("b0", n) for n in (*SEEDS, "t0") if n in vb]
    out = {}
    for na, nb in pairs:
        all_ids = sorted(set(va[na]) & set(vb[nb]))
        keep_ids = [c for c in all_ids if c not in prereg]          # chỉ loại danh sách chốt trước
        ids = [c for c in keep_ids if c not in exclude]              # loại thêm claim lỗi chạy
        if not ids:
            continue
        ok = lambda v, c: v[c] is not None and v[c] == golds[c].label  # noqa: E731
        ca = {c: ok(va[na], c) for c in ids}
        cb = {c: ok(vb[nb], c) for c in ids}
        row = {"n": len(ids), "n_excluded": len(all_ids) - len(ids),
               "n_excluded_error": len(keep_ids) - len(ids), "n_excluded_prereg": len(all_ids) - len(keep_ids),
               "acc_a": sum(ca.values()) / len(ids), "acc_b": sum(cb.values()) / len(ids)}
        row["diff"] = row["acc_b"] - row["acc_a"]
        row["d_a"], row["d_b"] = d_prime(va[na], ids, golds), d_prime(vb[nb], ids, golds)
        row["acc_a_keep"] = sum(ok(va[na], c) for c in keep_ids) / len(keep_ids)
        row["acc_b_keep"] = sum(ok(vb[nb], c) for c in keep_ids) / len(keep_ids)
        row["diff_keep"] = row["acc_b_keep"] - row["acc_a_keep"]
        # tỷ lệ claim hai bên cho CÙNG kết luận (kiểm đối xứng ở T=0, kế hoạch X1 bước 4b)
        row["agree"] = sum(va[na][c] == vb[nb][c] for c in ids) / len(ids)
        mc = mcnemar_exact([ca[c] for c in ids], [cb[c] for c in ids])
        row.update({"a_only_correct": mc["b"], "b_only_correct": mc["c"], "mcnemar_p": mc["p_value"]})
        if paper_of:
            bs = cluster_bootstrap_diff(ca, cb, {c: paper_of[c] for c in ids}, n_boot=n_boot, seed=seed)
            row.update({"ci_low": bs["ci_low"], "ci_high": bs["ci_high"]})
        out[na if na == nb else f"{na}~{nb}"] = row
    return out


def build_report(run_dir: Path, golds: dict[str, GoldInfo], paper_of: dict[str, str] | None,
                 reference: str = "IMG", n_boot: int = 1000, prereg_exclude: set[str] | None = None,
                 calibrate: list[str] | None = None) -> dict:
    """`prereg_exclude`: claim loại khỏi phân tích CHÍNH, chốt trước khi chạy (vd bảng chuẩn
    không đạt H2); None = không khai báo danh sách. Khi CÓ khai báo (kể cả danh sách rỗng),
    mỗi so sánh in thêm một dòng `/all_claims` chỉ loại claim lỗi chạy.
    `calibrate`: điều kiện được hiệu chỉnh lệch yes không dùng nhãn (verifier/calibration.py); mỗi điều kiện X
    thêm điều kiện ảo X_CAL (cùng câu trả lời, chỉ đổi kết luận) và dòng so sánh X_CAL_vs_X."""
    conds = load_conditions(run_dir)
    excl = error_claims(conds)
    calib = {}
    for name in calibrate or []:
        if name in conds:
            from sciverx.verifier.calibration import batch_calibrate
            by_sample: dict[str, list] = {}
            for o in conds[name]:
                by_sample.setdefault(o.sample_name, []).append(o)
            new = []
            for sn, outs in by_sample.items():
                cal, calib[f"{name}/{sn}"] = batch_calibrate(outs)
                new += cal
            conds[f"{name}_CAL"] = new
    declared = prereg_exclude is not None
    prereg = set(prereg_exclude or ())
    from sciverx.verifier.scoring import SCORER_VERSION
    rep: dict = {"run_dir": str(run_dir), "reference": reference, "scorer": SCORER_VERSION,
                 "excluded_error_claims": sorted(excl), "exclude_list_declared": declared,
                 "excluded_preregistered": sorted(prereg),
                 "conditions": {}, "compare": {}, "calibration": calib}
    for name, outs in conds.items():
        rep["conditions"][name] = summarize_condition(outs, golds)
    pairs = [(name, reference) for name in conds if name != reference and reference in conds]
    if reference != "IMG" and {"G1", "IMG"} <= set(conds):
        pairs.append(("G1", "IMG"))                  # chỉ khác dạng bảng: chữ hay ảnh
    if {"POT", "POT_NOEXEC"} <= set(conds):
        pairs.append(("POT", "POT_NOEXEC"))          # chỉ khác chạy code hay không
    if reference != "G1" and {"X5", "G1"} <= set(conds):
        pairs.append(("X5", "G1"))                   # chỉ khác khối ghi chú M4/M5
    if reference != "IMG" and {"X5IC", "IMG"} <= set(conds):
        pairs.append(("X5IC", "IMG"))                # chỉ khác hai khối ghi chú (bảng + biểu đồ)
    if reference != "X5" and {"X5I", "X5"} <= set(conds):
        pairs.append(("X5I", "X5"))                  # cùng ghi chú, chỉ khác bảng ảnh hay chữ
    # bảng đúng hay của biểu đồ khác; sửa ảnh và token khi đọc biểu đồ; sửa lời ghi chú
    for name, ref in (("X5IC", "X5IC_FAKE"), ("X5IC_FIX", "X5IC"), ("X5IC_ROUND", "X5IC_FIX"),
                      ("X5IC_ROUND", "X5IC_ROUND_FAKE"), ("IMG_ZOOM", "IMG_WHITE")):
        if reference != ref and {name, ref} <= set(conds):
            pairs.append((name, ref))
    if reference != "B0" and "B0" in conds:          # code gốc, khi mốc là IMG (góc nhìn "b0~t0")
        pairs += [(name, "B0") for name in conds if name in X5IC_ALL]
    pairs += [(f"{n}_CAL", n) for n in calibrate or [] if f"{n}_CAL" in conds and reference != n]
    kinds = sorted({evidence_kind(golds[o.claim_id]) for outs in conds.values() for o in outs})
    for name, ref in pairs:
        for use in ("pred_new", "pred_old"):
            key = f"{name}_vs_{ref}/{use}"
            rep["compare"][key] = compare(conds[ref], conds[name], golds, paper_of, use,
                                          n_boot=n_boot, exclude=excl, prereg=prereg)
            if use == "pred_new" and len(kinds) > 1:
                for k in kinds:
                    a, b = ([o for o in conds[c] if evidence_kind(golds[o.claim_id]) == k] for c in (ref, name))
                    rep["compare"][f"{key}/{k}"] = compare(a, b, golds, paper_of, use,
                                                           n_boot=n_boot, exclude=excl, prereg=prereg)
                    if declared:   # cùng nhóm, không loại claim nào (bảng chữ hỏng là lỗi của chính G1)
                        rep["compare"][f"{key}/{k}/all_claims"] = compare(a, b, golds, paper_of, use,
                                                                          n_boot=n_boot, exclude=excl)
            # chỉ claim có biểu đồ: nhóm mà nguồn số liệu biểu đồ tác động tới
            if use == "pred_new" and "X5IC_FIX" in conds and name in ("X5IC", "X5IC_FIX", "X5IC_ROUND"):
                for lab, want in (("", (True, False)), ("/label=Entailed", (True,)), ("/label=Refuted", (False,))):
                    a, b = ([o for o in conds[c] if golds[o.claim_id].label in want
                             and evidence_kind(golds[o.claim_id]) in ("chart_only", "table+chart")] for c in (ref, name))
                    rep["compare"][f"{key}/has_chart{lab}"] = compare(a, b, golds, paper_of, use,
                                                                      n_boot=n_boot, exclude=excl, prereg=prereg)
            if use == "pred_new":   # điều kiện kèm của tiêu chí: không tụt có ý nghĩa ở claim đúng / claim sai
                for lab, want in (("Entailed", True), ("Refuted", False)):
                    a, b = ([o for o in conds[c] if golds[o.claim_id].label is want] for c in (ref, name))
                    rep["compare"][f"{key}/label={lab}"] = compare(a, b, golds, paper_of, use,
                                                                   n_boot=n_boot, exclude=excl, prereg=prereg)
            if declared:
                rep["compare"][key + "/all_claims"] = compare(conds[ref], conds[name], golds, paper_of, use,
                                                              n_boot=n_boot, exclude=excl)
    return rep


def _p(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.1f}"


def to_markdown(rep: dict) -> str:
    L = [f"# Báo cáo verifier\n\nLượt chạy: `{rep['run_dir']}` · tham chiếu: **{rep['reference']}**\n",
         "## 1. Accuracy (pred_new; pred_old trong ngoặc)\n",
         "| Điều kiện | t0 | TB 3 seed ± SD | Majority | B0 | % parse_error | % rỗng | % lỗi | % bị cắt |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, c in rep["conditions"].items():
        n, o = c["pred_new"], c["pred_old"]

        def cell(view, n=n, o=o):
            s, t = n["samples"].get(view), o["samples"].get(view)
            return f"{_p(s['accuracy'])} ({_p(t['accuracy'])})" if s else "—"
        seeds = (f"{_p(n['seed_mean'])} ± {_p(n['seed_sd'])} ({_p(o['seed_mean'])})"
                 if "seed_mean" in n else "—")
        st = c["status_pct"]
        L.append(f"| {name} | {cell('t0')} | {seeds} | {cell('majority')} | {cell('b0')} | "
                 f"{st.get('parse_error', 0):.1f} | {st.get('empty', 0):.1f} | {st.get('error', 0):.1f} | "
                 f"{c['truncated_pct']:.1f} |")
    for k, info in (rep.get("calibration") or {}).items():
        L.append(f"\nHiệu chỉnh lệch yes `{k}` ({info['version']}, không dùng nhãn): độ lệch theo prompt "
                 f"{info['bias_by_prompt']}; có điểm {info['n_scored']}/{info['n']}; "
                 f"yes→no {info['yes_to_no']}, no→yes {info['no_to_yes']}.")
    L += ["\n## 2. Theo loại claim và nhãn (pred_new, lượt chính)\n"]
    types = sorted({t for c in rep["conditions"].values() for t in c["pred_new"]["by_claim_type"]})
    L += ["| Điều kiện (lượt) | " + " | ".join(types) + " | Entailed | Refuted |",
          "|---" * (len(types) + 3) + "|"]
    for name, c in rep["conditions"].items():
        n = c["pred_new"]
        row = [_p(n["by_claim_type"].get(t, {}).get("accuracy")) for t in types]
        lab = [_p(n["by_label"].get(k, {}).get("accuracy")) for k in ("Entailed", "Refuted")]
        L.append(f"| {name} ({n['main_view']}) | " + " | ".join(row + lab) + " |")
    kinds = sorted({k for c in rep["conditions"].values()
                    for groups in c["pred_new"]["by_evidence"].values() for k in groups})
    L += ["\n### Theo loại bằng chứng (mọi claim, chưa trừ danh sách loại; pred_new, pred_old trong ngoặc)\n",
          "| Điều kiện (lượt) | " + " | ".join(kinds) + " |", "|---" * (len(kinds) + 1) + "|"]
    for name, c in rep["conditions"].items():
        for view, groups in c["pred_new"]["by_evidence"].items():
            old = c["pred_old"]["by_evidence"].get(view, {})
            row = [f"{_p(groups[k]['accuracy'])} ({_p(old.get(k, {}).get('accuracy'))})" if k in groups else "—"
                   for k in kinds]
            L.append(f"| {name} ({view}) | " + " | ".join(row) + " |")
    L += [f"\n## 3. So với {rep['reference']} trên cùng claim\n",
          f"Chấm chính: `pred_new` ({rep.get('scorer', '?')}). Loại {len(rep.get('excluded_error_claims', []))} "
          f"claim có lỗi chạy ở bất kỳ điều kiện nào khỏi cả hai bên; cột 'Δ giữ lỗi' tính khi giữ các claim "
          f"lỗi chạy (lỗi = sai)."
          + (f" Phân tích chính loại thêm {len(rep['excluded_preregistered'])} claim chốt trước khi chạy "
             f"(`eval.exclude_claims_file`, sha256 `{(rep.get('exclude_claims_file') or {}).get('sha256', '?')[:12]}`, "
             f"vd bảng chuẩn không đạt H2); dòng `/all_claims` tính trên mọi claim, chỉ để báo kèm."
             if rep.get("exclude_list_declared") else "") + "\n",
          "| So sánh | Góc nhìn | n | Acc tham chiếu | Acc | Δ (điểm) | CI 95% (bootstrap theo bài) | McNemar p | Δ giữ lỗi | % cùng kết luận | d′ tham chiếu → d′ |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, rows in rep["compare"].items():
        for view, r in rows.items():
            d = "—" if r.get("d_a") is None else f"{r['d_a']:.2f} → {r['d_b']:.2f}"
            ci = f"[{_p(r['ci_low'])}, {_p(r['ci_high'])}]" if "ci_low" in r else "—"
            L.append(f"| {key} | {view} | {r['n']} | {_p(r['acc_a'])} | {_p(r['acc_b'])} | "
                     f"{100 * r['diff']:+.1f} | {ci} | {r['mcnemar_p']:.4f} | {100 * r.get('diff_keep', r['diff']):+.1f} | "
                     f"{_p(r['agree'])} | {d} |")
    L += ["\nĐọc: `A_vs_B`: B là tham chiếu, Δ > 0 nghĩa là A tốt hơn B. Chỉ coi là khác biệt khi CI không chứa 0 "
          "và p < 0,05. pred_old là cách chấm của paper; dùng để đối chiếu, không dùng kết luận."]
    return "\n".join(L) + "\n"
