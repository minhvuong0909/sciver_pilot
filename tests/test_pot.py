"""PoT: khung bảng, sandbox, prompt, stage hai lượt với model giả, báo cáo POT so IMG."""

import argparse
import json
from pathlib import Path

import pytest

from sciverx import cli
from sciverx.config import load_config
from sciverx.llm import ScriptedLLM
from sciverx.m1_prepare import tables_path
from sciverx.m1_prepare.units import whitespace_counter as wc
from sciverx.pot import prompts as pp
from sciverx.pot.prompts import cells_used
from sciverx.pot.sandbox import check_code, extract_code, run_code, trim_unparsable
from sciverx.pot.stage import _attempt
from sciverx.pot.table_frame import describe, frame_ok, table_frame
from sciverx.schemas import SourceCell, TableRecord, VerifierOutput, VerifierRequest
from sciverx.utils.io import read_jsonl
from sciverx.verifier.prompts import COT_PROMPT

ROOT = Path(__file__).resolve().parents[1]


def _rec(cells, n_header_rows=1, table_id="1"):
    return TableRecord(table_record_id=f"p::{table_id}::G1", paper_id="p", table_id=table_id, condition="G1",
                       extractor="gold_json", caption="Table 1: Results.", cells=cells, n_header_rows=n_header_rows,
                       status="ok")


def _c(r, c, text, header=False, bold=None, colspan=1):
    return SourceCell(cell_id=f"r{r}c{c}", row=r, col=c, colspan=colspan, is_header=header, text_raw=text,
                      text_norm=text, bold=bold)


TWO_LEVEL = _rec([_c(0, 0, "Model", True), _c(0, 1, "CIFAR", True, colspan=2), _c(1, 0, "", True),
                  _c(1, 1, "Acc", True), _c(1, 2, "F1", True), _c(2, 0, "BERT"), _c(2, 1, "90.9 ± 0.2"),
                  _c(2, 2, "88.0"), _c(3, 0, "Ours"), _c(3, 1, "92.4 [*]", bold=True), _c(3, 2, "n/a")],
                 n_header_rows=2)


# ------------------------------------------------------------------ khung bảng

def test_frame_keeps_multilevel_headers_numbers_and_bold():
    f = table_frame(TWO_LEVEL, "T1")
    assert f["columns"] == ["CIFAR / Acc", "CIFAR / F1"] and [r["label"] for r in f["rows"]] == ["BERT", "Ours"]
    ours = f["rows"][1]["cells"]
    assert ours["CIFAR / Acc"] == {"text": "92.4 [*]", "num": 92.4, "bold": True}
    assert ours["CIFAR / F1"]["num"] is None and f["rows"][0]["cells"]["CIFAR / Acc"]["num"] == 90.9
    assert frame_ok(f) and "'CIFAR / Acc'" in describe(f) and "1 cells are in bold" in describe(f)
    assert table_frame(_rec([]), "T1") is None and not frame_ok(None)


def test_frame_dedupes_and_fills_empty_labels():
    f = table_frame(_rec([_c(0, 0, "", True), _c(0, 1, "", True), _c(0, 2, "", True), _c(1, 0, "A"),
                          _c(1, 1, "1"), _c(1, 2, "2"), _c(2, 0, "A"), _c(2, 1, "3"), _c(2, 2, "4")]), "T1")
    assert f["columns"] == ["C1", "C2"] and [r["label"] for r in f["rows"]] == ["A", "A #2"]


# ------------------------------------------------------------------ sandbox

def test_sandbox_runs_lookups_and_math():
    f = table_frame(TWO_LEVEL, "T1")
    code = ("a = cell('T1', 'ours', 'acc')\nb = cell('T1', 'BERT', 'CIFAR / Acc')\n"
            "result = {'gain': round(a - b, 2), 'pct': round(pct_change(b, a), 2), 'bold': is_bold('T1', 'Ours', 'Acc'),"
            " 'best': max(col_values('T1', 'Acc'), key=col_values('T1', 'Acc').get), 'sqrt': math.sqrt(4)}")
    r = run_code(code, [f])
    assert r.ok and r.result == {"gain": 1.5, "pct": 1.65, "bold": True, "best": "Ours", "sqrt": 2.0}


@pytest.mark.parametrize("code,msg", [
    ("import os\nresult = {}", "import not allowed"), ("result = open('x')", "name not allowed: open"),
    ("result = ().__class__", "attribute not allowed"), ("def f(:\n  pass", "SyntaxError")])
def test_sandbox_rejects_unsafe_or_broken_code(code, msg):
    assert msg in check_code(code)
    assert not run_code(code, []).ok


def test_sandbox_reports_lookup_errors_timeouts_and_non_dict_results():
    f = table_frame(TWO_LEVEL, "T1")
    r = run_code("result = {'x': cell('T1', 'GPT', 'Acc')}", [f])
    assert not r.ok and r.error.startswith("LookupError") and "candidates" in r.error
    r = run_code("result = {'x': cell('T1', 'Ours', 'F1')}", [f])
    assert not r.ok and "has no number" in r.error
    assert run_code("while True:\n    pass", [f], timeout_s=1).error == "timeout after 1s"
    assert run_code("result = 3", [f]).result == {"result": 3}


def test_extract_code_and_insert_block():
    assert extract_code("text\n```python\nresult = {}\n```\nmore") == "result = {}"
    assert extract_code("no code here") is None
    img = COT_PROMPT["direct"].substitute(claim="c", context="x", caption="t")
    out = pp.insert_block(img, "BLOCK")
    assert out.index("BLOCK") < out.index("Your task") and out.index("Caption: t") < out.index("BLOCK")
    out2 = pp.insert_block(COT_PROMPT["parallel"].substitute(claim="c", context="x", caption1="a", caption2="b"), "B")
    assert out2.index("B\n\nYou will be provided") > 0
    assert pp.evidence_block("exec", result={}) is None and pp.evidence_block("noexec", code=None) is None
    assert pp.evidence_block("noexec", code="result = {}", result={}) is None              # cùng tập claim với POT
    assert "result = {}" not in pp.CODE_PROMPT                                             # 7B chép nguyên mẫu này


# ------------------------------------------------------------------ stage hai lượt

GOOD = "```python\nresult = {'Ours F1': cell('T1', 'Ours', 'F1'), 'Ours > BERT': cell('T1','Ours','F1') > cell('T1','BERT','F1')}\n```"
BAD = "```python\nresult = {'x': cell('T1', 'GPT-4', 'F1')}\n```"


def _responder(req):
    if "Do NOT decide whether the claim is true" in req.prompt:
        return BAD if "analytical claim" in req.prompt else GOOD
    return "Reasoning. Therefore, the final answer is: Answer: yes"


def _cfg(mini_sciver, tmp_path):
    return {"split": "validation", "seed_global": 2026, "experiment": "t_pot",
            "paths": {"data_root": str(mini_sciver), "work": str(tmp_path / "w"), "outputs": str(tmp_path / "o")},
            "selection": {"allow_mixed": True}, "m1": {"gold": {"audit_random_n": 1}},
            "verifier": {"setting": "S-oracle", "table_conditions": ["IMG"], "unified": False, "model": "mock",
                         "max_tokens": 32, "samples": [{"name": "t0", "temperature": 0.0, "seed": 0}]},
            "pot": {"variants": [{"name": "POT", "mode": "exec"}, {"name": "POT_NOEXEC", "mode": "noexec"}]},
            "eval": {"reference": "IMG", "bootstrap_n": 20}}


def test_pot_stage_two_passes_fallback_and_resume(mini_sciver, tmp_path):
    for pid in ("2409.00001v1", "2409.00002v2"):
        (mini_sciver / "images" / f"{pid}_figure_1.png").write_bytes(b"\x89PNG fake chart")
    cfg = _cfg(mini_sciver, tmp_path)
    for st in ("select", "sources", "gold", "normalize"):
        assert cli.resolve_stage(st)(cfg, argparse.Namespace()) == 0
    llm = ScriptedLLM(responder=_responder)
    assert cli.resolve_stage("verify")(cfg, argparse.Namespace(), llm=llm, count=wc, load_image=lambda p: b"") == 0
    assert cli.resolve_stage("pot")(cfg, argparse.Namespace(), llm=llm, load_image=lambda p: b"") == 0
    run_dir = next((tmp_path / "o").iterdir())
    img = {r.claim_id: r for r in read_jsonl(run_dir / "IMG" / "verifier_requests.jsonl", VerifierRequest)}
    pot = {r.claim_id: r for r in read_jsonl(run_dir / "POT" / "verifier_requests.jsonl", VerifierRequest)}
    noexec = {r.claim_id: r for r in read_jsonl(run_dir / "POT_NOEXEC" / "verifier_requests.jsonl", VerifierRequest)}
    assert set(pot) == {"validation-0", "validation-2", "validation-3", "validation-4"} <= set(img)
    assert "Computed evidence" in pot["validation-0"].text and '"Ours F1": 92.4' in pot["validation-0"].text
    assert pot["validation-0"].prompt_id == "pot_v1" and pot["validation-0"].image_sha256 == img["validation-0"].image_sha256
    assert "it was not run" in noexec["validation-0"].text and "Computed evidence" not in noexec["validation-0"].text
    # validation-4 (analytical): code lỗi tra ô → lượt 2 giống hệt IMG
    assert pot["validation-4"].request_hash == img["validation-4"].request_hash
    trace = {t["claim_id"]: t for t in map(json.loads, (run_dir / "POT" / "pot_trace.jsonl").read_text("utf-8").splitlines())}
    assert trace["validation-0"]["exec_ok"] and not trace["validation-4"]["exec_ok"]
    assert "LookupError" in trace["validation-4"]["error"]
    outs = read_jsonl(run_dir / "POT" / "verifier_outputs.jsonl", VerifierOutput)
    assert len(outs) == 4 and all(o.table_condition == "POT" and o.pred_new is True for o in outs)
    summary = json.loads((run_dir / "POT" / "pot_summary.json").read_text("utf-8"))
    assert summary["n_claims"] == 4 and summary["n_exec_ok"] == 3 and summary["n_nonempty"] == 3
    # ô đã tra (nhãn hàng/cột thật) nằm trong khối bằng chứng và trong trace
    assert "T1 row 'Ours', column 'F1' = 92.4" in pot["validation-0"].text
    assert {"table": "T1", "row": "Ours", "col": "F1", "asked_row": "Ours", "asked_col": "F1", "value": "92.4",
            "match": "exact"} in trace["validation-0"]["lookups"] and trace["validation-0"]["n_loose"] == 0
    # request giống hệt IMG → chép câu trả lời IMG, không sinh lại (POT_NOEXEC của claim này có code nên tự sinh)
    img_out = {o.claim_id: o for o in read_jsonl(run_dir / "IMG" / "verifier_outputs.jsonl", VerifierOutput)}
    pot_out = {o.claim_id: o for o in outs}
    assert pot_out["validation-4"].reused_from == "IMG" and pot_out["validation-4"].response == img_out["validation-4"].response
    assert pot_out["validation-0"].reused_from is None
    assert summary["n_reused_from_img"] == {"POT": 1, "POT_NOEXEC": 1} and summary["reuse_img"] is True
    sent = [r.prompt for r in llm.requests]
    assert sum(r == img["validation-4"].text for r in sent) == 1                  # chỉ lượt IMG gửi request này
    # không lộ nhãn đáp án: prompt và trace không có Entailed/Refuted hay trường giải thích của dataset
    blob = (run_dir / "POT" / "pot_trace.jsonl").read_text("utf-8") + "".join(r.text for r in pot.values()) \
        + "".join(r.text for r in noexec.values()) + "".join(sent)
    assert not any(w in blob for w in ("Entailed", "Refuted", "LEAK", "perturbed", "origin_statement"))

    n_calls = len(llm.requests)
    assert cli.resolve_stage("pot")(cfg, argparse.Namespace(), llm=llm, load_image=lambda p: b"") == 0
    assert len(llm.requests) == n_calls                                  # chạy lại: không gọi model nữa
    assert len(read_jsonl(run_dir / "POT" / "verifier_requests.jsonl", VerifierRequest)) == 4

    from sciverx.evaluation import verdict_report as vr
    from sciverx.evaluation.gold_access import load_gold
    rep = vr.build_report(run_dir, load_gold(tmp_path / "w" / "validation" / "gold.jsonl"), None, "IMG")
    assert {"POT_vs_IMG/pred_new", "POT_NOEXEC_vs_IMG/pred_new", "POT_vs_POT_NOEXEC/pred_new"} <= set(rep["compare"])

    # log tốc độ theo lô và chẩn đoán PoT
    timing = [json.loads(x) for x in (run_dir / "POT" / "timing.jsonl").read_text("utf-8").splitlines()]
    assert {t["label"] for t in timing} == {"pot code", "pot repair", "pot POT"} and all("req_per_s" in t for t in timing)
    assert (run_dir / "IMG" / "timing.jsonl").exists() and "code_pass_s" in summary["timing_s"]
    assert cli.resolve_stage("pot-diagnose")(cfg, argparse.Namespace()) == 0
    import csv
    rows = {r["claim_id"]: r for r in csv.DictReader(open(run_dir / "eval" / "pot_claims.csv", encoding="utf-8-sig"))}
    assert rows["validation-0"]["computed"] == "support" and rows["validation-0"]["outcome_vs_img"] == "same_right"
    assert rows["validation-2"]["pot_failure"] == "computation_wrong"           # nhãn sai, phép tính "support"
    assert rows["validation-4"]["pot_reused_from_img"] == "True" and rows["validation-4"]["error_kind"] == "LookupError"
    diag = json.loads((run_dir / "eval" / "pot_diagnostics.json").read_text("utf-8"))
    f = diag["funnel"]["all (after exclusion)"]
    assert (f["n"], f["has_table_frame"], f["exec_ok"], f["block_inserted"]) == (4, 4, 3, 3)
    assert diag["pot_failure_stage"] == {"computation_wrong": 1} and "pot code" in diag["timing"]
    assert "Chẩn đoán PoT" in (run_dir / "eval" / "pot_diagnostics.md").read_text("utf-8")


def test_pot_config_loads_with_own_prep_dir_and_variants():
    c = load_config(ROOT / "configs" / "experiments" / "pot_cloud_t0.yaml")
    assert c["paths"]["work"] == "data/processed_tables" and c["selection"] == {"allow_mixed": True, "include_no_table": False}
    assert c["verifier"]["table_conditions"] == ["IMG"] and c["eval"]["reference"] == "IMG"
    assert [v["name"] for v in c["pot"]["variants"]] == ["POT", "POT_NOEXEC"]
    assert c["eval"]["exclude_claims_file"] == "configs/experiments/x1_cloud_full_t0_exclude.txt"


def test_coverage_script_counts_usable_tables_and_numeric_claims(mini_sciver, tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("pot_coverage", ROOT / "scripts" / "pot_coverage.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = _cfg(mini_sciver, tmp_path)
    for st in ("select", "sources", "gold", "normalize"):
        assert cli.resolve_stage(st)(cfg, argparse.Namespace()) == 0
    res = mod.coverage(cfg)
    assert res["n_tables"] == res["n_tables_usable"] == 5             # 4 claim có bảng, claim 2 có 2 bảng
    g = res["groups"]["all"]["all_claims"]
    assert g["n"] == 4 and g["pct_usable_tables"] == 100.0 and g["pct_usable_and_numeric"] == 100.0   # câu giả có mã bài (số)
    assert res["groups"]["table+chart"]["all_claims"]["n"] == 1


def test_loose_label_match_is_recorded_and_flagged_in_the_prompt():
    f = table_frame(_rec([_c(0, 0, "Model", True), _c(0, 1, "F1", True), _c(1, 0, "RoBERTa"), _c(1, 1, "91.0"),
                          _c(2, 0, "Ours"), _c(2, 1, "92.4")]), "T1")
    r = run_code("result = {'bert': cell('T1', 'BERT', 'F1'), 'col': col_values('T1', 'f1')}", [f])
    assert r.ok and r.result["bert"] == 91.0
    assert r.lookups[0] == {"table": "T1", "row": "RoBERTa", "col": "F1", "asked_row": "BERT", "asked_col": "F1",
                            "value": "91.0", "match": "loose"}
    assert r.lookups[1]["col"] == "F1" and r.lookups[1]["match"] == "exact"
    block = pp.evidence_block("exec", result=r.result, lookups=r.lookups)
    assert "T1 row 'RoBERTa', column 'F1' = 91.0 (asked for row 'BERT', column 'F1'; partial label match)" in block


def test_reuse_requires_same_hash_sample_and_ok_status():
    from sciverx.pot.stage import reuse_img_outputs
    from sciverx.verifier.build_inputs import BuiltInput
    from sciverx.verifier.request_hash import make_request
    s = {"name": "t0", "temperature": 0.0, "seed": 0}
    b = BuiltInput(make_request("c1", "sciver_p1", "prompt", []), [])
    base = dict(claim_id="c1", run_id="r", system="P0", evidence_setting="S-oracle", table_condition="IMG",
                prompt_id="sciver_p1", request_hash=b.request.request_hash, sample_name="t0", temperature=0.0,
                seed=0, response="Answer: yes", finish_reason="stop", n_images=0, pred_new=True)
    ok = VerifierOutput(**base)
    assert [o.reused_from for o in reuse_img_outputs([b], {("c1", "t0"): ok}, s, "POT", {})] == ["IMG"]
    assert reuse_img_outputs([b], {("c1", "t0"): ok}, s, "POT", {("c1", "t0"): b.request.request_hash}) == []  # đã có
    # đầu ra cũ của prompt KHÁC (vd lượt thử với prompt trước) không chặn việc chép câu trả lời IMG
    assert len(reuse_img_outputs([b], {("c1", "t0"): ok}, s, "POT", {("c1", "t0"): "old-hash"})) == 1
    for change in ({"request_hash": "other"}, {"status": "error"}, {"seed": 1}, {"temperature": 1.0}):
        assert reuse_img_outputs([b], {("c1", "t0"): ok.model_copy(update=change)}, s, "POT", {}) == []


def test_transparent_image_counter_separates_black_from_harmless(tmp_path):
    import importlib.util
    from PIL import Image
    spec = importlib.util.spec_from_file_location("cti", ROOT / "scripts" / "count_transparent_images.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    black = Image.new("RGBA", (40, 40), (0, 0, 0, 0))                # nền trong suốt, màu dưới là đen
    black.paste((0, 0, 0, 255), (5, 5, 35, 10))                        # "chữ" đen
    black.save(tmp_path / "black.png")
    Image.new("RGBA", (40, 40), (255, 255, 255, 0)).save(tmp_path / "white.png")   # trong suốt, dưới là trắng
    Image.new("RGB", (40, 40), (255, 255, 255)).save(tmp_path / "opaque.png")
    b, w, o = (mod.inspect_image(tmp_path / f) for f in ("black.png", "white.png", "opaque.png"))
    assert b["transparent"] and b["black"] and b["dark_share"] == 1.0
    assert w["transparent"] and not w["black"] and not o["transparent"] and not o["black"]


def test_per_claim_log_lines_flag_problems_without_labels(tmp_path, capsys):
    from sciverx.utils.progress import ChunkLogger, claim_record
    base = dict(run_id="r", system="P0", evidence_setting="S-oracle", table_condition="POT", prompt_id="p",
                request_hash="h", sample_name="t0", temperature=0.0, seed=0, n_images=1)
    ok = VerifierOutput(claim_id="validation-1", response="... Answer: yes", finish_reason="stop", pred_new=True,
                        prompt_tokens=900, output_tokens=300, **base)
    cut = VerifierOutput(claim_id="validation-2", response="long reasoning", finish_reason="length",
                         status="parse_error", prompt_tokens=900, output_tokens=1000, **base)
    err = VerifierOutput(claim_id="validation-3", response="", finish_reason="error", status="error",
                         error="CUDA error: out of memory", **base)
    assert claim_record(cut)["problems"] == ["no_verdict", "truncated"]
    assert claim_record(ok, max_tokens=360)["problems"] == ["near_max_tokens"]
    log = ChunkLogger("pot POT", 3, tmp_path / "POT" / "timing.jsonl", log_claims="problems", max_tokens=10240)
    log([ok, cut, err])
    out = capsys.readouterr().out
    assert "[pot POT] chunk 1" in out and "validation-2" in out and "TRUNCATED" in out and "validation-3" in out
    assert "validation-1 " not in out                                   # claim ổn: không in ở chế độ problems
    lines = [json.loads(x) for x in (tmp_path / "POT" / "claims_log.jsonl").read_text("utf-8").splitlines()]
    assert [r["claim_id"] for r in lines] == ["validation-1", "validation-2", "validation-3"]
    assert not any(k in json.dumps(lines) for k in ("label", "Entailed", "Refuted", "correct"))
    ChunkLogger("x", 1, None, log_claims="all")([ok])
    assert "validation-1" in capsys.readouterr().out
    with pytest.raises(ValueError):
        ChunkLogger("x", 1, None, log_claims="some")


def test_sandbox_log_line_shows_errors_and_loose_matches(capsys):
    from sciverx.pot.stage import log_sandbox
    traces = [{"claim_id": "validation-7", "code": "x", "exec_ok": False, "result": {}, "n_loose": 0,
               "error": "LookupError: row 'GPT-4' not found uniquely in T1", "lookups": []},
              {"claim_id": "validation-8", "code": "x", "exec_ok": True, "result": {"a": 1}, "n_loose": 1,
               "error": None, "lookups": [{"table": "T1", "row": "RoBERTa", "col": "F1", "asked_row": "BERT",
                                           "asked_col": "F1", "value": "91.0", "match": "loose"}]},
              {"claim_id": "validation-9", "code": "x", "exec_ok": True, "result": {"a": 1}, "n_loose": 0,
               "error": None, "lookups": []}]
    log_sandbox(traces, "problems")
    out = capsys.readouterr().out
    assert "validation-7" in out and "exec=FAIL LookupError" in out
    assert "1 loose: 'BERT'/'F1' -> 'RoBERTa'/'F1'" in out and "validation-9" not in out


def test_pod_dashboard_renders_progress_problems_and_status(tmp_path):
    import importlib.util
    from datetime import datetime
    spec = importlib.util.spec_from_file_location("dash", ROOT / "scripts" / "pod_dashboard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    root = tmp_path / "pod_logs" / "latest"
    run = root / "outputs" / "runs" / "20261219_pot_cloud_t0_validation_abcd1234"
    (run / "POT").mkdir(parents=True)
    (run / "IMG").mkdir()
    (root / "logs").mkdir(parents=True)
    t = lambda k, n, s, done, trunc=0, err=0: json.dumps({"time": f"2026-12-19T10:0{k}:00", "label": "pot POT", "chunk": k,  # noqa: E731
                                                          "n": n, "seconds": s, "req_per_s": round(n / s, 2), "prompt_tokens": 1,
                                                          "output_tokens": 1, "out_tok_per_s": 1, "max_output_tokens": 9000,
                                                          "truncated": trunc, "errors": err, "done": done, "total": 192,
                                                          "eta_s": 300, "gpu_mem_mb": 40000})
    (run / "POT" / "timing.jsonl").write_text("\n".join([t(1, 64, 40, 64), t(2, 64, 41, 128), t(3, 64, 200, 192, 1, 1)]),
                                              encoding="utf-8")
    (run / "POT" / "claims_log.jsonl").write_text(json.dumps(
        {"time": "2026-12-19T10:03:00", "step": "pot POT", "claim_id": "validation-181", "problems": ["truncated"],
         "output_tokens": 10240, "error": "", "response_tail": "so the value is"}) + "\n{broken", encoding="utf-8")
    (run / "POT" / "pot_trace.jsonl").write_text("\n".join(json.dumps(x) for x in [
        {"claim_id": "validation-7", "code": "x", "exec_ok": False, "result": {}, "n_loose": 0, "error": "LookupError: row"},
        {"claim_id": "validation-8", "code": "x", "exec_ok": True, "result": {"a": 1}, "n_loose": 1, "error": None}]),
        encoding="utf-8")
    (root / "pod_status.txt").write_text("gpu NVIDIA A40, 97 %, 47000 MiB, 46068 MiB\nram 48000 MB / 50000 MB\n"
                                         "disk 30G / 50G (60%)\nproc 1234 05:01 python -m sciverx pot --config x\n",
                                         encoding="utf-8")
    (root / ".last_pull").write_text(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    (root / "logs" / "x1_cloud_pot_1.log").write_text("line a\nline b\n", encoding="utf-8")
    frame = mod.render(root, "pot_cloud", 140, 10, 5)
    for want in ("pot POT", "192/192", "lô cuối chậm", "có câu bị cắt", "GPU gần đầy", "RAM gần đầy",
                 "validation-181", "truncated", "Sandbox PoT:", "chạy được 1", "khớp lỏng 1", "LookupError",
                 "python -m sciverx pot", "line b"):
        assert want in frame, want
    assert "Entailed" not in frame and "Refuted" not in frame
    assert mod.main([str(tmp_path / "pod_logs"), "--once"]) == 0


def test_bare_code_find_and_multipart_columns():
    assert extract_code("result = {}") == "result = {}"
    assert "cell('T1', 'Ours', 'F1')" in extract_code("Here:\nresult = {'a': cell('T1', 'Ours', 'F1')}")
    assert extract_code("no code at all") is None
    assert extract_code("```python result = {'x': 1} ```") == "result = {'x': 1}"
    f = table_frame(TWO_LEVEL, "T1")
    r = run_code("result = {'a': cell('T1', 'Ours', 'CIFAR', 'Acc'), 'hits': find('T1', 92.4), 'none': find('T1', 50)}", [f])
    assert r.ok and r.result["a"] == 92.4 and r.result["none"] == []
    assert r.result["hits"] == [{"row": "Ours", "col": "CIFAR / Acc", "value": 92.4}]
    assert {"asked_row": "find", "asked_col": "92.4", "match": "value", "row": "Ours", "col": "CIFAR / Acc",
            "table": "T1", "value": "92.4 [*]"} in r.lookups
    assert "first rows:" in describe(f) and "'BERT': 'CIFAR / Acc'='90.9 ± 0.2'" in describe(f)
    assert "find(table, value)" in pp.code_prompt("c", ["cap"], describe(f), False) and pp.CODE_PROMPT_ID == "pot_code_v4"


def test_code_pass_log_does_not_flag_missing_verdict():
    from sciverx.utils.progress import claim_record
    o = VerifierOutput(claim_id="validation-1", run_id="r", system="P0", evidence_setting="S-oracle", table_condition="IMG",
                       prompt_id="pot_code_v2", request_hash="h", sample_name="t0", temperature=0.0, seed=0,
                       response="```python\nresult = {}\n```", finish_reason="stop", n_images=1, status="parse_error")
    assert claim_record(o, expect_verdict=False)["problems"] == [] and claim_record(o)["problems"] == ["no_verdict"]


def test_composite_row_labels_when_leading_columns_are_text():
    f = table_frame(_rec([_c(0, 0, "Dataset", True), _c(0, 1, "Method", True), _c(0, 2, "Acc", True),
                          _c(1, 0, "Textures"), _c(1, 1, "Ours"), _c(1, 2, "71.2"),
                          _c(2, 0, ""), _c(2, 1, "CoOp"), _c(2, 2, "69.0"),
                          _c(3, 0, "Caltech101"), _c(3, 1, "Ours"), _c(3, 2, "95.1")]), "T1")
    assert f["label_columns"] == 2 and f["columns"] == ["Acc"]
    assert [r["label"] for r in f["rows"]] == ["Textures / Ours", "Textures / CoOp", "Caltech101 / Ours"]
    r = run_code("result = {'x': cell('T1', 'Caltech101 / Ours', 'Acc')}", [f])
    assert r.ok and r.result["x"] == 95.1
    r = run_code("result = {'x': cell('T1', 'Ours', 'Acc')}", [f])
    assert not r.ok and "Textures / Ours" in r.error                         # mơ hồ → lỗi kèm nhãn ứng viên
    assert table_frame(TWO_LEVEL, "T1")["label_columns"] == 1


def test_repair_pass_fixes_failed_code(mini_sciver, tmp_path):
    for pid in ("2409.00001v1", "2409.00002v2"):
        (mini_sciver / "images" / f"{pid}_figure_1.png").write_bytes(b"\x89PNG fake chart")
    cfg = _cfg(mini_sciver, tmp_path)
    for st in ("select", "sources", "gold", "normalize"):
        assert cli.resolve_stage(st)(cfg, argparse.Namespace()) == 0

    def responder(req):
        if "Your previous program" in req.prompt:
            assert "LookupError" in req.prompt and "candidates" in req.prompt
            return GOOD
        return _responder(req)
    llm = ScriptedLLM(responder=responder)
    assert cli.resolve_stage("verify")(cfg, argparse.Namespace(), llm=llm, count=wc, load_image=lambda p: b"") == 0
    assert cli.resolve_stage("pot")(cfg, argparse.Namespace(), llm=llm, load_image=lambda p: b"") == 0
    run_dir = next((tmp_path / "o").iterdir())
    trace = {t["claim_id"]: t for t in map(json.loads, (run_dir / "POT" / "pot_trace.jsonl").read_text("utf-8").splitlines())}
    t4 = trace["validation-4"]
    assert t4["repaired"] and t4["exec_ok"] and not t4["attempt1"]["exec_ok"] and t4["attempt2"]["exec_ok"]
    summary = json.loads((run_dir / "POT" / "pot_summary.json").read_text("utf-8"))
    assert summary["n_repair_tried"] == 1 and summary["n_repaired"] == 1 and summary["n_nonempty"] == 4
    n = len(llm.requests)
    assert cli.resolve_stage("pot")(cfg, argparse.Namespace(), llm=llm, load_image=lambda p: b"") == 0
    assert len(llm.requests) == n                                             # chạy lại: không gọi model nữa


def _pot_review_run(tmp_path, mini_sciver):
    import csv as _csv
    run = tmp_path / "run"
    for d in ("eval", "IMG", "POT"):
        (run / d).mkdir(parents=True)
    head = ["claim_id", "group", "claim_type", "label", "excluded", "outcome_vs_img", "img_pred", "pot_pred",
            "computed", "computed_correct", "model_followed_computed", "n_lookups", "n_loose"]
    rows = [
        ["validation-0", "table_only", "direct", "Entailed", "False", "broke", "yes", "no", "refute", "False", "True", "1", "1"],
        ["validation-2", "table_only", "parallel", "Refuted", "False", "fixed", "yes", "no", "refute", "True", "True", "2", "0"],
        ["validation-4", "table_only", "analytical", "Entailed", "True", "broke", "yes", "no", "", "", "", "0", "0"],
        ["validation-1", "chart_only", "direct", "Refuted", "False", "same_right", "no", "no", "", "", "", "0", "0"],
    ]
    with open(run / "eval" / "pot_claims.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = _csv.writer(f); w.writerow(head); w.writerows(rows)
    for cond, ans in (("IMG", "IMG says 92.4 so Answer: yes"), ("POT", "POT computed <b>90.9</b>. Answer: no")):
        with open(run / cond / "verifier_outputs.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"claim_id": r[0], "response": ans}) + "\n")
    with open(run / "POT" / "pot_trace.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"claim_id": "validation-0", "code": "result = {'a > b': cell('T1','Ours','F1') > 90}",
                            "result": {"a > b": False}, "repaired": True,
                            "lookups": [{"table": "T1", "row": "Ours (ours)", "col": "F1", "asked_row": "Ours",
                                         "asked_col": "F1", "value": "90.9", "match": "loose"}]}) + "\n")
    return run


def test_pot_review_selects_fixed_and_broke_in_review_order(tmp_path, mini_sciver):
    from sciverx.evaluation import pot_review as pr
    run = _pot_review_run(tmp_path, mini_sciver)
    items = pr.build_items(run, mini_sciver)
    # loại claim trong danh sách loại và claim không đổi; broke trên claim đúng đứng trước
    assert [it["claim_id"] for it in items] == ["validation-0", "validation-2"]
    first = items[0]
    assert first["claim"] and first["evidence"][0]["image_src"].startswith("data:image/png;base64,")
    assert first["lookups"][0]["match"] == "loose" and first["repaired"]
    assert items[1]["code"] == "" and items[1]["lookups"] == []
    assert [it["claim_id"] for it in pr.build_items(run, mini_sciver, include_excluded=True)] == \
        ["validation-0", "validation-4", "validation-2"]
    assert [it["claim_id"] for it in pr.build_items(run, mini_sciver, outcomes=("fixed",))] == ["validation-2"]


def test_pot_review_page_escapes_and_has_form(tmp_path, mini_sciver):
    from sciverx.evaluation import pot_review as pr
    run = _pot_review_run(tmp_path, mini_sciver)
    out = tmp_path / "page.html"
    assert pr.main(["--run", str(run), "--data-root", str(mini_sciver), "--out", str(out)]) == 0
    page = out.read_text(encoding="utf-8")
    assert page.count('<section class="card') == 2
    assert "<b>90.9</b>" not in page and "&lt;b&gt;" in page        # câu trả lời model được escape
    assert "class='loose'" in page and "Ours (ours)" in page
    for cause in pr.CAUSES:
        assert cause in page
    assert "pot_review_result.csv" in page and 'name="g1_ok"' in page


def test_pot_review_rejects_wrong_split(tmp_path, mini_sciver):
    from sciverx.evaluation import pot_review as pr
    run = _pot_review_run(tmp_path, mini_sciver)
    with pytest.raises(ValueError, match="split"):
        pr.build_items(run, mini_sciver, split="test")


# ------------------------------------------------------------------ sửa sau lượt A40: tra ô, code bị cắt

def test_cell_falls_back_to_swapped_labels_and_marks_them():
    f = table_frame(TWO_LEVEL, "T1")
    r = run_code("result = {'x': cell('T1', 'CIFAR / Acc', 'Ours')}", [f])
    assert r.ok and r.result == {"x": 92.4}
    lk = r.lookups[0]
    assert lk["match"] == "loose" and lk["swapped"] and lk["row"] == "Ours" and lk["col"] == "CIFAR / Acc"
    assert "row and column swapped" in cells_used(r.lookups)
    # không tìm được theo cả hai chiều → vẫn báo lỗi của lần tra gốc
    r = run_code("result = {'x': cell('T1', 'GPT', 'Acc')}", [f])
    assert not r.ok and "row 'GPT'" in r.error


def test_cell_finds_row_by_a_unique_text_cell():
    # cột đầu là số (ngân sách), tên phương pháp nằm ở cột "Method"
    f = table_frame(_rec([_c(0, 0, "Budget", True), _c(0, 1, "Method", True), _c(0, 2, "R1", True),
                          _c(1, 0, "1024"), _c(1, 1, "Raptor"), _c(1, 2, "0.338"),
                          _c(2, 0, "1024"), _c(2, 1, "CORAG"), _c(2, 2, "0.411"),
                          _c(3, 0, "2048"), _c(3, 1, "Raptor"), _c(3, 2, "0.350")]), "T1")
    r = run_code("result = {'x': cell('T1', 'CORAG', 'R1')}", [f])
    assert r.ok and r.result == {"x": 0.411} and r.lookups[0]["row_by_text"]
    assert "row found by a text cell" in cells_used(r.lookups)
    r = run_code("result = {'x': cell('T1', 'Raptor', 'R1')}", [f])     # hai hàng → không đoán
    assert not r.ok and r.error.startswith("LookupError")


def test_trim_unparsable_drops_cut_lines_only_when_result_survives():
    code = "result = {}\nresult['a'] = 1\nresult['b'] = cell('T1', 'Ours"
    assert trim_unparsable(code) == ("result = {}\nresult['a'] = 1", 1)
    assert trim_unparsable("result = {'a': 1}") == ("result = {'a': 1}", 0)
    assert trim_unparsable("x = 1\ny = (") == ("x = 1\ny = (", 0)          # phần còn lại không gán result


def test_truncated_code_is_trimmed_before_running():
    f = table_frame(TWO_LEVEL, "T1")
    code = "result = {}\nresult['acc'] = cell('T1', 'Ours', 'Acc')\nresult['x'] = cell('T1', 'Ou"
    a = _attempt(code, [f], 5, None, truncated=True)
    assert a["exec_ok"] and a["result"] == {"acc": 92.4} and a["n_cut_lines"] == 1
    a = _attempt(code, [f], 5, None)                                     # không bị cắt → không đụng tới
    assert not a["exec_ok"] and a["error"].startswith("SyntaxError") and "n_cut_lines" not in a


def test_functions_in_result_are_stable():
    f = table_frame(TWO_LEVEL, "T1")
    assert run_code("result = {'f': cell}", [f]).result == {"f": "<function>"}
