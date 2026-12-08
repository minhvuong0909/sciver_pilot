"""Bảng dạng chữ bị thiếu/lỗi: không làm dừng lượt chạy G1; claim bị loại khỏi phân tích chính
theo danh sách chốt trước (eval.exclude_claims_file), kết quả trên mọi claim vẫn báo kèm."""

import argparse
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from sciverx import cli
from sciverx.data.loader import load_paper
from sciverx.evaluation.gold_access import load_gold
from sciverx.evaluation.paired_sets import text_table_issues
from sciverx.evaluation.verdict_report import load_claim_list
from sciverx.llm import ScriptedLLM
from sciverx.m1_prepare import tables_path, work_dir
from sciverx.m1_prepare.units import whitespace_counter as wc
from sciverx.schemas import ClaimInput, TableRecord
from sciverx.utils.io import read_jsonl, write_jsonl
from sciverx.verifier.build_inputs import OracleEvidenceLocator, build_oracle
from test_verify_stage import _cfg, responder

ROOT = Path(__file__).resolve().parents[1]
MISSING = ("2409.00002v2", "2")       # bảng 2 của bài b: bằng chứng của claim validation-2 và validation-4


def _drop_table(cfg, key=MISSING):
    path = tables_path(cfg, "G1")
    write_jsonl(path, [r for r in read_jsonl(path, TableRecord) if (r.paper_id, r.table_id) != key])


def _claims(cfg):
    return read_jsonl(work_dir(cfg) / "claims_input.jsonl", ClaimInput)


def test_build_oracle_without_table_record_marks_claim(mini_sciver, tmp_path):
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["G1"])
    golds = load_gold(work_dir(cfg) / "gold.jsonl")
    c = next(c for c in _claims(cfg) if c.claim_id == "validation-4")
    b = build_oracle(c, OracleEvidenceLocator.from_gold(golds[c.claim_id]),
                     load_paper(mini_sciver, f"papers/{c.paper_id}.json"), "G1", {}, mini_sciver)
    assert "[EMPTY TABLE - extraction failed]" in b.request.text
    assert b.meta == [{"item": "2", "as": "text", "status": "gold_unavailable"}]


def test_verify_g1_continues_when_a_table_is_missing(mini_sciver, tmp_path):
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["G1"])
    _drop_table(cfg)
    assert cli.resolve_stage("verify")(cfg, argparse.Namespace(), llm=ScriptedLLM(responder=responder),
                                       count=wc, load_image=lambda p: b"") == 0
    run_dir = next((tmp_path / "o").iterdir())
    outs = [json.loads(x) for x in (run_dir / "G1" / "verifier_outputs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {o["claim_id"] for o in outs} == {c.claim_id for c in _claims(cfg)}


def test_text_table_issues_flags_missing_empty_and_headerless(mini_sciver, tmp_path):
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["G1"])
    golds = load_gold(work_dir(cfg) / "gold.jsonl")
    paper_of = {c.claim_id: c.paper_id for c in _claims(cfg)}
    recs = read_jsonl(tables_path(cfg, "G1"), TableRecord)
    assert text_table_issues(golds, paper_of, recs) == {}
    keep = []
    for r in recs:
        if (r.paper_id, r.table_id) == MISSING:
            continue
        if (r.paper_id, r.table_id) == ("2409.00001v1", "1"):
            r = r.model_copy(update={"n_header_rows": 0})
        if (r.paper_id, r.table_id) == ("2409.00002v2", "1"):
            r = r.model_copy(update={"cells": [], "status": "error"})
        keep.append(r)
    got = text_table_issues(golds, paper_of, keep)
    assert got["validation-0"] == ["table 1: no_header"]
    assert got["validation-2"] == ["table 1: status=error", "table 1: empty", "table 2: missing"]
    assert got["validation-4"] == ["table 2: missing"]


def test_load_claim_list_accepts_ids_indices_and_comments(tmp_path):
    p = tmp_path / "ex.txt"
    p.write_text("# header\nvalidation-156  # table_html empty\n187\n\n  42 # no header\n", encoding="utf-8")
    assert load_claim_list(p, "validation") == ["validation-156", "validation-187", "validation-42"]


def _report_cfg(mini_sciver, tmp_path, exclude_file):
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["G1"])
    cfg["verifier"]["sample_names"] = ["t0"]
    cfg["eval"] = {"reference": "B0", "bootstrap_n": 50, "exclude_claims_file": str(exclude_file)}
    rows = json.loads((mini_sciver / "valset.json").read_text(encoding="utf-8"))
    raw = tmp_path / "orig_t0.json"
    raw.write_text(json.dumps([dict(q, _idx=i, response="Answer: no") for i, q in enumerate(rows)]), encoding="utf-8")
    cfg["b0"] = {"raw_json": str(raw), "temperature": 0.0}
    return cfg


def test_report_uses_preregistered_exclusions_and_keeps_all_claims_row(mini_sciver, tmp_path):
    ex = tmp_path / "exclude.txt"
    ex.write_text("4  # table 2 missing\n", encoding="utf-8")
    cfg = _report_cfg(mini_sciver, tmp_path, ex)
    _drop_table(cfg)
    assert cli.resolve_stage("b0-import")(cfg, argparse.Namespace()) == 0
    assert cli.resolve_stage("verify")(cfg, argparse.Namespace(), llm=ScriptedLLM(responder=responder),
                                       count=wc, load_image=lambda p: b"") == 0
    assert cli.resolve_stage("report")(cfg, argparse.Namespace()) == 0
    run_dir = next((tmp_path / "o").iterdir())
    rep = json.loads((run_dir / "eval" / "verdict_report.json").read_text(encoding="utf-8"))
    assert rep["excluded_preregistered"] == ["validation-4"]
    assert len(rep["exclude_claims_file"]["sha256"]) == 64
    main = rep["compare"]["G1_vs_B0/pred_new"]["b0~t0"]
    full = rep["compare"]["G1_vs_B0/pred_new/all_claims"]["b0~t0"]
    assert full["n"] == main["n"] + 1 and main["n_excluded"] == 1 and full["n_excluded"] == 0
    assert main["n_excluded_prereg"] == 1 and main["n_excluded_error"] == 0
    # "Δ giữ lỗi" của dòng chính chỉ giữ lại claim lỗi chạy, KHÔNG gộp lại claim chốt loại
    assert main["acc_b_keep"] == pytest.approx(main["acc_b"]) and main["diff_keep"] == pytest.approx(main["diff"])
    outs = [json.loads(x) for x in (run_dir / "G1" / "verifier_outputs.jsonl").read_text(encoding="utf-8").splitlines()]
    status = {o["claim_id"]: o["table_status"] for o in outs}
    assert status["validation-4"] == {"2": "gold_unavailable"} and status["validation-0"] == {"1": "ok"}
    man = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert man["exclude_claims_file"]["sha256"] == rep["exclude_claims_file"]["sha256"]
    assert man["exclude_claims_file"]["n_claims"] == 1
    md = (run_dir / "eval" / "verdict_report.md").read_text(encoding="utf-8")
    assert "Phân tích chính loại thêm 1 claim" in md and "G1_vs_B0/pred_new/all_claims" in md


def test_report_rejects_unknown_or_missing_exclude_file(mini_sciver, tmp_path):
    ex = tmp_path / "exclude.txt"
    ex.write_text("999\n", encoding="utf-8")
    cfg = _report_cfg(mini_sciver, tmp_path, ex)
    assert cli.resolve_stage("b0-import")(cfg, argparse.Namespace()) == 0
    assert cli.resolve_stage("report")(cfg, argparse.Namespace()) == 2
    cfg["eval"]["exclude_claims_file"] = str(tmp_path / "khong_co.txt")
    assert cli.resolve_stage("report")(cfg, argparse.Namespace()) == 2


def test_report_without_exclude_file_is_unchanged(mini_sciver, tmp_path):
    cfg = _report_cfg(mini_sciver, tmp_path, "x")
    del cfg["eval"]["exclude_claims_file"]
    assert cli.resolve_stage("b0-import")(cfg, argparse.Namespace()) == 0
    assert cli.resolve_stage("verify")(cfg, argparse.Namespace(), llm=ScriptedLLM(responder=responder),
                                       count=wc, load_image=lambda p: b"") == 0
    assert cli.resolve_stage("report")(cfg, argparse.Namespace()) == 0
    rep = json.loads((next((tmp_path / "o").iterdir()) / "eval" / "verdict_report.json").read_text(encoding="utf-8"))
    assert rep["excluded_preregistered"] == [] and not any(k.endswith("/all_claims") for k in rep["compare"])


def test_exclude_candidates_script_writes_list_report_can_read(mini_sciver, tmp_path):
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["G1"])
    _drop_table(cfg)
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("g1_exclude", ROOT / "scripts" / "g1_exclude_candidates.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "ex.txt"
    assert mod.main(["--config", str(cfg_file), "--out", str(out)]) == 0
    assert load_claim_list(out, "validation") == ["validation-2", "validation-4"]
    assert "auto: table 2: missing" in out.read_text(encoding="utf-8")


def _run_verify(cfg):
    return cli.resolve_stage("verify")(cfg, argparse.Namespace(), llm=ScriptedLLM(responder=responder),
                                       count=wc, load_image=lambda p: b"")


def test_verify_stops_before_model_when_exclude_file_missing(mini_sciver, tmp_path):
    cfg = _report_cfg(mini_sciver, tmp_path, tmp_path / "chua_lap.txt")
    assert _run_verify(cfg) == 2
    assert not (tmp_path / "o").exists() or not any((tmp_path / "o").iterdir())


def test_exclude_list_changed_after_run_is_rejected(mini_sciver, tmp_path):
    ex = tmp_path / "exclude.txt"
    ex.write_text("4\n", encoding="utf-8")
    cfg = _report_cfg(mini_sciver, tmp_path, ex)
    assert _run_verify(cfg) == 0
    assert cli.resolve_stage("b0-import")(cfg, argparse.Namespace()) == 0
    ex.write_text("4\n0  # thêm sau khi đã thấy kết quả\n", encoding="utf-8")
    assert cli.resolve_stage("report")(cfg, argparse.Namespace()) == 2      # report từ chối
    assert _run_verify(cfg) == 2                                            # chạy tiếp cũng từ chối
    ex.write_text("4\n", encoding="utf-8")                                  # trả lại đúng nội dung đã khóa
    assert cli.resolve_stage("report")(cfg, argparse.Namespace()) == 0


def test_empty_exclude_list_is_still_locked_and_reported(mini_sciver, tmp_path):
    ex = tmp_path / "exclude.txt"
    ex.write_text("# đã kiểm H2, không loại claim nào\n", encoding="utf-8")
    cfg = _report_cfg(mini_sciver, tmp_path, ex)
    assert _run_verify(cfg) == 0
    assert cli.resolve_stage("b0-import")(cfg, argparse.Namespace()) == 0
    assert cli.resolve_stage("report")(cfg, argparse.Namespace()) == 0
    run_dir = next((tmp_path / "o").iterdir())
    rep = json.loads((run_dir / "eval" / "verdict_report.json").read_text(encoding="utf-8"))
    assert rep["exclude_list_declared"] is True and rep["excluded_preregistered"] == []
    assert rep["exclude_claims_file"]["n_claims"] == 0 and len(rep["exclude_claims_file"]["sha256"]) == 64
    assert "G1_vs_B0/pred_new/all_claims" in rep["compare"]
    md = (run_dir / "eval" / "verdict_report.md").read_text(encoding="utf-8")
    assert "Phân tích chính loại thêm 0 claim" in md


def test_check_locked_messages():
    from sciverx.utils.claim_list import check_locked
    info = {"sha256": "a" * 64}
    assert check_locked({}, None) is None
    assert check_locked({"exclude_claims_file": info}, info) is None
    assert "đã đổi" in check_locked({"exclude_claims_file": info}, {"sha256": "b" * 64})
    assert "không khai báo" in check_locked({"exclude_claims_file": info}, None)
    assert "không chứng minh" in check_locked({}, info)
