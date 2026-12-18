"""X5: M4 + M5 (+ máy tính) trên nền S-oracle, là điều kiện riêng cạnh G1. Kiểm:
- khối ghi chú chỉ có giá trị lấy từ bảng và phép tính, không có số hay câu của claim;
- câu lệnh prompt SciVer không đổi một chữ (chỉ phần bằng chứng khác G1);
- chạy stage verify end-to-end với model giả; chạy lại dùng lại kết quả M4/M5 đã lưu."""

import argparse
import json

import pytest

from sciverx import cli
from sciverx.data.loader import load_paper, load_split
from sciverx.data.select import select_claims
from sciverx.llm import ScriptedLLM
from sciverx.m1_prepare.units import whitespace_counter as wc
from sciverx.oracle_assist import CELLS_LABEL, COMPUTED_LABEL, oracle_assist, oracle_assist_many
from sciverx.schemas import ClaimInput, OracleEvidenceLocator, TableRecord, VerifierRequest
from sciverx.tables.html_cells import parse_html_table
from sciverx.utils.io import read_jsonl
from sciverx.verifier.build_inputs import build_oracle
from sciverx.verifier.prompts import render

from test_verify_stage import _cfg


def _table():
    cells, nh = parse_html_table("<table><thead><tr><th>Model</th><th>SQuAD F1</th></tr></thead>"
                                 "<tr><td>BERT</td><td>90.9</td></tr><tr><td>Ours</td><td>92.4</td></tr>"
                                 "<tr><td>XLNet</td><td>91.8</td></tr></table>")
    return TableRecord(table_record_id="p::1::G1", paper_id="p", table_id="1", condition="G1",
                       extractor="x", caption="Table 1: QA.", cells=cells, n_header_rows=nh, status="ok")


LOC = OracleEvidenceLocator(claim_id="validation-1", claim_type="direct", section_ids=[],
                            visual_items=[{"item_type": "table", "item_id": "1", "image_path": "x.png"}])


def _claim(text):
    return ClaimInput(claim_id="validation-1", split="validation", paper_id="p", text=text)


def _llm(cell_ids, status="matched"):
    return ScriptedLLM(script=[json.dumps({"status": status, "evidence": [
        {"evidence_id": "table:1", "cell_ids": cell_ids}] if cell_ids else [], "alternatives": [], "missing": []})])


def _assist(text, cell_ids, **cfg):
    return oracle_assist(_claim(text), LOC, {"1": _table()}, _llm(cell_ids), cfg)


def test_comparison_gets_cells_and_difference():
    r = _assist("Ours outperforms BERT by 1.7 F1 points on SQuAD.", ["r1c1", "r2c1"])
    assert r.align_status == "matched" and r.n_cells == 2
    assert r.notes.splitlines() == [
        CELLS_LABEL,
        "- Table 1: BERT / SQuAD F1 = 90.9",
        "- Table 1: Ours / SQuAD F1 = 92.4",
        COMPUTED_LABEL,
        "- Ours / SQuAD F1 (92.4) - BERT / SQuAD F1 (90.9) = 1.5"]
    assert "1.7" not in r.notes and "outperforms" not in r.notes     # không chép claim


def test_relative_change_is_rounded():
    r = _assist("Ours improves F1 over BERT by 2% relatively.", ["r1c1", "r2c1"])
    assert "- (92.4 - 90.9) / 90.9 * 100 = 1.65" in r.notes          # mốc là ô nhỏ
    assert "- (92.4 - 90.9) / 92.4 * 100 = 1.62" in r.notes          # mốc là ô lớn: model tự chọn


def test_pair_lines_do_not_depend_on_cell_order():
    a = _assist("Ours improves F1 over BERT by 2% relatively.", ["r1c1", "r2c1"]).notes
    b = _assist("Ours improves F1 over BERT by 2% relatively.", ["r2c1", "r1c1"]).notes
    computed = lambda n: n.split(COMPUTED_LABEL, 1)[1]  # noqa: E731
    assert computed(a) == computed(b)
    assert "-1.5" not in a and "-1.5" not in b                         # luôn lớn trừ nhỏ


def test_more_than_two_cells_give_no_pair_arithmetic():
    r = _assist("Ours improves F1 over BERT and XLNet by 2% relatively.", ["r1c1", "r2c1", "r3c1"])
    assert r.n_cells == 3 and "* 100" not in r.notes and " - " not in r.notes.split(CELLS_LABEL, 1)[1]


def test_many_claims_go_to_m4_in_one_call():
    llm = _llm(["r1c1", "r2c1"])
    items = [(_claim("Ours outperforms BERT by 1.5 F1 points."), LOC, {"1": _table()}),
             (_claim("Ours beats BERT on SQuAD."), LOC, {"1": _table()}),
             (_claim("x"), LOC, {})]
    res = oracle_assist_many(items, llm, {})
    assert [r.align_status for r in res] == ["matched", "matched", "no_text_table"]
    assert len(llm.requests) == 2 and all(r.notes for r in res[:2])


def test_extremum_reports_column_max_min_only_when_set_complete():
    r = _assist("Ours achieves the highest F1 on SQuAD.", ["r2c1"])
    assert '- Column "SQuAD F1" (3 rows): highest = Ours (92.4); lowest = BERT (90.9)' in r.notes
    assert "best" not in r.notes.lower()


def test_calculator_off_gives_cells_only():
    r = _assist("Ours outperforms BERT by 1.5 F1 points on SQuAD.", ["r1c1", "r2c1"], calculator=False)
    assert CELLS_LABEL in r.notes and COMPUTED_LABEL not in r.notes and r.n_computed == 0


def test_not_found_or_no_text_table_gives_no_notes():
    assert _assist("Ours is great.", [], ).notes == ""
    r = oracle_assist(_claim("x"), LOC, {}, _llm(["r1c1"]), {})
    assert r.align_status == "no_text_table" and r.notes == ""


def _mini(mini_sciver):
    rows = load_split(mini_sciver, "validation")
    claims, golds = select_claims(rows, "validation")
    rec = _table()
    tables = {tid: rec.model_copy(update={"table_id": tid, "paper_id": claims[0].paper_id}) for tid in ("1", "2")}
    return claims, golds, tables


def test_prompt_instruction_unchanged_only_evidence_differs(mini_sciver):
    claims, golds, tables = _mini(mini_sciver)
    c, g = claims[0], golds[0]                       # direct, 1 bảng
    paper = load_paper(mini_sciver, f"papers/{c.paper_id}.json")
    loc = OracleEvidenceLocator.from_gold(g)
    notes = CELLS_LABEL + "\n- Table 1: Ours / SQuAD F1 = 92.4"
    g1 = build_oracle(c, loc, paper, "G1", tables, mini_sciver)
    x5 = build_oracle(c, loc, paper, "G1", tables, mini_sciver, notes=notes)
    assert x5.request.prompt_id == g1.request.prompt_id == "sciver_p1_text"
    # Bỏ đúng khối ghi chú thì ra y hệt G1
    assert x5.request.text.replace("\n" + notes + "\n", "", 1) == g1.request.text
    # Phần câu lệnh (từ "Claim:" trở đi) là prompt SciVer gốc dựng bằng render(), không đổi một chữ
    tail = x5.request.text[x5.request.text.index("\nClaim:"):]
    assert tail == render("sciver_p1_text", claim=c.text, context=tail.split("Context: ", 1)[1].split(
        "\nCaption: ", 1)[0], caption="Table 1: Results.")
    assert x5.request.request_hash != g1.request.request_hash


def test_notes_refused_with_images_or_unified(mini_sciver):
    claims, golds, tables = _mini(mini_sciver)
    paper = load_paper(mini_sciver, f"papers/{claims[0].paper_id}.json")
    loc = OracleEvidenceLocator.from_gold(golds[0])
    with pytest.raises(ValueError):
        build_oracle(claims[0], loc, paper, "IMG", tables, mini_sciver, notes="x")
    with pytest.raises(ValueError):
        build_oracle(claims[0], loc, paper, "G1", tables, mini_sciver, unified=True, notes="x")


ALIGN = json.dumps({"status": "matched", "evidence": [{"evidence_id": "table:1", "cell_ids": ["r1c1", "r2c1"]}]})


def _responder(req):
    return ALIGN if "Reply with JSON only" in req.prompt else "Therefore, the final answer is: Answer: yes"


def test_stage_x5_end_to_end_and_reuses_assist_cache(mini_sciver, tmp_path):
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["G1", "X5"])
    cfg["x5"] = {"calculator": True, "max_retries": 1}
    llm = ScriptedLLM(responder=_responder)
    fn = cli.resolve_stage("verify")
    assert fn(cfg, argparse.Namespace(), llm=llm, count=wc, load_image=lambda p: b"") == 0
    run_dir = next((tmp_path / "o").iterdir())
    g1 = read_jsonl(run_dir / "G1" / "verifier_requests.jsonl", VerifierRequest)
    reqs = read_jsonl(run_dir / "X5" / "verifier_requests.jsonl", VerifierRequest)
    assist = read_jsonl(run_dir / "X5" / "x5_assist.jsonl")
    assert not (run_dir / "G1" / "x5_assist.jsonl").exists() and all(CELLS_LABEL not in r.text for r in g1)
    assert {r.prompt_id for r in reqs} <= {"sciver_p1_text", "sciver_p2_text", "sciver_p3_text", "sciver_p4_text"}
    assert len(assist) == len(reqs) and all(a["assist"] == "x5" for a in assist)
    with_notes = [r for r in reqs if CELLS_LABEL in r.text]
    assert with_notes, "phải có ít nhất một request mang khối ghi chú"
    assert all("Reply with JSON only" not in r.text for r in reqs)        # prompt M4 không lọt vào verifier
    n_align = sum("Reply with JSON only" in q.prompt for q in llm.requests)
    assert n_align >= len(reqs)                                         # có thể có lượt thử lại của M4

    # Chạy lại cùng run_id: M4 không gọi lại, request_hash giữ nguyên nên không sinh lại
    llm2 = ScriptedLLM(responder=_responder)
    assert fn(cfg, argparse.Namespace(), llm=llm2, count=wc, load_image=lambda p: b"") == 0
    assert llm2.requests == []
    reqs2 = read_jsonl(run_dir / "X5" / "verifier_requests.jsonl", VerifierRequest)
    assert [r.request_hash for r in reqs2] == [r.request_hash for r in reqs]


def test_x5_requires_text_tables_not_unified(mini_sciver, tmp_path):
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["X5"], unified=True)
    cfg["x5"] = {}
    with pytest.raises(ValueError):
        cli.resolve_stage("verify")(cfg, argparse.Namespace(), llm=ScriptedLLM(responder=_responder), count=wc,
                                    load_image=lambda p: b"")


def test_count_tokens_without_model_skips_m4(mini_sciver, tmp_path):
    from sciverx.verifier.stage import build_all_inputs
    from sciverx.utils.io import read_jsonl as rj
    from sciverx.schemas import ClaimInput as CI
    from sciverx.m1_prepare import work_dir
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["G1", "X5"])
    cfg["x5"] = {}
    cli.resolve_stage("verify")(cfg, argparse.Namespace(), llm=ScriptedLLM(responder=_responder), count=wc,
                                load_image=lambda p: b"")
    claims = rj(work_dir(cfg) / "claims_input.jsonl", CI)
    g1, _ = build_all_inputs(cfg, claims, "G1", None, wc)
    x5, _ = build_all_inputs(cfg, claims, "X5", None, wc)
    assert [b.request.text for b in g1] == [b.request.text for b in x5]
