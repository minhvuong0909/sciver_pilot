"""C1 (ảnh + số liệu đọc từ biểu đồ), lọc claim theo nhóm bằng chứng, và ghi chú X5 bản 2 (bỏ dòng rỗng).
Kiểm:
- đọc bảng Markdown model trả về: chuẩn hóa, đệm/cắt cột, từ chối khi không có bảng hay không có số;
- C1 = request IMG với khối số liệu biểu đồ đặt trước; prompt đọc biểu đồ không chứa claim;
- stage: mỗi ảnh biểu đồ đọc một lần (cache), claim đọc hỏng chép câu trả lời IMG, evidence_kinds lọc claim;
- X5 bản 2: bỏ ô rỗng, ô không tiêu đề, phép tính trên một ô."""

import argparse
from decimal import Decimal

from sciverx import cli
from sciverx.chart_assist import NOTES_LABEL, chart_prompt, parse_markdown_table, render_chart_notes
from sciverx.data.loader import load_paper
from sciverx.llm import ScriptedLLM
from sciverx.m1_prepare.units import whitespace_counter as wc
from sciverx.oracle_assist import _calc_line, _cell_lines
from sciverx.schemas import (AlignedEvidence, CellRef, NumericCheck, Operand, OracleEvidenceLocator,
                             VerifierRequest)
from sciverx.utils.io import read_jsonl
from sciverx.verifier.build_inputs import build_oracle

from sciverx.data.loader import load_split
from sciverx.data.select import select_claims
from test_verify_stage import _cfg as _base_cfg


def _chart_images(root):
    """Bộ dữ liệu mẫu chỉ có ảnh bảng; thêm ảnh biểu đồ giả để dựng request C1/IMG."""
    for name in ("2409.00001v1_figure_1.png", "2409.00002v2_figure_1.png"):
        (root / "images" / name).write_bytes(b"\x89PNG fake chart")


def _cfg(mini_sciver, tmp_path, setting, conds):
    """Như test_verify_stage._cfg nhưng chọn đủ claim (cả claim chỉ có biểu đồ) trước khi prep."""
    _chart_images(mini_sciver)
    import test_verify_stage as tvs
    orig = tvs.cli.resolve_stage

    def resolve(name):
        fn = orig(name)
        if name != "select":
            return fn
        return lambda cfg, args, **kw: fn({**cfg, "selection": {"allow_mixed": True, "include_no_table": True}},
                                          args, **kw)
    tvs.cli.resolve_stage = resolve
    try:
        cfg = _base_cfg(mini_sciver, tmp_path, setting, conds)
    finally:
        tvs.cli.resolve_stage = orig
    cfg["selection"] = {"allow_mixed": True, "include_no_table": True}
    return cfg

CHART_ANSWER = "Here is the table:\n| Epoch | Acc |\n|---|---|\n| 1 | 70.5 |\n| 2 | 81.0 |\nDone."


def test_parse_markdown_table_normalizes_and_pads():
    t, n, err = parse_markdown_table("| Model | A | B |\n| --- | :-: | --- |\n| x | 1.5 |\n| y | 2 | 3 | 9 |")
    assert err == "" and n == 2
    assert t.splitlines() == ["| Model | A | B |", "|---|---|---|", "| x | 1.5 |  |", "| y | 2 | 3 |"]


def test_parse_markdown_table_rejects_bad_answers():
    assert parse_markdown_table("The chart shows growth.")[2] == "không có bảng Markdown"
    assert parse_markdown_table("| a | b |\n|---|---|")[2] == "bảng thiếu dòng số liệu"
    assert parse_markdown_table("| a | b |\n|---|---|\n| x | y |")[2] == "không có ô nào là số"


def test_parse_markdown_table_cuts_long_tables():
    rows = "\n".join(f"| {i} | {i * 2} |" for i in range(50))
    t, n, err = parse_markdown_table("| x | y |\n|---|---|\n" + rows, max_rows=40)
    assert err == "" and n == 40 and t.endswith("(table cut to the first 40 rows)")


def test_chart_prompt_has_no_claim_and_notes_render():
    p = chart_prompt("Figure 1: accuracy  over\nepochs.")
    assert "Figure caption: Figure 1: accuracy over epochs." in p and "claim" not in p.lower()
    assert render_chart_notes([(1, ""), (2, "")]) == ""
    notes = render_chart_notes([(2, "| a | b |\n|---|---|\n| 1 | 2 |")])
    assert notes.startswith(NOTES_LABEL) and "Chart (item 2):" in notes


def test_c1_is_img_request_with_chart_notes_in_front(mini_sciver):
    _chart_images(mini_sciver)
    claims, golds = select_claims(load_split(mini_sciver, "validation"), "validation", True, True)
    c, g = claims[1], golds[1]                       # claim chỉ có biểu đồ
    assert {v["item_type"] for v in g.visual_items} == {"chart"}
    paper = load_paper(mini_sciver, f"papers/{c.paper_id}.json")
    loc = OracleEvidenceLocator.from_gold(g)
    notes = render_chart_notes([(1, parse_markdown_table(CHART_ANSWER)[0])])
    img = build_oracle(c, loc, paper, "IMG", {}, mini_sciver)
    c1 = build_oracle(c, loc, paper, "IMG", {}, mini_sciver, notes=notes)
    assert c1.request.prompt_id == img.request.prompt_id and c1.images == img.images
    assert c1.request.text == notes + "\n" + img.request.text


def _responder(req):
    if req.prompt.startswith("Read the chart in the image"):
        return CHART_ANSWER
    return "Therefore, the final answer is: Answer: yes"


def test_stage_c1_reads_each_chart_once_and_filters_evidence_kinds(mini_sciver, tmp_path):
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["IMG", "C1"])
    cfg["selection"]["evidence_kinds"] = ["chart_only"]
    cfg["verifier"]["reuse_identical"] = {"C1": "IMG"}
    cfg["c1"] = {"max_chart_tokens": 256}
    llm = ScriptedLLM(responder=_responder)
    fn = cli.resolve_stage("verify")
    assert fn(cfg, argparse.Namespace(), llm=llm, count=wc, load_image=lambda p: b"") == 0
    run_dir = next((tmp_path / "o").iterdir())
    img = read_jsonl(run_dir / "IMG" / "verifier_requests.jsonl", VerifierRequest)
    c1 = read_jsonl(run_dir / "C1" / "verifier_requests.jsonl", VerifierRequest)
    cache = read_jsonl(run_dir / "C1" / "chart_assist.jsonl")
    assert len(img) == len(c1) == 1                          # chỉ claim chỉ có biểu đồ
    assert NOTES_LABEL not in img[0].text and c1[0].text.startswith(NOTES_LABEL)
    assert "| 2 | 81.0 |" in c1[0].text
    assert [r["status"] for r in cache] == ["ok"]
    n_read = sum(q.prompt.startswith("Read the chart") for q in llm.requests)
    assert n_read == 1
    assert all("Read the chart" not in r.text for r in c1)   # prompt đọc biểu đồ không lọt vào verifier
    # chạy lại: không đọc biểu đồ lại, không sinh lại câu trả lời
    llm2 = ScriptedLLM(responder=_responder)
    assert fn(cfg, argparse.Namespace(), llm=llm2, count=wc, load_image=lambda p: b"") == 0
    assert llm2.requests == []


def test_stage_c1_failed_read_copies_img_answer(mini_sciver, tmp_path):
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["IMG", "C1"])
    cfg["selection"]["evidence_kinds"] = ["chart_only"]
    cfg["verifier"]["reuse_identical"] = {"C1": "IMG"}
    llm = ScriptedLLM(responder=lambda r: "No table here." if r.prompt.startswith("Read the chart")
                      else "Therefore, the final answer is: Answer: no")
    fn = cli.resolve_stage("verify")
    assert fn(cfg, argparse.Namespace(), llm=llm, count=wc, load_image=lambda p: b"") == 0
    run_dir = next((tmp_path / "o").iterdir())
    cache = read_jsonl(run_dir / "C1" / "chart_assist.jsonl")
    outs = read_jsonl(run_dir / "C1" / "verifier_outputs.jsonl")
    assert cache[0]["status"] == "parse_error"
    assert outs and all(o["reused_from"] == "IMG" for o in outs)


def _cell(row, col, text):
    return CellRef(table_record_id="p::1::G1", condition="G1", cell_id=f"{row}{col}{text}", row_header=row,
                   col_header=col, text_raw=text, text_norm=text)


def test_x5_notes_v2_drop_empty_and_headerless_cells():
    ev = [AlignedEvidence(evidence_id="table:1", type="table", from_candidate_rank=1,
                          cells=[_cell("Ours", "F1", "92.4"), _cell("", "", "3"), _cell("C", "", "2.03"),
                                 _cell("Hatespeech", "Memory", "")])]
    assert _cell_lines(ev) == ["- Table 1: Ours / F1 = 92.4", "- Table 1: C = 2.03"]


def test_x5_notes_v2_drop_single_value_mean():
    op = Operand(source="evidence_cell", ref=_cell("Ours", "F1", "92.4"), value_text="92.4", value="92.4")
    one = NumericCheck(check_id="c", relation="average", claim_operands=[], evidence_operands=[op],
                       comparison_set_status="not_applicable", qualifier="none", decided_by="rule",
                       computed={"formula": "mean of 1 values", "value": str(Decimal("92.4"))})
    assert _calc_line(one) is None
    two = one.model_copy(update={"evidence_operands": [op, op],
                                 "computed": {"formula": "mean of 2 values", "value": "92.4"}})
    assert _calc_line(two) == "- mean of 2 values = 92.4"


def test_stage_x5ic_combines_table_and_chart_notes(mini_sciver, tmp_path):
    from sciverx.oracle_assist import CELLS_LABEL
    from test_x5_oracle_assist import _responder as x5_responder
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["IMG", "X5IC"])
    cfg["verifier"]["reuse_identical"] = {"X5IC": "IMG"}
    cfg["x5"] = {"calculator": True, "max_retries": 1}
    llm = ScriptedLLM(responder=lambda r: CHART_ANSWER if r.prompt.startswith("Read the chart") else x5_responder(r))
    fn = cli.resolve_stage("verify")
    assert fn(cfg, argparse.Namespace(), llm=llm, count=wc, load_image=lambda p: b"") == 0
    run_dir = next((tmp_path / "o").iterdir())
    img = {r.claim_id: r for r in read_jsonl(run_dir / "IMG" / "verifier_requests.jsonl", VerifierRequest)}
    reqs = read_jsonl(run_dir / "X5IC" / "verifier_requests.jsonl", VerifierRequest)
    assert (run_dir / "X5IC" / "x5_assist.jsonl").exists() and (run_dir / "X5IC" / "chart_assist.jsonl").exists()
    claims, golds = select_claims(load_split(mini_sciver, "validation"), "validation", True, True)
    kinds = {g.claim_id: {v["item_type"] for v in g.visual_items} for g in golds}
    for r in reqs:
        has_t, has_c = CELLS_LABEL in r.text, NOTES_LABEL in r.text
        assert r.text.endswith(img[r.claim_id].text) and r.prompt_id == img[r.claim_id].prompt_id
        assert has_c == ("chart" in kinds[r.claim_id])            # mọi biểu đồ đọc được (bảng mẫu luôn hợp lệ)
        if has_t and has_c:
            assert r.text.index(CELLS_LABEL) < r.text.index(NOTES_LABEL)
    assert any(CELLS_LABEL in r.text for r in reqs) and any(NOTES_LABEL in r.text for r in reqs)


def test_chart_notes_v2_mark_values_as_approximate():
    from sciverx.chart_assist import mark_approx
    t = "| Cat | Real | MD |\n|---|---|---|\n| Kidney | 75 | 65% |\n| Mean | n/a | ~55 |\n(table cut to the first 40 rows)"
    assert mark_approx(t).splitlines() == ["| Cat | Real | MD |", "|---|---|---|", "| Kidney | ~75 | ~65% |",
                                           "| Mean | n/a | ~55 |", "(table cut to the first 40 rows)"]
    assert "~75" in render_chart_notes([(1, t)], 2) and "~75" not in render_chart_notes([(1, t)])


def test_stage_c1_reuse_cache_rereads_only_truncated(mini_sciver, tmp_path):
    import json
    old = tmp_path / "old_chart_assist.jsonl"
    old.write_text(json.dumps({"image_path": "images/2409.00001v1_figure_1.png", "status": "truncated", "table": "",
                               "chart_prompt": 1}) + "\n" + json.dumps(
        {"image_path": "images/2409.00002v2_figure_1.png", "status": "ok", "chart_prompt": 1,
         "table": "| a | b |\n|---|---|\n| 1 | 2 |"}) + "\n", encoding="utf-8")
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["IMG", "C1"])
    cfg["verifier"]["reuse_identical"] = {"C1": "IMG"}
    cfg["c1"] = {"reuse_cache": str(old), "notes_version": 2}
    llm = ScriptedLLM(responder=_responder)
    assert cli.resolve_stage("verify")(cfg, argparse.Namespace(), llm=llm, count=wc, load_image=lambda p: b"") == 0
    reads = [q for q in llm.requests if q.prompt.startswith("Read the chart")]
    assert len(reads) == 1                                   # chỉ ảnh bị cắt được đọc lại
    run_dir = next((tmp_path / "o").iterdir())
    reqs = read_jsonl(run_dir / "C1" / "verifier_requests.jsonl", VerifierRequest)
    assert any("| ~70.5 |" in r.text for r in reqs) and any("| ~2 |" in r.text for r in reqs)
