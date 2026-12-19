"""X5I (ảnh bảng + khối ghi chú M4/M5), chỉ ghi chú khi M4 "matched", chép câu trả lời của điều kiện nền
khi request giống hệt, và bảng chữ có dấu in đậm (verifier.text_bold). Kiểm:
- X5I = request IMG với khối ghi chú đặt trước; bỏ khối đó thì ra y hệt IMG; prompt ảnh không đổi;
- text_bold chỉ thêm ** quanh ô đậm, mặc định tắt (G1 cũ không đổi);
- only_matched: trạng thái khác "matched" thì không chèn gì;
- stage: M4 chạy một lần cho X5 và X5I; X5I không có ghi chú chép câu trả lời IMG, không sinh lại."""

import argparse

from sciverx import cli
from sciverx.data.loader import load_paper
from sciverx.llm import ScriptedLLM
from sciverx.m1_prepare.units import whitespace_counter as wc
from sciverx.oracle_assist import CELLS_LABEL
from sciverx.schemas import OracleEvidenceLocator, TableRecord, VerifierOutput, VerifierRequest
from sciverx.tables.html_cells import parse_html_table
from sciverx.tables.linearize import linearize_table
from sciverx.utils.io import read_jsonl
from sciverx.verifier.build_inputs import build_oracle
from sciverx.verifier.stage import note_for, reuse_identical_outputs

from test_verify_stage import _cfg
from test_x5_oracle_assist import _mini, _responder

NOTES = CELLS_LABEL + "\n- Table 1: Ours / SQuAD F1 = 92.4"


def _bold_table():
    cells, nh = parse_html_table("<table><thead><tr><th>Model</th><th>F1</th></tr></thead>"
                                 "<tr><td>BERT</td><td>90.9</td></tr><tr><td>Ours</td><td><b>92.4</b></td></tr></table>")
    return TableRecord(table_record_id="p::1::G1", paper_id="p", table_id="1", condition="G1",
                       extractor="x", caption="Table 1: QA.", cells=cells, n_header_rows=nh, status="ok")


def test_text_bold_marks_only_bold_cells_and_is_off_by_default():
    t = _bold_table()
    assert "**" not in linearize_table(t)
    on = linearize_table(t, include_bold=True)
    assert "**92.4**" in on and "**90.9**" not in on
    assert on.replace("**", "") == linearize_table(t)


def test_x5i_is_img_request_with_notes_in_front(mini_sciver):
    claims, golds, tables = _mini(mini_sciver)
    c, g = claims[0], golds[0]
    paper = load_paper(mini_sciver, f"papers/{c.paper_id}.json")
    loc = OracleEvidenceLocator.from_gold(g)
    img = build_oracle(c, loc, paper, "IMG", {}, mini_sciver)
    x5i = build_oracle(c, loc, paper, "IMG", {}, mini_sciver, notes=NOTES)
    assert x5i.request.prompt_id == img.request.prompt_id == "sciver_p1"          # prompt ảnh, không phải _text
    assert x5i.images == img.images and x5i.request.image_sha256 == img.request.image_sha256
    assert x5i.request.text == NOTES + "\n" + img.request.text                   # chỉ thêm khối ghi chú
    assert x5i.request.request_hash != img.request.request_hash
    assert build_oracle(c, loc, paper, "IMG", {}, mini_sciver, notes="").request == img.request


def test_text_bold_reaches_g1_request(mini_sciver):
    claims, golds, tables = _mini(mini_sciver)
    c, g = claims[0], golds[0]
    paper = load_paper(mini_sciver, f"papers/{c.paper_id}.json")
    loc = OracleEvidenceLocator.from_gold(g)
    tb = {k: _bold_table().model_copy(update={"table_id": k, "paper_id": c.paper_id}) for k in tables}
    off = build_oracle(c, loc, paper, "G1", tb, mini_sciver)
    on = build_oracle(c, loc, paper, "G1", tb, mini_sciver, text_bold=True)
    assert "**92.4**" in on.request.text and "**" not in off.request.text
    assert on.request.text.replace("**", "") == off.request.text


def test_only_matched_gate():
    rec = {"notes": NOTES, "align_status": "partial"}
    assert note_for(rec, {}) == NOTES
    assert note_for(rec, {"only_matched": True}) == ""
    assert note_for({**rec, "align_status": "matched"}, {"only_matched": True}) == NOTES
    assert note_for({"notes": "", "align_status": "matched"}, {"only_matched": True}) == ""


def _out(cid, h, name="t0", status="ok", t=0.0, seed=0):
    return VerifierOutput(claim_id=cid, run_id="r", system="P0", evidence_setting="S-oracle", table_condition="IMG",
                          prompt_id="sciver_p1", request_hash=h, sample_name=name, temperature=t, seed=seed,
                          response="Answer: yes", status=status, finish_reason="stop", n_images=1)


def test_reuse_identical_only_same_hash_sample_and_ok():
    class B:   # BuiltInput tối giản
        def __init__(self, cid, h):
            self.request = type("R", (), {"claim_id": cid, "request_hash": h})()
    base = {("a", "t0"): _out("a", "h1"), ("b", "t0"): _out("b", "hX"), ("c", "t0"): _out("c", "h3", status="error")}
    got = reuse_identical_outputs([B("a", "h1"), B("b", "h2"), B("c", "h3")], base,
                                  [{"name": "t0", "temperature": 0.0, "seed": 0}], "X5I", "IMG", {})
    assert [(o.claim_id, o.table_condition, o.reused_from) for o in got] == [("a", "X5I", "IMG")]
    # đã có câu trả lời cùng hash ở X5I → không chép lại
    assert reuse_identical_outputs([B("a", "h1")], base, [{"name": "t0", "temperature": 0.0, "seed": 0}],
                                   "X5I", "IMG", {("a", "t0"): got[0]}) == []
    # khác temperature → không chép
    assert reuse_identical_outputs([B("a", "h1")], base, [{"name": "t0", "temperature": 1.0, "seed": 0}],
                                   "X5I", "IMG", {}) == []


def test_stage_x5i_shares_m4_and_copies_img_when_no_notes(mini_sciver, tmp_path):
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["IMG", "G1", "X5", "X5I"])
    cfg["verifier"]["text_bold"] = True
    cfg["verifier"]["reuse_identical"] = {"X5I": "IMG", "X5": "G1"}
    cfg["x5"] = {"calculator": True, "max_retries": 1, "only_matched": True}
    llm = ScriptedLLM(responder=_responder)
    fn = cli.resolve_stage("verify")
    assert fn(cfg, argparse.Namespace(), llm=llm, count=wc, load_image=lambda p: b"") == 0
    run_dir = next((tmp_path / "o").iterdir())
    assert not (run_dir / "X5I" / "x5_assist.jsonl").exists()                 # dùng chung file của X5
    assist = {r["claim_id"]: r for r in read_jsonl(run_dir / "X5" / "x5_assist.jsonl")}
    m4 = [q.prompt for q in llm.requests if "Reply with JSON only" in q.prompt]
    assert len(set(m4)) == len(assist)                                        # mỗi claim một prompt M4
    assert len(m4) == len(assist) + sum(r["align_status"] == "parse_error" for r in assist.values())  # + 1 lần thử lại
    img = {r.claim_id: r for r in read_jsonl(run_dir / "IMG" / "verifier_requests.jsonl", VerifierRequest)}
    x5i = {r.claim_id: r for r in read_jsonl(run_dir / "X5I" / "verifier_requests.jsonl", VerifierRequest)}
    outs = {o.claim_id: o for o in read_jsonl(run_dir / "X5I" / "verifier_outputs.jsonl", VerifierOutput)}
    for cid, r in x5i.items():
        has = CELLS_LABEL in r.text
        assert has == (assist.get(cid, {}).get("align_status") == "matched" and bool(assist[cid]["notes"]))
        assert r.prompt_id == img[cid].prompt_id and r.image_sha256 == img[cid].image_sha256
        if has:
            assert r.text.endswith(img[cid].text) and outs[cid].reused_from is None
        else:
            assert r.request_hash == img[cid].request_hash and outs[cid].reused_from == "IMG"
    assert any(CELLS_LABEL in r.text for r in x5i.values()), "phải có ít nhất một claim có ghi chú"
    # Chạy lại cùng run_id: không gọi model nữa (kết quả M4 đã lưu, kể cả parse_error của cách đọc hiện tại)
    llm2 = ScriptedLLM(responder=_responder)
    assert fn(cfg, argparse.Namespace(), llm=llm2, count=wc, load_image=lambda p: b"") == 0
    assert llm2.requests == []


def test_old_parse_errors_are_rerun_once():
    from sciverx.verifier.stage import _stale_parse_error
    assert _stale_parse_error({"align_status": "parse_error"})                      # cache trước bản sửa
    assert not _stale_parse_error({"align_status": "parse_error", "align_parser": 2})
    assert not _stale_parse_error({"align_status": "matched"})
