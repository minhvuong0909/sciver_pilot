"""Log đọc biểu đồ đầy đủ và stage compare-log. Mọi dữ liệu ở đây là giả."""

import argparse
import csv
import hashlib
import json
import shutil

import pytest

from sciverx import cli
from sciverx.chart_assist import NOTES_LABEL
from sciverx.evaluation import number_match as nm
from sciverx.evaluation.compare_log import (FAKE, FIX, GAIN, KEEP_BAD, KEEP_OK, LOSS, ROUND, ROUND_FAKE, chart_row, check_report,
                                            result_text, table_change, transition)
from sciverx.llm import LLMResponse
from sciverx.m1_prepare import work_dir
from sciverx.m1_prepare.units import whitespace_counter as wc
from sciverx.oracle_assist import CELLS_LABEL
from sciverx.schemas import ClaimInput, VerifierOutput
from sciverx.utils.io import read_json, read_jsonl, write_jsonl
from sciverx.verifier.run_vllm import preprocess_image, preprocess_image_white

from test_x5ic_7b import LLM, _run, _setup

XSS = "<script>alert(1)</script>"
CLAIMS = {0: "Ours reaches 92.4 F1, 1.5 points above BERT.", 1: f"The value is 0.5 at step 1 {XSS}.",
          2: "Ours scores 92 while others score 77.7.", 3: "The curve hits 160.5.", 4: "The model has 1.2M parameters."}


class Answers(LLM):
    """Như LLM của test_x5ic_7b; ghi lại sha256 từng ảnh thật sự gửi khi đọc biểu đồ, và trả lời theo ghi chú."""

    def __init__(self):
        super().__init__()
        self.sent = []

    def generate(self, reqs):
        self.sent += [hashlib.sha256(r.images[0]).hexdigest() for r in reqs if r.prompt.startswith("Read the chart")]
        out = super().generate(reqs)
        return [o if r.prompt.startswith("Read the chart") or "Reply with JSON only" in r.prompt else
                LLMResponse(text=f"{XSS} The value is 92.4. Final answer: Answer: {self.say(r.prompt)}",
                            finish_reason="stop", prompt_tokens=5, output_tokens=7) for r, o in zip(reqs, out)]

    @staticmethod
    def say(prompt):
        if "S260" in prompt:           # X5IC_FIX, claim 1 (Refuted): bảng đọc từ ảnh nền trắng
            return "no"
        return "no" if CELLS_LABEL in prompt and "1.5 points above" in prompt else "yes"


def _prepare(root, tmp_path, second=(160, 160, 160), conds=None):
    rows = json.loads((root / "valset.json").read_text(encoding="utf-8"))
    for i, text in CLAIMS.items():
        rows[i]["claim"] = text
    (root / "valset.json").write_text(json.dumps(rows), encoding="utf-8")
    cfg = _setup(root, tmp_path, second)
    if conds:
        cfg["verifier"]["table_conditions"] = conds
    excl = tmp_path / "exclude.txt"
    excl.write_text("validation-4  # bảng hỏng\n", encoding="utf-8")
    cfg["eval"] = {"exclude_claims_file": str(excl), "bootstrap_n": 20, "reference": "IMG"}
    return cfg


def _b0(cfg, run_dir, skip=()):
    claims = read_jsonl(work_dir(cfg) / "claims_input.jsonl", ClaimInput)
    write_jsonl(run_dir / "B0" / "verifier_outputs.jsonl", [VerifierOutput(
        claim_id=c.claim_id, run_id="r", system="B0", evidence_setting="S-oracle", table_condition="IMG", prompt_id="p",
        request_hash="", sample_name="b0", temperature=0, seed=-1, response="Answer: no", finish_reason="unknown", n_images=1,
        pred_old=False, pred_new=False) for c in claims if c.claim_id not in skip])


def _stage(name, cfg, **kw):
    return cli.resolve_stage(name)(cfg, argparse.Namespace(**kw))


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def done(mini_sciver, tmp_path):
    cfg, llm = _prepare(mini_sciver, tmp_path), Answers()
    d = _run(cfg, llm)
    _b0(cfg, d, skip=("validation-2",))
    assert _stage("report", cfg) == 0 and _stage("compare-log", cfg) == 0
    out = d / "eval" / "compare"
    return argparse.Namespace(cfg=cfg, llm=llm, run=d, out=out, root=mini_sciver,
                              claims={r["claim_id"]: r for r in read_jsonl(out / "claims.jsonl")},
                              charts={r["image_path"]: r for r in read_jsonl(out / "charts.jsonl")},
                              numbers=_csv(out / "numbers.csv"))


# ---------------------------------------------------------------- Phần 1: log lúc chạy

def test_requests_are_the_same_as_before_the_log_was_added(mini_sciver, tmp_path):
    """Mã băm chụp trên commit ngay trước khi thêm log (def32c8): prompt của cả năm điều kiện không đổi một chữ."""
    d = _run(_setup(mini_sciver, tmp_path, (160, 160, 160)), LLM())
    rows = [[c, r["claim_id"], r["prompt_id"], r["text"]] for c in ("IMG", "X5IC", FIX, ROUND, FAKE)
            for r in read_jsonl(d / c / "verifier_requests.jsonl")]
    assert hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest() == \
        "40cfd97dbbdb515c3bb99952a041aa0bdc8424388cd60c6d01108a968eb84736"


def test_chart_log_keeps_everything_the_model_saw_and_said(done):
    old = {r["image_path"]: r for r in read_jsonl(done.run / "X5IC" / "chart_assist.jsonl")}
    new = {r["image_path"]: r for r in read_jsonl(done.run / FIX / "chart_assist.jsonl")}
    black = "images/2409.00001v1_figure_1.png"
    assert set(new) == {black} and new[black]["background"] == "white" and old[black]["background"] == "original"
    assert (old[black]["max_chart_tokens"], new[black]["max_chart_tokens"]) == (1536, 3072)
    assert old[black]["finish_reason"] == "stop" and old[black]["raw_text"].startswith("| Step |")
    assert old[black]["image_sent_size"] == [300, 300]
    assert sorted(r["image_sent_sha256"] for r in (*old.values(), *new.values())) == sorted(done.llm.sent)


def test_truncated_chart_keeps_its_full_text():
    from sciverx.chart_assist import extract_charts

    class Cut:
        def generate(self, reqs):
            return [LLMResponse(text="| a | b |\n" + "| 1 | 2 |\n" * 200, finish_reason="length", prompt_tokens=9, output_tokens=8)]
    r = extract_charts([("k", "p", "c")], Cut(), {"max_chart_tokens": 8}, lambda p: b"x")[0].record()
    assert r["status"] == "truncated" and len(r["raw_text"]) > 1900 and len(r["raw_tail"]) == 300
    assert (r["finish_reason"], r["prompt_tokens"], r["output_tokens"], r["max_chart_tokens"]) == ("length", 9, 8, 8)


def _strip_new_fields(run):
    """Biến log thành log của code cũ."""
    for c in ("X5IC", FIX):
        p = run / c / "chart_assist.jsonl"
        keep = ("image_path", "status", "table", "n_rows", "raw_tail", "errors", "chart_prompt")
        write_jsonl(p, [{k: r[k] for k in keep} for r in read_jsonl(p)])
    p = run / "X5IC" / "x5_assist.jsonl"
    write_jsonl(p, [{k: v for k, v in r.items() if k not in ("cells", "checks")} for r in read_jsonl(p)])


def test_old_logs_resume_without_model_calls_and_still_compare(done):
    _strip_new_fields(done.run)
    before = {c: (done.run / c / "verifier_requests.jsonl").read_bytes() for c in ("X5IC", FIX, ROUND, FAKE, ROUND_FAKE)}
    llm = Answers()
    _run(done.cfg, llm)
    assert not llm.reads and not llm.verify
    assert all((done.run / c / "verifier_requests.jsonl").read_bytes() == b for c, b in before.items())
    assert _stage("compare-log", done.cfg) == 0
    text = (done.out / "summary.md").read_text(encoding="utf-8")
    assert "thiếu trường raw_text" in text and "thiếu cells, checks" in text
    rec = next(r for r in read_jsonl(done.out / "claims.jsonl") if r["claim_id"] == "validation-0")
    cells = next(s for s in rec["sources"] if s["type"] == "m4_cells")["cells"]
    assert {c["text_norm"] for c in cells} == {"90.9", "92.4"} and all("cell_id" not in c for c in cells)


def test_structured_notes_are_logged_but_never_sent(done):
    recs = {r["claim_id"]: r for r in read_jsonl(done.run / "X5IC" / "x5_assist.jsonl")}
    r = recs["validation-0"]
    assert [(c["cell_id"], c["row_header"], c["text_norm"]) for c in r["cells"]] == [("r1c1", "BERT", "90.9"), ("r2c1", "Ours", "92.4")]
    assert r["checks"] and all(ln in r["notes"] for c in r["checks"] for ln in c["lines"])
    assert all(ln in r["notes_round"] for c in r["checks"] for ln in c["lines_round"])
    for c in ("X5IC", FIX, ROUND, FAKE, ROUND_FAKE):
        text = (done.run / c / "verifier_requests.jsonl").read_text(encoding="utf-8")
        assert "cell_id" not in text and "evidence_values" not in text


# ---------------------------------------------------------------- Phần 2: claims, sources

def test_claim_transitions_same_request_and_missing_claim(done):
    c0, c1, c2 = (done.claims[f"validation-{i}"] for i in (0, 1, 2))
    assert c0["pairs"]["B0→IMG"] == {"change": GAIN, "same_request": None}
    assert c0["pairs"]["IMG→X5IC"] == {"change": LOSS, "same_request": False}
    assert c0["pairs"][f"X5IC→{FIX}"] == {"change": KEEP_BAD, "same_request": True}
    assert c1["pairs"][f"X5IC→{FIX}"] == {"change": GAIN, "same_request": False}
    assert c2["conditions"]["B0"] is None and c2["pairs"]["B0→IMG"] == {"change": "", "same_request": None}
    assert c0["conditions"][FIX]["reused_from"] == "X5IC" and XSS in c0["conditions"]["IMG"]["response"]
    row = next(r for r in _csv(done.out / "claims.csv") if r["claim_id"] == "validation-0")
    assert row["IMG→X5IC"] == LOSS and row["X5IC_correct"] == "false" and "response" not in " ".join(row)


def test_transition_counts_unparsed_answers_as_wrong():
    o = lambda p: VerifierOutput(claim_id="c", run_id="r", system="P0", evidence_setting="S-oracle", table_condition="IMG",  # noqa: E731
                                 prompt_id="p", request_hash="h", sample_name="t0", temperature=0, seed=0, response="",
                                 finish_reason="stop", n_images=1, pred_new=p)
    assert transition(o(None), o(False), False) == GAIN and transition(o(True), o(None), True) == LOSS
    assert transition(o(True), o(True), True) == KEEP_OK and transition(None, o(True), True) == ""


def test_sources_name_every_source_and_who_saw_it(done):
    everyone = ["B0", "IMG", "X5IC", FIX, ROUND, FAKE, ROUND_FAKE]
    s = {}
    for x in done.claims["validation-3"]["sources"]:              # một biểu đồ + một bảng
        s.setdefault(x["type"], []).append(x)
    assert set(s) == {"table_image", "chart_image", "caption", "context", "table_text_g1", "m4_cells", "computed", "chart_before",
                      "chart_after", "swapped_table"}
    for k in ("table_image", "chart_image", "caption", "context"):
        assert all(x["seen_by"] == everyone for x in s[k])
    assert s["table_text_g1"][0]["seen_by"] == [] and "92.4" in s["table_text_g1"][0]["text"]
    assert s["chart_before"][0]["seen_by"] == ["X5IC"] and s["chart_after"][0]["seen_by"] == [FIX, ROUND]
    assert s["swapped_table"][0]["seen_by"] == [FAKE] and "S0" in s["swapped_table"][0]["text"]
    assert s["swapped_table"][1]["seen_by"] == [ROUND_FAKE] and "S260" in s["swapped_table"][1]["text"]
    assert "Our model reaches 92.4 F1." in s["context"][0]["text"]
    m4 = next(x for x in done.claims["validation-0"]["sources"] if x["type"] == "m4_cells")
    assert m4["align_status"] == "matched" and m4["seen_by"] == ["X5IC", FIX, ROUND, FAKE, ROUND_FAKE]
    blocks = done.claims["validation-3"]["note_blocks"]
    assert NOTES_LABEL in blocks["X5IC"] and "Final answer" not in blocks["X5IC"] and "Claim:" not in blocks["X5IC"]


def test_notes_that_were_not_used_are_not_reported_as_seen(done):
    p = done.run / "X5IC" / "x5_assist.jsonl"
    write_jsonl(p, [{**r, "notes": "- Table 1: other = 5", "notes_round": "- Table 1: other = 5"} for r in read_jsonl(p)])
    _stage("compare-log", done.cfg)
    rec = next(r for r in read_jsonl(done.out / "claims.jsonl") if r["claim_id"] == "validation-0")
    assert next(x for x in rec["sources"] if x["type"] == "m4_cells")["seen_by"] == []


# ---------------------------------------------------------------- numbers.csv

def _num(done, cid, number):
    return next(r for r in done.numbers if r["claim_id"] == cid and r["number"].startswith(number))


def test_numbers_csv_covers_every_status(done):
    r = _num(done, "validation-0", "92.4")
    assert r["table_g1"].startswith("exact: 92.4 @ Bảng 1 r2c1") and "reaches 92.4 F1" in r["surrounding"] and r["m4_cells"].startswith("exact")
    assert r["chart_before"] == r["chart_after"] == "no_source" and r["answer_B0"] == "not_found"
    assert r["computed"] == "no_source" and r["context"].startswith("exact: 92.4 @ đoạn văn")
    assert _num(done, "validation-2", "92")["table_g1"].startswith("rounded: 92.4")
    assert _num(done, "validation-2", "77.7")["table_g1"] == "not_found"
    assert _num(done, "validation-2", "92")["answer_B0"] == ""                      # thiếu log khác với không có nguồn
    lost = _num(done, "validation-1", "0.5")
    assert lost["chart_before"].startswith("exact: 0.5 @ item 1, dòng 1 (1), cột S0") and lost["chart_after"] == "not_found"
    assert lost["chart_change"] == "lost" and done.claims["validation-1"]["chart_numbers_lost"] == ["0.5"]


def test_computed_column_matches_the_result_and_not_the_inputs(done):
    p = done.run / "X5IC" / "x5_assist.jsonl"
    recs = read_jsonl(p)
    for r in recs:
        if r["claim_id"] == "validation-0":
            r["checks"] = [{"lines": ["- Ours (92.4) - BERT (90.9) = 1.5"], "lines_round": ["- Ours (92.4) - BERT (90.9) = 1.5"]}]
    write_jsonl(p, recs)
    _stage("compare-log", done.cfg)
    done.numbers = _csv(done.out / "numbers.csv")
    assert _num(done, "validation-0", "1.5")["computed"].startswith("exact: 1.5")
    assert _num(done, "validation-0", "92.4")["computed"] == "not_found"


@pytest.mark.parametrize("claim,source,want", [
    ("is 1.2 now", "1.2M", "not_found"), ("is 1.2M now", "1.2M", "exact"), ("is 1.2 now", "1.2 million", "not_found"),
    ("is 10 now", "10^{-3}", "not_found"), ("is 5 now", "5 × 10^{3}", "not_found"), ("is 1.5 now", "Gemini-1.5", "not_found"),
    ("Gemini-1.5 wins", "Gemini-1.5", "exact"), ("is 0.37 now", "0.35-0.37", "exact"), ("is 0.3 now", "85.2 ± 0.3", "exact"),
    ("is 1,234 now", "1234", "exact"), ("is 92.4 now", "92.37", "rounded"), ("is 92.4 now", "92.46", "not_found"),
    ("is 3x now", "3.01", "rounded")])
def test_number_matching(claim, source, want):
    (n,) = nm.claim_numbers(claim)
    assert nm.status_of(nm.cell_text(n, [("x", source)])) == want


def test_very_long_number_in_a_source_does_not_stop_the_export():
    (n,) = nm.claim_numbers("is 0.1234 now")
    assert nm.cell_text(n, [("x", "id 123456789012345678901234567890123 end")]) == "not_found"


def test_number_hits_are_capped_at_three_places():
    (n,) = nm.claim_numbers("is 7 now")
    assert nm.cell_text(n, [("x", "7 7 7 7 7")]).count("@") == 3


def test_result_text_drops_inputs_and_rounding_range():
    assert result_text("- Ours (0.91) - BERT (0.55) = 0.36 (0.35 to 0.37, inputs are rounded)") == "0.36"
    assert result_text('- Column "F1" (3 rows): highest = Ours (92.4); lowest = BERT (90.9)') == "highest = Ours (92.4); lowest = BERT (90.9)"


# ---------------------------------------------------------------- biểu đồ, ảnh

def test_black_chart_has_both_images_and_plain_chart_is_copied(done):
    black, plain = (done.charts[f"images/{p}_figure_1.png"] for p in ("2409.00001v1", "2409.00002v2"))
    assert black["source"] == "reread_black" and not black["was_truncated"] and black["black_background"]
    assert plain["source"] == "copied" and plain["same_table"] and plain["after"] == plain["before"] and plain["image_after"] is None
    for side, fn in (("image_before", preprocess_image), ("image_after", preprocess_image_white)):
        assert (done.out / black[side]["file"]).read_bytes() == fn(done.root / black["image_path"])
    assert black["sha_check"] == {"before": True, "after": True} and plain["sha_check"] == {"before": True, "after": True}
    assert black["table_change"] == "structure_changed" and black["changed_cells"] == [] and black["human_check"] == ""
    assert black["claim_ids"] == ["validation-1"]
    n_images = {v for c in done.claims.values() for v in c["images"]}
    assert len(list((done.out / "images").iterdir())) <= len(n_images) + 1


def test_changed_cells_are_listed_only_for_the_same_structure():
    t = lambda *rows: "\n".join(["| x | a | b |", "|---|---|---|", *rows])  # noqa: E731
    kind, cells = table_change(t("| 1 | 5 | 6 |", "| 2 | 7 | 8 |"), t("| 1 | 5 | 6 |", "| 2 | 7 | 9 |"))
    assert kind == "cells_changed" and [(c["row"], c["col"], c["before"], c["after"]) for c in cells] == [("2", "b", "8", "9")]
    assert table_change(t("| 1 | 5 | 6 |"), t("| 3 | 5 | 6 |")) == ("structure_changed", [])
    assert table_change(t("| 1 | 5 | 6 |"), t("| 1 | 5 | 6 |", "| 2 | 5 | 6 |")) == ("structure_changed", [])
    # nhãn dòng trùng nhau: không biết ghép dòng nào với dòng nào
    assert table_change(t("| 1 | 5 | 6 |", "| 1 | 5 | 7 |"), t("| 1 | 5 | 6 |", "| 1 | 5 | 9 |")) == ("structure_changed", [])
    assert table_change("", t("| 1 | 5 | 6 |")) == ("before_unusable", [])


def test_chart_source_black_wins_over_truncated_and_unknown_stays_empty():
    cut, ok = {"status": "truncated", "table": ""}, {"status": "ok", "table": "| a | b |\n|---|---|\n| 1 | 2 |"}
    r = chart_row("p", cut, ok, True, True)
    assert r["source"] == "reread_black" and r["was_truncated"]
    assert chart_row("p", cut, ok, True, False)["source"] == "reread_truncated"
    for args in ((ok, None, False, False), (None, None, True, False), (ok, None, True, True)):   # không tự điền bản sau
        r = chart_row("p", *args)
        assert r["source"] == "" and r["after"] is None and r["same_table"] is None and r["note"]


# ---------------------------------------------------------------- summary, HTML, lượt thiếu dữ liệu

def test_summary_matches_verdict_report(done):
    from sciverx.evaluation.compare_log import build
    rep = read_json(done.run / "eval" / "verdict_report.json")
    d = build(done.cfg, done.run, done.out)
    assert {p: v["report"] for p, v in d["pairs"].items()} == {
        ("B0", "IMG"): "khớp", ("IMG", "X5IC"): "khớp", ("X5IC", FIX): "khớp", (FIX, ROUND): "khớp",
        ("B0", ROUND): "khớp", (FAKE, "X5IC"): "khớp", ("IMG", ROUND): "khớp", (ROUND_FAKE, ROUND): "khớp"}
    for c in ("X5IC", FIX, ROUND, FAKE, ROUND_FAKE):                 # config hứa so mọi X5IC* với code gốc
        assert rep["compare"][f"{c}_vs_B0/pred_new"]["b0~t0"]["mcnemar_p"] is not None
    r = rep["compare"]["X5IC_vs_IMG/pred_new"]["t0"]
    row = d["pairs"]["IMG", "X5IC"]["main"]["Tất cả"]
    assert row["n"] == r["n"] == 4 and row["correct_a"] / 4 == r["acc_a"] and row["correct_b"] / 4 == r["acc_b"]   # đã trừ validation-4
    assert row["net"] == row["gain"] - row["loss"] == row["correct_b"] - row["correct_a"]
    assert check_report(rep, ("IMG", "X5IC"), ("t0", "t0"), {**row, "correct_b": 0}).startswith("LỆCH")
    text = (done.out / "summary.md").read_text(encoding="utf-8")
    assert "không suy ra claim đúng hay sai" in text.lower() and "verdict_report.md" in text and "LỆCH" not in text
    assert f"| Tất cả | 4 | {row['correct_a']} | {row['correct_b']} |" in text


def test_same_request_with_a_different_answer_is_reported_as_noise(done):
    p = done.run / FIX / "verifier_outputs.jsonl"
    rows = read_jsonl(p)
    for r in rows:
        if r["claim_id"] == "validation-0":
            r["pred_new"] = not r["pred_new"]
    write_jsonl(p, rows)
    from sciverx.evaluation.compare_log import build
    assert build(done.cfg, done.run, done.out)["pairs"]["X5IC", FIX]["main"]["Tất cả"]["noise"] == 1


def test_html_escapes_text_and_works_from_disk(done):
    page = (done.out / "index.html").read_text(encoding="utf-8")
    data = "".join(p.read_text(encoding="utf-8") for p in (done.out / "data").glob("*.js"))
    assert XSS not in page and XSS not in data and "&lt;script&gt;alert(1)&lt;/script&gt;" in page and "&lt;script&gt;" in data
    assert "fetch(" not in page and "base64" not in page + data and "http" not in page
    assert 'src="images/' in page and "suy ra claim" in page
    body = json.loads(data.split(",", 1)[1].rsplit(");", 1)[0])
    assert set(body) == set(done.claims)
    assert '<td rowspan="1" colspan="1" class=hit title="r2c1">92.4</td>' in body["validation-0"]
    assert "<mark>92.4</mark>" in body["validation-0"] and body["validation-3"].count("class=col") >= 10


def test_run_without_b0_and_fix_reports_what_is_missing(mini_sciver, tmp_path):
    cfg = _prepare(mini_sciver, tmp_path, conds=["IMG", "X5IC"])
    d = _run(cfg, Answers())
    assert _stage("compare-log", cfg) == 0
    out = d / "eval" / "compare"
    text = (out / "summary.md").read_text(encoding="utf-8")
    assert "Không có: lượt chạy thiếu B0" in text and f"thiếu {FIX}" in text and "chưa có verdict_report.json" in text
    assert all(r["after"] is None and r["source"] == "" for r in read_jsonl(out / "charts.jsonl"))
    assert {r["chart_after"] for r in _csv(out / "numbers.csv") if r["claim_id"] == "validation-1"} == {""}


def test_unfinished_run_and_logs_without_requests(done):
    for p in done.run.glob("*/verifier_requests.jsonl"):
        p.unlink()
    p = done.run / FAKE / "verifier_outputs.jsonl"
    lines = p.read_text(encoding="utf-8").splitlines()
    p.write_text(lines[0] + "\n" + lines[1][:40], encoding="utf-8")              # đang ghi dở
    (done.root / "images/2409.00002v2_figure_1.png").unlink()
    assert _stage("compare-log", done.cfg) == 0
    text = (done.out / "summary.md").read_text(encoding="utf-8")
    assert "dòng hỏng hoặc ghi dở" in text and "thiếu X5IC/verifier_requests.jsonl" in text and "ảnh bằng chứng không đọc được" in text
    r = next(r for r in read_jsonl(done.out / "claims.jsonl") if r["claim_id"] == "validation-0")
    assert r["note_blocks"]["X5IC"] is None and r["table_notes_old"]


def test_unusual_text_and_half_written_files_do_not_lose_records(done):
    p = done.run / "IMG" / "verifier_outputs.jsonl"
    rows = read_jsonl(p)
    for r in rows:
        r["response"] = "a\u2028b\x85c"
    write_jsonl(p, rows)
    with p.open("ab") as f:
        f.write('{"claim_id": "é'.encode()[:-1])                    # đứt giữa một chữ UTF-8
    (done.run / "manifest.json").write_text('{"cl', encoding="utf-8")
    assert _stage("compare-log", done.cfg) == 0
    recs = read_jsonl(done.out / "claims.jsonl")
    assert len(recs) == 5 and all(r["conditions"]["IMG"]["response"] == "a\u2028b\x85c" for r in recs)
    text = (done.out / "summary.md").read_text(encoding="utf-8")
    assert "IMG/verifier_outputs.jsonl: dòng hỏng hoặc ghi dở, bỏ qua: 1" in text and "manifest.json hỏng" in text


def test_black_table_image_also_has_a_white_copy(done):
    from PIL import Image
    rel = done.claims["validation-0"]["images"][0]
    Image.new("RGBA", (300, 300), (0, 0, 0, 0)).save(done.root / rel)
    from sciverx.verifier import white_background
    white_background.white_changed_share.cache_clear()
    _stage("compare-log", done.cfg)
    r = next(r for r in read_jsonl(done.out / "claims.jsonl") if r["claim_id"] == "validation-0")
    s = next(x for x in r["sources"] if x["type"] == "table_image")
    assert r["has_black_background"] and (done.out / s["image_white"]["file"]).read_bytes() == preprocess_image_white(done.root / rel)


def test_run_dir_and_white_run_stay_out_of_the_config(done, tmp_path, monkeypatch, capsys):
    white = tmp_path / "white"
    shutil.copytree(done.run / "IMG", white / "IMG")
    shutil.copytree(done.run / FIX, white / "IMG_WHITE")
    moved = tmp_path / "moved"
    shutil.copytree(done.run, moved)
    seen = {}
    real = cli.resolve_stage("compare-log")
    monkeypatch.setattr(cli, "load_config", lambda p: done.cfg)
    monkeypatch.setattr(cli, "resolve_stage", lambda n: lambda cfg, args: seen.update(cfg=json.dumps(cfg)) or real(cfg, args))
    before = json.dumps(done.cfg)
    assert cli.main(["compare-log", "--config", "x", "--run-dir", str(moved), "--white-run", str(white)]) == 0
    assert seen["cfg"] == before
    r = next(r for r in read_jsonl(moved / "eval/compare/claims.jsonl") if r["claim_id"] == "validation-0")
    assert r["white_run"]["change"] == LOSS and r["white_run"]["IMG"]["pred_new"] is True
    assert "IMG → IMG_WHITE" in (moved / "eval/compare/summary.md").read_text(encoding="utf-8")
    assert cli.main(["compare-log", "--config", "x", "--run-dir", str(tmp_path / "none")]) == 2
