"""PoT v3 bước 2: câu hỏi, mã đảo thứ tự, chọn ô và chấm."""
import importlib.util
import json
import re
from pathlib import Path

import pytest

from sciverx.llm import ScriptedLLM
from sciverx.pot.cell_pick import Item, describe, hide_one, order, pick, prompt, table_text

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cell_pick_script", ROOT / "scripts" / "cell_pick.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def frame(fid, rows, cols):
    return {"id": fid, "columns": cols, "rows": [{"label": r, "cells": {c: {"text": f"{r}-{c}"} for c in cols}} for r in rows]}


ONE = Item("c1", "X1", "Sweden scores [X1].", [frame("T1", ["Sweden", "Poland", "Spain"], ["Score", "Time"])], ["Countries"], [b"img1"])
TWO = Item("c2", "X2", "B gets [X1] and [X2].", [frame("T1", ["A", "B"], ["P"]), frame("T2", ["A", "B"], ["Q", "R", "S"])], ["one", "two"], [b"1", b"2"])


def oracle(target):
    """Model giả luôn tìm đúng ô có chữ `target`, đọc từ chính bảng trong câu hỏi như Qwen phải làm."""
    row, col = target.split("-")

    def answer(req):
        q = req.prompt.rsplit("\n\n", 1)[1]
        if "Which table" in q:
            return next(p[:2] for p in req.prompt.split("\nTable ")[1:] if target in p)
        if "Which row" in q:
            return re.search(rf"\| (R\d+): {row} \|", req.prompt)[1]
        return re.search(rf"(C\d+): {col} ", req.prompt)[1]
    return ScriptedLLM(responder=answer)


def test_both_orders_map_back_to_the_same_cell():
    for it, target, want in ((ONE, "Sweden-Time", (0, 0, 1)), (TWO, "B-Q", (1, 1, 0)), (TWO, "A-P", (0, 0, 0))):
        for flipped in (False, True):
            assert script.cell_of(pick([it], oracle(target).generate, flipped)[0]) == want


def test_flipped_view_changes_codes_and_keeps_every_cell():
    a, b = (table_text(ONE.frames[0], "x", "T1", f) for f in (False, True))
    assert "R1: Sweden" in a and "R3: Sweden" in b and "C1: Time" in b
    assert sorted(re.findall(r"\w+-\w+", a)) == sorted(re.findall(r"\w+-\w+", b))
    assert order(3, True) == [2, 1, 0]


def test_every_request_is_limited_to_listed_codes_and_gets_the_right_image():
    llm = oracle("B-Q")
    pick([TWO], llm.generate, True)
    table, row, col = llm.requests
    assert table.choices == ("T1", "T2", "NONE") and table.images == [b"2", b"1"]
    assert row.choices == ("R1", "R2", "NONE") and row.images == [b"2"]
    assert col.choices == ("C1", "C2", "C3", "NONE") and all(r.temperature == 0 for r in llm.requests)


def test_none_or_unknown_code_stops_without_a_cell():
    for bad in ("NONE", "R9", ""):
        llm = ScriptedLLM(script=[bad])
        assert script.cell_of(pick([ONE], llm.generate, False)[0]) is None and len(llm.requests) == 1


def test_locked_items_are_true_dev_claims_only_and_sets_are_disjoint():
    lk = json.loads((ROOT / "configs/experiments/cell_pick_items.json").read_text(encoding="utf-8"))
    dev = set(json.loads((ROOT / "configs/experiments/cell_choice_split.json").read_text(encoding="utf-8"))["dev"])
    main, trial = ({(r[0], r[1]) for r in lk[k]["items"]} for k in ("chinh", "thu"))
    assert (len(main), len(trial)) == (84, 20) and {i for i, _ in main | trial} <= dev
    assert not {i for i, _ in main} & {i for i, _ in trial}


CFG = {"cell_pick": {"items": "x", "seed": 1, "bootstrap": 200, "min_precision": .9, "min_coverage": .5, "max_absent_guess": .1}}


def result(tmp_path, monkeypatch, pairs):
    rows = [[f"c{k}", "X1", [0, 0, 0]] for k in range(len(pairs))]
    monkeypatch.setattr(script, "locked", lambda cfg, which: {"items": rows})
    g = lambda c: dict(zip(("table", "row", "col"), c or (0, None, None)))  # noqa: E731
    (tmp_path / "chinh").mkdir()
    (tmp_path / "chinh" / "chon_o.json").write_text(json.dumps({"picks": [
        {"claim_id": r[0], "key": "X1", "luot1": g(a), "luot2": g(b)} for r, (a, b) in zip(rows, pairs)]}))
    return script.score(CFG, "chinh", tmp_path)


def test_score_counts_only_agreeing_picks_as_sure(tmp_path, monkeypatch):
    ok, wrong = (0, 0, 0), (0, 1, 0)
    r = result(tmp_path, monkeypatch, [(ok, ok)] * 9 + [(wrong, wrong), (ok, wrong), (None, None)])
    assert r["chac"] == 10 and r["dung_khi_chac"] == .9 and r["phu"] == pytest.approx(10 / 12)
    assert r["dung_luot1"] == pytest.approx(10 / 12) and r["sai_o_buoc"] == {"sai_hang": 1, "khong_chon": 1}


def test_disagreeing_picks_lower_the_coverage(tmp_path, monkeypatch):
    ok, wrong = (0, 0, 0), (0, 0, 1)
    assert result(tmp_path, monkeypatch, [(ok, ok)] * 4 + [(ok, wrong)] * 6)["phu"] == .4


def test_run_refuses_a_second_time(tmp_path):
    (tmp_path / "thu").mkdir()
    (tmp_path / "thu" / "chon_o.json").write_text("{}")
    with pytest.raises(SystemExit, match="một lần"):
        script.run(CFG, "thu", tmp_path)


def test_none_is_allowed_at_the_column_step_too():
    llm = ScriptedLLM(script=["R1", "NONE"])
    got = pick([ONE], llm.generate, False)[0]
    assert script.cell_of(got) is None and got["row"] == 0 and len(llm.requests) == 2


def test_absent_numbers_score_none_and_confident_guesses(tmp_path):
    (tmp_path / "vang").mkdir()
    g = lambda c: dict(zip(("table", "row", "col"), c or (0, None, None)))  # noqa: E731
    pairs = [(None, None), (None, (0, 1, 1)), ((0, 0, 0), (0, 0, 0)), ((0, 0, 0), (0, 1, 0))]
    picks = {(f"c{k}", "X1"): {"luot1": g(a), "luot2": g(b)} for k, (a, b) in enumerate(pairs)}
    r = script.score_absent([[f"c{k}", "X1", None] for k in range(4)], picks, tmp_path)
    assert r["none_luot1"] == .5 and r["chon_bua_ma_chac"] == .25


def test_only_the_asked_number_its_repeats_and_differences_are_hidden():
    claim = "With 700 samples it gets 90.3, up 2.3 points from 88.0, and 90.3 again."
    assert hide_one(claim, "X2") == "With 700 samples it gets [X2], up [#] points from 88.0, and [X2] again."


@pytest.mark.parametrize("precision,coverage,guess,want", [
    (.9, .5, .1, True), (.89, .5, .1, False), (.9, .49, .1, False), (.9, .5, .11, False)])
def test_verdict_needs_all_three_conditions(tmp_path, monkeypatch, precision, coverage, guess, want):
    (tmp_path / "chinh").mkdir()
    got = {"chinh": {"dung_khi_chac": precision, "phu": coverage}, "vang": {"chon_bua_ma_chac": guess}}
    monkeypatch.setattr(script, "score", lambda cfg, which, out: got[which])
    assert script.verdict(CFG, tmp_path)["dat"] is want


def test_describe_sees_the_claim_only_and_its_sentence_reaches_the_question():
    it = Item("c1", "X1", "Sweden scores [X1].", ONE.frames, ["Countries"], [b"img1"])
    llm = ScriptedLLM(script=["The score\nof Sweden."])
    describe([it], llm.generate)
    req = llm.requests[0]
    assert not req.images and req.choices is None and "Sweden-Score" not in req.prompt and "Sweden scores [X1]." in req.prompt
    text = prompt(it, "row", False, 0)[0]
    assert "What [X1] measures: The score of Sweden." in text and text.index("R1: Sweden") < text.index("Claim: ")
