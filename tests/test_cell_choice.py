"""PoT v3, phần Python: che số, danh sách ô, lấy số, so và tìm ngược."""
import importlib.util
import json
from decimal import Decimal
from pathlib import Path

import pytest

from sciverx.pot import cell_choice as cc

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cell_choice_script", ROOT / "scripts" / "cell_choice.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def frame(columns, rows, fid="T1"):
    return {"id": fid, "table_id": "1", "caption": "", "columns": columns,
            "rows": [{"label": n, "cells": {c: {"text": v, "num": None, "bold": False} for c, v in zip(columns, vals)}} for n, vals in rows]}


T = frame(["Score", "Time / $\\text{ms}\\downarrow$"], [("Sweden", ["301.5", "1.2k"]), ("Poland", ["352.7", "80 ± 3"])])


def test_mask_hides_values_and_keeps_names():
    text, ask, _ = cc.mask("In Table 3, GPT-4 with K=200 reaches 93.4% while Qwen-VL 7B and ViT-L/14 get 81.")
    assert text == "In Table 3, GPT-4 with K=200 reaches [X1] while Qwen-VL 7B and ViT-L/14 get [X2]."
    assert [x.value for x in ask] == [Decimal("93.4"), Decimal(81)]


@pytest.mark.parametrize("claim,why", [
    ("A is 5.2 points higher than B", "muc_chenh"), ("yields a 0.016 BLEU improvement", "muc_chenh"),
    ("yielding 0.8% accuracy gains", "muc_chenh"), ("drops by 14.3%", "muc_chenh"), ("adds another 1.72%", "muc_chenh"),
    ("covers over 60% of firms", "nguong"), ("in 2021 it won", "nam_hoac_dem"), ("on 16 datasets", "nam_hoac_dem"),
])
def test_other_numbers_are_not_asked(claim, why):
    text, ask, skip = cc.mask(claim)
    assert not ask and [w for _, w in skip] == [why]
    if why in ("muc_chenh", "nguong"):
        assert "[#]" in text


def test_words_ending_like_a_symbol_do_not_hide_a_value():
    assert [x.text for x in cc.mask("rises from 81.2 in 93.4 rather than 85.3")[1]] == ["81.2", "93.4", "85.3"]


def test_numbers_in_a_list_follow_the_last_one():
    assert not cc.mask("yielding 0.8%, 3.9%, and 3.1% accuracy gains")[1]
    assert len(cc.mask("scores of 80.1, 83.9, and 85.2 on the three sets")[1]) == 3


def test_every_asked_number_is_gone_from_the_masked_claim():
    text, ask, _ = cc.mask("Sweden gets 352.7 versus 301.5 for Poland, about 40 million hours.")
    assert len(ask) == 3 and not any(x.text in text for x in ask)


def test_options_use_position_codes_and_clean_names():
    rows, cols = cc.options(T)
    assert rows == {"R1": "Sweden", "R2": "Poland"} and cols == {"C1": "Score", "C2": "Time / ms"}


def test_judge_and_locate_the_swapped_number():
    x = cc.mask("Sweden scores 352.7")[1][0]
    assert cc.judge(x, T, "R1", "C1") == "lech" and cc.judge(x, T, "R2", "C1") == "khop"
    assert cc.locate(x, [T]) == [("T1", "R2", "C1")]
    assert cc.judge(x, T, cc.NONE, cc.NONE) == cc.judge(x, T, "R9", "C1") == cc.judge(x, T, "R0", "C0") == "khong_ro"


@pytest.mark.parametrize("claim,cell,want", [
    ("gets 92.4", "92.41", "khop"), ("gets 92.4", "92.5", "gan"), ("gets 92.4", "85.0", "lech"), ("gets 85%", "0.85", "khop"),
    ("gets about 92.4", "92.8", "khop"), ("has 40 million hours", "40,012", "khop"), ("has 15.7 million hours", "15,701,000", "khop"),
    ("has 1.2k hours", "1,214", "khop"), ("gets 93", "93.2 ± 0.4", "khop"), ("gets 90.1", "92.4/90.1", "khop"), ("gets 80", "n/a", "khong_ro"),
])
def test_comparison(claim, cell, want):
    x = cc.mask(claim)[1][0]
    assert cc.judge(x, frame(["A"], [("m", [cell])]), "R1", "C1") == want


def test_split_is_disjoint_and_complete():
    s = json.loads((ROOT / "configs/experiments/cell_choice_split.json").read_text(encoding="utf-8"))
    assert not set(s["dev"]) & set(s["test"]) and (len(s["dev"]), len(s["test"])) == (223, 128)


def row(i, label, claim):
    ask = cc.mask(claim)[1]
    return {"id": i, "paper": i, "label": label, "ask": ask, "found": {x.key: cc.locate(x, [T]) for x in ask}}


def test_rule_only_overrides_claims_with_an_absent_number():
    here, absent, none = row("a", True, "Sweden scores 301.5"), row("b", False, "Sweden scores 399.1"), row("c", True, "Sweden wins")
    for img in (True, False, None):
        assert script.rule(here, img) is img and script.rule(none, img) is img and script.rule(absent, img) is False


def test_compare_counts_fixes_and_breaks():
    rows = [row(f"f{k}", False, "Sweden scores 399.1") for k in range(8)] + [row("b0", True, "Sweden scores 399.1")]
    r = script.compare(rows, {x["id"]: True for x in rows}, 2026, 200)
    assert (len(r["sua"]), len(r["hong"]), r["img"], r["luat"]) == (8, 1, 1, 8)
    assert r["p"] == pytest.approx(20 / 512) and r["delta"] == pytest.approx(7 / 9)
    same = script.compare(rows, {x["id"]: False for x in rows}, 2026, 200)
    assert same["p"] == 1 and same["dat"] is False


def test_measure_refuses_a_second_run(tmp_path):
    out = tmp_path / "r.json"
    out.write_text("{}")
    with pytest.raises(SystemExit, match="một lần"):
        script.measure({"cell_choice": {}}, "test", tmp_path / "p.json", out)
