"""PoT v2 bước 1: đọc khai báo, tra ô, chọn claim, khóa prompt, phiếu không lộ nhãn, luật hai người chấm và ngưỡng."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pot_declare as pd  # noqa: E402

from sciverx import cli
from sciverx.config import load_config
from sciverx.llm import ScriptedLLM
from sciverx.pot.declare import parse_declaration, resolve_cells
from sciverx.pot.table_frame import table_frame
from test_pot import TWO_LEVEL

Image = pytest.importorskip("PIL.Image")
CELL = {"table": "T1", "row": "Ours", "col": "F1", "value": 92.4}


def _decl(kind="value", claimed=92.4, cells=(CELL,), **kw):
    return json.dumps({"checks": [{"part": "p", "kind": kind, "claimed": claimed, "bound": "exact", "cells": list(cells), **kw}],
                       "cannot_check": []})


def test_parse_accepts_fenced_json_and_number_strings():
    d, err = parse_declaration("```json\n" + _decl(claimed="8.1%") + "\n```")
    assert err is None and d["checks"][0]["claimed"] == 8.1
    d, err = parse_declaration('{"checks": [], "cannot_check": ["why"]}')
    assert err is None and d["cannot_check"] == ["why"]


@pytest.mark.parametrize("text,why", [
    ("no json", "không có JSON"), ('{"checks": [', "không có JSON"), ('{"checks": [}', "JSON hỏng"),
    ('{"checks": [], "cannot_check": []}', "rỗng"), (_decl(kind="supports"), "loại so sánh lạ"),
    (_decl(kind="difference"), "cần 2 ô"), (_decl(claimed=None), "thiếu số"), (_decl(claimed="a lot"), "thiếu số"),
    (_decl(kind="highest", claimed=None), "thiếu among"), (_decl(cells=[{"table": "T1", "row": "Ours"}]), "ô thiếu")])
def test_parse_never_repairs_bad_declarations(text, why):
    d, err = parse_declaration(text)
    assert d is None and why in err


def test_resolve_uses_sandbox_lookup_rules():
    f = [table_frame(TWO_LEVEL, "T1")]
    d, _ = parse_declaration(_decl(cells=[{"table": "T1", "row": "ours", "col": "Acc", "value": 92.4}]))
    assert resolve_cells(d, f) is None
    assert d["checks"][0]["cells"][0]["found"] == {"row": "Ours", "col": "CIFAR / Acc", "value": "92.4 [*]", "match": "loose"}
    for bad in ({"row": "it's \"x\"\n"}, {"table": "T9"}, {"col": "Recall"}):
        d, _ = parse_declaration(_decl(cells=[{**CELL, **bad}]))
        assert "không tra được" in resolve_cells(d, f)


@pytest.fixture
def d(mini_sciver, tmp_path):
    for p in (mini_sciver / "images").iterdir():
        Image.new("RGBA", (40, 40), (0, 0, 0, 0)).save(p, format="PNG")
    (tmp_path / "used.txt").write_text("", encoding="utf-8")
    (tmp_path / "excl.txt").write_text("", encoding="utf-8")
    cfg = {"split": "validation", "seed_global": 2026, "experiment": "t",
           "paths": {"data_root": str(mini_sciver), "work": str(tmp_path / "w"), "outputs": str(tmp_path / "o")},
           "selection": {"allow_mixed": True}, "m1": {"gold": {"audit_random_n": 1}}, "verifier": {"model": "mock"},
           "eval": {"exclude_claims_file": str(tmp_path / "excl.txt")},
           "declare": {"seed": 2026, "per_label": 1, "max_tokens": 64, "min_correct": 2, "min_correct_entailed": 1,
                       "used_ids": str(tmp_path / "used.txt"), "lock": str(tmp_path / "lock.json")}}
    p = tmp_path / "c.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    for s in ("select", "sources", "gold", "normalize"):
        assert cli.main([s, "--config", str(p)]) == 0
    return pd.Data(cfg)


def _run(d, out, answer=None):
    pd.run(d, "50", out, "abc", llm=ScriptedLLM(responder=lambda r: answer or _decl()), load_image=lambda p: b"x")


def _grade(path, who, ids, recs, wrong=(), tie=False):
    items = {i.split("-")[1]: {q: not (i in wrong and q == "o") for q in pd.CRITERIA} for i in ids}
    path.write_text(json.dumps({"sheet": pd.sheet_id(ids, recs, tie), "who": who, "items": items}), encoding="utf-8")
    return path


def test_lock_picks_unused_table_claims_and_run_checks_the_prompt(d, tmp_path):
    ids = pd.lock(d)["claim_ids"]
    assert len(ids) == 2 and all(v["item_type"] == "table" for i in ids for v in d.items(i))
    assert sorted(d.gold[i].label for i in ids) == [False, True]
    lk = Path(d.cfg["declare"]["lock"])
    rec = json.loads(lk.read_text(encoding="utf-8"))
    rec["prompt_sha256"][ids[0]] = "0"
    lk.write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(SystemExit, match="khác bản đã khóa"):
        _run(d, tmp_path / "r")
    Path(d.cfg["declare"]["used_ids"]).write_text(ids[0], encoding="utf-8")
    assert ids[0] in pd.trial(d)
    with pytest.raises(SystemExit):                                     # claim đã dùng: không vào danh sách mới
        pd.lock(d)


def test_sheet_hides_labels_and_score_follows_two_graders(d, tmp_path, capsys):
    ids, out = pd.lock(d)["claim_ids"], tmp_path / "r"
    _run(d, out)
    recs = pd.declared(d, out, ids)
    page = pd.sheet(d, out, ids, recs).read_text(encoding="utf-8")
    assert d.claims[ids[0]].text in page and "__DATA__" not in page
    data = page.split('id="data">')[1].split("</script>")[0]
    assert set(json.loads(data)["items"][0]) == {"id", "claim", "ask", "skipped", "images", "checks"}      # không có nhãn
    assert not any(w in page for w in ("Entailed", "Refuted", "Tự động tính sai"))
    a, b = _grade(tmp_path / "a.json", "An", ids, recs), _grade(tmp_path / "b.json", "Bình", ids, recs)
    assert pd.score(d, out, ids, [a, b])["passed"]
    b = _grade(tmp_path / "b.json", "Bình", ids, recs, wrong=ids[:1])
    assert pd.score(d, out, ids, [a, b]) is None and (out / "phieu_phan_xu.html").exists()   # lệch: chờ người thứ ba
    c = _grade(tmp_path / "c.json", "Chi", ids[:1], recs, wrong=ids[:1], tie=True)
    r = pd.score(d, out, ids, [a, b, c])
    assert r["correct"] == 1 and not r["passed"] and r["wrong_on"] == {"o": 1} and r["graders_agree"] == [1, 2]
    with pytest.raises(SystemExit, match="người khác nhau"):
        pd.score(d, out, ids, [a, _grade(tmp_path / "b.json", " an ", ids, recs)])


def test_broken_declarations_count_as_wrong_without_grading(d, tmp_path):
    ids, out = pd.lock(d)["claim_ids"], tmp_path / "r"
    _run(d, out, answer="no json")
    r = pd.score(d, out, ids, [_grade(tmp_path / "a.json", "An", [], pd.declared(d, out, ids)),
                               _grade(tmp_path / "b.json", "Bình", [], pd.declared(d, out, ids))])
    assert r["correct"] == 0 and len(r["auto_fail"]) == 2 and not r["passed"]


def test_config_and_locked_list():
    c = load_config(pd.CONFIG)
    dc = c["declare"]
    assert (dc["min_correct"], dc["min_correct_entailed"], dc["per_label"]) == (40, 18, 25)
    ids = json.loads(pd.at_root(dc["lock"]).read_text(encoding="utf-8"))["claim_ids"]
    from sciverx.utils.claim_list import load_claim_list
    used = set(load_claim_list(pd.at_root(dc["used_ids"]), "validation"))
    excl = set(load_claim_list(pd.at_root(c["eval"]["exclude_claims_file"]), "validation"))
    assert len(set(ids)) == 50 and not set(ids) & (used | excl) and len(used) == 72
