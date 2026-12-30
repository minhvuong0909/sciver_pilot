"""Biểu đồ tự vẽ: số đúng luật, chỉ đổi một yếu tố, tách bảng, chấm và kết luận đúng."""
import importlib.util
import json
from itertools import combinations
from pathlib import Path

import pytest

pytest.importorskip("PIL")
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("synth_charts", ROOT / "scripts" / "synth_charts.py")
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)

from sciverx.llm import ScriptedLLM  # noqa: E402
from sciverx.verifier.run_vllm import preprocess_image  # noqa: E402


@pytest.fixture
def cfg(tmp_path):
    c = sc.load_config(sc.CONFIG)
    c["synth"] = {**c["synth"], "sets": 6, "trial_sets": 1, "chunk_size": 20, "lock": str(tmp_path / "lock.json")}
    return c


def model(folder: Path, read):
    """Model giả: nhận ra hình qua bytes đã gửi, ghi số theo `read(số thật, có in số)`."""
    sets = {s["set"]: s for s in sc.answers(folder / "dap_an.jsonl")}
    known = {sc.sha(preprocess_image(p)): p.stem for p in (folder / "images").glob("*.png")}

    def reply(req):
        name, kind, n, on = known[sc.sha(req.images[0])].split("_")
        s = sets[name]
        shown = s["shown"][n]
        rows = [[g, *(str(read(s["values"][x][g], on == "on")) for x in shown)] for g in sc.REGIONS]
        return "\n".join("| " + " | ".join(r) + " |" for r in [["Region", *shown], ["---"] * (len(shown) + 1), *rows])
    return ScriptedLLM(responder=reply)


def test_sets_follow_the_design():
    for k in range(60):
        s = sc.make_set(2026, "chinh", k)
        assert s == sc.make_set(2026, "chinh", k)
        assert sorted(s["gaps"].values()) == sorted(sc.GAPS)
        a, b = s["pair"]
        for n in ("2", "4", "8"):
            assert len(s["shown"][n]) == int(n) and {a, b} <= set(s["shown"][n])
            assert abs(s["shown"][n].index(a) - s["shown"][n].index(b)) == 1
        assert set(s["shown"]["4"]) <= set(s["shown"]["8"])
        for g in sc.REGIONS:
            vals = [s["values"][n][g] for n in s["names"]]
            assert abs(s["values"][a][g] - s["values"][b][g]) == s["gaps"][g]
            assert all(v % 5 and 25 <= v <= 92 for v in vals)
            assert all(abs(x - y) >= 2 for x, y in combinations(vals, 2))


def test_printing_numbers_changes_only_the_labels():
    from PIL import ImageChops
    s = sc.make_set(2026, "chinh", 0)
    diff = ImageChops.difference(sc.draw(s, "bar", 4, False), sc.draw(s, "bar", 4, True)).convert("L")
    changed = sum(diff.histogram()[30:])
    assert 0 < changed < .01 * diff.width * diff.height


def test_read_cells_accepts_wide_transposed_and_long_tables():
    want = {("Alpha", "North"): 41.0, ("Beta", "North"): 43.0}
    assert sc.read_cells("| Region | Alpha | Beta |\n|---|---|---|\n| North | 41 | ~43% |") == want
    assert sc.read_cells("| Method | North |\n|---|---|\n| Alpha | 41 |\n| Beta | 43 |") == want
    assert sc.read_cells("| Region | Method | Score |\n|---|---|---|\n| North | Alpha | 41 |\n| North | Beta | 43 |") == want
    assert sc.read_cells("") == {}
    assert sc.read_cells("| Region | Alpha |\n|---|---|\n| North | 40-45 |") == {}


@pytest.mark.parametrize("read,passed", [
    (lambda v, on: v if on else 10 * round(v / 10), True),       # chỉ đọc đúng khi có in số
    (lambda v, on: v, False),                                    # đọc đúng cả hai → không có tác dụng
    (lambda v, on: 50, False),                                   # hỏng cả bản có in số → không dùng được
])
def test_run_and_score(cfg, tmp_path, read, passed):
    sc.make(cfg, tmp_path)
    sc.run(cfg, tmp_path, "chinh", "abc", model(tmp_path / "chinh", read))
    r = sc.score(cfg, tmp_path, "chinh")
    assert r["dat_chinh"] is passed
    assert r["dung_duoc"] is (read(43, True) == 43)
    if passed:
        assert r["o_dung"]["bar_8_on"] == 1 and r["ghi_tron"]["bar_off"]["chia_het_10"] == 1
        assert r["thu_tu"]["bar_on"]["2"] == {"dung": 18} and r["thu_tu"]["bar_off"]["2"].get("bang", 0) > 0
    with pytest.raises(SystemExit, match="một lần"):
        sc.run(cfg, tmp_path, "chinh", "abc", model(tmp_path / "chinh", read))
    with pytest.raises(SystemExit, match="không vẽ lại"):
        sc.make(cfg, tmp_path)


def test_broken_answers_count_as_wrong_and_changed_images_stop_the_run(cfg, tmp_path):
    sc.make(cfg, tmp_path)
    sc.run(cfg, tmp_path, "thu", "", ScriptedLLM(script=["no table"]))
    r = sc.score(cfg, tmp_path, "thu")
    assert set(r["o_dung"].values()) == {0} and r["thu_tu"]["bar_on"]["20"] == {"thieu": 3}
    img = next((tmp_path / "chinh" / "images").glob("*.png"))
    img.write_bytes(img.read_bytes() + b"x")
    with pytest.raises(SystemExit, match="đã khóa"):
        sc.run(cfg, tmp_path, "chinh", "abc", ScriptedLLM(script=["x"]))


def test_model_never_sees_the_answers(cfg, tmp_path):
    sc.make(cfg, tmp_path)
    llm = ScriptedLLM(script=["x"])
    sc.run(cfg, tmp_path, "thu", "", llm)
    assert {r.prompt for r in llm.requests} == {sc.CHART_PROMPT.format(caption=sc.CAPTION)}
    assert all(len(r.images) == 1 and r.temperature == 0 and r.max_tokens == 1536 for r in llm.requests)


def test_locked_design_matches_the_code():
    lock = json.loads((ROOT / "configs/experiments/synth_charts_lock.json").read_text(encoding="utf-8"))
    c = sc.load_config(sc.CONFIG)["synth"]
    text = "".join(json.dumps(sc.make_set(c["seed"], "chinh", k), ensure_ascii=False) + "\n" for k in range(c["sets"]))
    assert sc.sha(text.encode()) == lock["chinh"]["answers_sha256"]
    assert lock["chinh"]["images"] == c["sets"] * len(sc.VERSIONS)
