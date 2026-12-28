"""scripts/grade_chart30.py: phiếu không lộ model, điểm về đúng model, chỉ mở khóa khi hai người đã thống nhất."""

import json
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from sciverx.llm import LLMResponse  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import grade_chart30 as gc  # noqa: E402
import read_chart30 as rc  # noqa: E402

OLD, NEW, N = "qwen25vl_7b", "qwen3vl_32b", 16


class Fake:
    """Model giả: bảng mang dấu riêng để lần lại được bảng nào của model nào."""

    def __init__(self, mark, bad=()):
        self.mark, self.bad = mark, bad

    def generate(self, reqs):
        out = []
        for r in reqs:
            n = re.search(r"Figure (\d+):", r.prompt)[1]
            ok = int(n) not in self.bad
            out.append(LLMResponse(f"| x | <b>{n}</b> |\n|---|---|\n| 1 | {self.mark}.{n} |" if ok else "cannot read", "stop", 9, 9))
        return out


@pytest.fixture
def run(tmp_path):
    data, out, rows = tmp_path / "chart30", tmp_path / "runs", []
    (data / "images").mkdir(parents=True)
    for i in range(1, N + 1):
        f = data / "images" / f"{i}.png"
        Image.new("RGB", (240, 230), (i, 200, 200)).save(f)
        rows.append({"id": i, "image": f"images/{i}.png", "caption": f"Figure {i}: </script><script>x", "size": [240, 230],
                     "group": "gon" if i <= 12 else "day_dac", "claim_ids": ["validation-SECRET"], "sha256": rc.sha(f.read_bytes())})
    (data / "data.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    index = rc.prepare(data, out, rc.sha((data / "data.jsonl").read_bytes()), N)
    rc.read_all(OLD, index, out, lambda s: Fake(111, bad=(2,)), {})
    rc.read_all(NEW, index, out, lambda s: Fake(999), {})
    gc.make(out, index, OLD, NEW)
    key = json.loads((out / "cham" / gc.KEY).read_text(encoding="utf-8"))
    return out, index, key


def _file(tmp_path, key, who, grade, sheet=None, only=None):
    """grade(model, id) → điểm; ảnh 2 của model cũ không có bảng nên không có điểm."""
    g = {f"{i}{'AB'[k]}": grade(m, int(i)) for i, ms in key["order"].items() for k, m in enumerate(ms) if (m, i) != (OLD, "2")}
    g = {k: v for k, v in g.items() if only is None or k in only}
    f = tmp_path / f"cham_{who}.json"
    f.write_text(json.dumps({"sheet": sheet or key["sheet"], "grader": who, "grades": g, "notes": {}}), encoding="utf-8")
    return f


def _good_new(m, i):
    return "dung" if m == NEW and i <= 9 else "gan" if m == OLD and i <= 4 else "sai"


def test_sheet_hides_models_and_escapes_text(run):
    out, _, key = run
    page = (out / "cham" / gc.SHEET).read_text(encoding="utf-8")
    low = page.lower()
    assert "qwen" not in low and "secret" not in low and key["old"] not in page
    assert page.count("<script>") == 1 and "&lt;b&gt;3&lt;/b&gt;" in page
    assert page.count('class="card" data-k=') == 2 * N - 1 and "không đưa ra được bảng" in page
    assert sum(ms[0] == NEW for ms in key["order"].values()) == N // 2
    for i, ms in key["order"].items():                      # bảng A trên phiếu đúng là của model ghi trong khóa
        for k, m in zip("AB", ms):
            card = re.search(rf"<h3>Bảng {i}{k}</h3>(.*?)</div>", page, re.S)[1]
            assert (f"{999 if m == NEW else 111}.{i}<" in card) or (m, i) == (OLD, "2")


def test_make_twice_is_refused(run):
    out, index, _ = run
    with pytest.raises(rc.Stop):
        gc.make(out, index, OLD, NEW)


def test_same_grades_are_credited_to_the_right_model(run, tmp_path):
    out, index, key = run
    fs = [_file(tmp_path, key, w, _good_new) for w in ("An", "Binh")]
    assert gc.merge(out, index, fs) == []
    r = gc.score(out, index, fs, None)
    x = r["groups"]["gon"]
    assert x[NEW] == {"dung": 9, "gan": 0, "sai": 3, "khong_bang": 0}
    assert x[OLD] == {"dung": 0, "gan": 3, "sai": 8, "khong_bang": 1}
    assert (x["only_new_usable"], x["only_old_usable"]) == (6, 0) and r["groups"]["day_dac"]["n"] == 4
    assert r["gate"]["passed"] is True and r["agreement"] == {"n_tables": 31, "same": 31, "kappa": 1.0}


@pytest.mark.parametrize("new_ok,old_ok,passed", [(8, 4, True), (7, 0, False), (9, 6, False)])
def test_gate_needs_both_level_and_lead(run, tmp_path, new_ok, old_ok, passed):
    out, index, key = run
    # model cũ: ảnh 2 không có bảng, nên đếm từ ảnh 3; ảnh dày đặc luôn đúng để kiểm chúng không được tính vào cửa
    def g(m, i):
        return "gan" if i > 12 or (i <= new_ok if m == NEW else 3 <= i < 3 + old_ok) else "sai"
    fs = [_file(tmp_path, key, w, g) for w in ("An", "Binh")]
    assert gc.score(out, index, fs, None)["gate"]["passed"] is passed


def test_disagreement_must_be_settled_before_unblinding(run, tmp_path, capsys):
    out, index, key = run
    a = _file(tmp_path, key, "An", _good_new)
    b = _file(tmp_path, key, "Binh", lambda m, i: "sai" if (m, i) == (NEW, 1) else _good_new(m, i))
    capsys.readouterr()
    (k,) = gc.merge(out, index, [a, b])
    page = (out / "cham" / gc.AGREE).read_text(encoding="utf-8")
    assert "qwen" not in (capsys.readouterr().out + page).lower()
    assert page.count('class="card" data-k=') == 1 and f'data-k="{k}"' in page and "An: <b>Đúng</b>" in page
    with pytest.raises(rc.Stop):
        gc.score(out, index, [a, b], None)
    assert not (out / "cham" / "ket_qua.json").exists()
    c = _file(tmp_path, key, "thong nhat", lambda m, i: "gan", sheet=key["sheet"] + "-tn", only={k})
    r = gc.score(out, index, [a, b], c)
    assert r["per_image"][0][NEW] == "gan" and r["agreed_by_discussion"] == [k]


def test_bad_grade_files_are_refused(run, tmp_path):
    out, index, key = run
    a, b = (_file(tmp_path, key, w, _good_new) for w in ("An", "Binh"))
    same = _file(tmp_path, key, "an ", _good_new)
    other = _file(tmp_path, key, "Chi", _good_new, sheet="khac")
    part = _file(tmp_path, key, "Dung", _good_new, only={"1A"})
    odd = _file(tmp_path, key, "Em", lambda m, i: "tot")
    for bad in (same, other, part, odd):
        with pytest.raises(rc.Stop):
            gc.score(out, index, [a, bad], None)
    f = out / NEW / "readings.jsonl"
    f.write_text(f.read_text(encoding="utf-8").replace("999", "998"), encoding="utf-8")
    with pytest.raises(rc.Stop):
        gc.score(out, index, [a, b], None)


def test_kappa_known_value():
    assert gc.kappa(["dung"] * 5 + ["sai"] * 5, ["dung"] * 4 + ["sai"] * 6) == pytest.approx(0.8)
    assert gc.kappa(["sai"] * 3, ["sai"] * 3) is None
