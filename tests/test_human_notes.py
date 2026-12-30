"""Note đúng (C1_HUMAN): chọn hình theo luật cố định, phiếu không lộ claim, hai người khác nhau, và pipeline chỉ đổi số trong note."""

import argparse
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import human_notes as hn  # noqa: E402

from sciverx.config import load_config
from sciverx.llm import ScriptedLLM
from sciverx.schemas import VerifierRequest
from sciverx.utils.io import read_jsonl
from sciverx.verifier import stage
from test_c1 import _cfg, _chart_images

Image = pytest.importorskip("PIL.Image")
CHART = "images/2409.00001v1_figure_1.png"
ROWS = [["Epoch", "Acc"], ["1", "70|5"], ["2", "81"]]


def _real_images(root):
    _chart_images(root)
    for p in (root / "images").iterdir():
        Image.new("RGB", (300, 300), (255, 255, 255)).save(p, format="PNG")


@pytest.fixture
def made(mini_sciver, tmp_path):
    _real_images(mini_sciver)
    out = tmp_path / "hn"
    hn.make(mini_sciver, out, None)
    return out, hn.load_index(out)


def _save(path, mode, who, sheet, items, part=1):
    path.write_text(json.dumps({"sheet": sheet, "mode": mode, "part": part, "who": who, "items": items}), encoding="utf-8")
    return path


def _pair(out, index, tmp_path, checker="Bình", fixed=ROWS):
    (it,) = index["items"]
    w = _save(tmp_path / "ghi.json", "write", "An", hn.sheet_id("write", 1, index), {it["id"]: {"rows": ROWS}})
    c = _save(tmp_path / "kiem.json", "check", checker, hn.sheet_id("check", 1, index, {it["id"]: ROWS}),
              {it["id"]: {"rows": fixed}})
    return w, c


def test_pick_is_fixed_and_ignores_labels(mini_sciver):
    q = json.loads((mini_sciver / "valset.json").read_text(encoding="utf-8"))
    a = hn.pick(q)
    assert [r["image_path"] for r in a] == [CHART]                      # bảng và claim hai bằng chứng không vào
    for r in q:
        r["label"], r["claim"] = not r["label"], "khác"
    assert hn.pick(list(reversed(q))) == a


def test_sheet_never_shows_claim_or_path(made, mini_sciver):
    out, _ = made
    page = (out / "ghi_phan1.html").read_text(encoding="utf-8")
    for q in json.loads((mini_sciver / "valset.json").read_text(encoding="utf-8")):
        assert q["claim"] not in page
    assert "validation-" not in page and "figure_1.png" not in page and "__DATA__" not in page


def test_finish_uses_the_checked_table(made, tmp_path):
    out, index = made
    dest = tmp_path / "t.jsonl"
    info = hn.finish(out, list(_pair(out, index, tmp_path, fixed=[["Epoch", "Acc"], ["1", "70.5"], ["2", "81"]])), dest)
    (r,) = read_jsonl(dest)
    assert r["image_path"] == CHART and r["cells_changed_by_checker"] == 1 and "| 1 | 70.5 |" in r["table"]
    assert info["tables"] == info["changed_by_checker"] == 1 and "An" not in dest.read_text(encoding="utf-8")


def test_finish_rejects_same_person_stale_check_and_missing_pair(made, tmp_path):
    out, index = made
    with pytest.raises(SystemExit, match="phải khác"):
        hn.finish(out, list(_pair(out, index, tmp_path, checker=" an ")), tmp_path / "t.jsonl")
    w, c = _pair(out, index, tmp_path)
    with pytest.raises(SystemExit, match="cả file ghi và file kiểm"):
        hn.finish(out, [w], tmp_path / "t.jsonl")
    d = json.loads(w.read_text(encoding="utf-8"))
    d["items"]["1-01"]["rows"][1][1] = "99"                             # người ghi sửa sau khi đã kiểm
    w.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(SystemExit, match="không ứng"):
        hn.finish(out, [w, c], tmp_path / "t.jsonl")


@pytest.mark.parametrize("rows", [[["a", "b"]], [["a", "b"], ["x", "?"]], [["a"], ["1"]], [["a", "b"]] + [["1", "2"]] * 41])
def test_bad_tables_are_rejected(rows):
    with pytest.raises(ValueError):
        hn.to_table(rows)


@pytest.fixture
def run(mini_sciver, tmp_path):
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["IMG", "C1", "C1_HUMAN"])
    _real_images(mini_sciver)
    cfg["verifier"]["samples"] = [{"name": "t0", "temperature": 0.0, "seed": 0}]
    cfg["verifier"]["reuse_identical"] = {"C1": "IMG", "C1_HUMAN": ["C1", "IMG"]}
    cfg["selection"]["human_tables_only"] = True
    f = tmp_path / "tables.jsonl"
    f.write_text(json.dumps({"image_path": CHART, "table": hn.to_table(ROWS)}) + "\n", encoding="utf-8")
    cfg["c1_human"] = {"tables_file": str(f), "min_claims": 1}

    def go():
        args = argparse.Namespace(stage="verify", conditions=None, dry_run=False)
        llm = ScriptedLLM(responder=lambda r: "| Epoch | Acc |\n|---|---|\n| 1 | 11 |" if "Markdown table" in r.prompt
                          else "Therefore, the final answer is: Yes.")
        assert stage.run_verify(cfg, args, llm=llm, count=lambda s: len(s.split())) == 0
        (d,) = Path(cfg["paths"]["outputs"]).iterdir()
        return {c: {r.claim_id: r for r in read_jsonl(d / c / "verifier_requests.jsonl", VerifierRequest)}
                for c in ("IMG", "C1", "C1_HUMAN")}
    return cfg, f, go


def test_pipeline_changes_only_the_numbers(run):
    _, _, go = run
    r = go()
    assert len(r["IMG"]) == 1 and set(r["IMG"]) == set(r["C1"]) == set(r["C1_HUMAN"])     # chỉ claim có bảng do người ghi
    for c, img in r["IMG"].items():
        model, human = r["C1"][c], r["C1_HUMAN"][c]
        assert human.text.endswith(img.text) and human.image_sha256 == img.image_sha256 and human.prompt_id == img.prompt_id
        assert human.text == model.text.replace("| 1 | 11 |", "| 1 | 70/5 |\n| 2 | 81 |")


def test_pipeline_stops_without_enough_or_valid_tables(run):
    cfg, f, go = run
    cfg["c1_human"]["min_claims"] = 2
    with pytest.raises(ValueError, match="ít nhất 2"):
        go()
    f.write_text(json.dumps({"image_path": CHART, "table": "| a |\n| 1 |"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hỏng"):
        go()
    f.unlink()
    with pytest.raises(FileNotFoundError, match="finish"):
        go()


def test_config():
    c = load_config("configs/experiments/human_notes_t0.yaml")
    v = c["verifier"]
    assert v["table_conditions"] == ["IMG", "C1", "C1_HUMAN"] and v["sample_names"] == ["t0"]
    assert c["selection"]["human_tables_only"] and c["eval"]["reference"] == "IMG" and c["c1_human"]["min_claims"] == 100
    x = load_config("configs/experiments/x5ic_7b_t0.yaml")
    assert c["c1"] == x["c1"]                                            # C1 đọc biểu đồ đúng như X5IC đã báo cáo
