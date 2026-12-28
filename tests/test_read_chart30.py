"""scripts/read_chart30.py: hai model phải nhận cùng đầu vào, chạy tiếp được, và không trộn hai thiết lập."""

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from sciverx.llm import LLMResponse  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "read_chart30", Path(__file__).resolve().parents[1] / "scripts" / "read_chart30.py")
rc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rc)

TABLE = "| x | A |\n|---|---|\n| 1 | 2.5 |"
A, B = "qwen25vl_7b", "qwen3vl_32b"


class Fake:
    def __init__(self, text=TABLE, finish="stop", die_at=None):
        self.text, self.finish, self.die_at, self.seen = text, finish, die_at, []

    def generate(self, reqs):
        if self.die_at is not None and len(self.seen) == self.die_at:
            raise RuntimeError("CUDA out of memory")
        self.seen += reqs
        return [LLMResponse(self.text, self.finish, 10, 5) for _ in reqs]


@pytest.fixture
def ds(tmp_path):
    """Ba ảnh giả; claim_ids có mặt trong file để kiểm nó không tới model."""
    data, out = tmp_path / "chart30", tmp_path / "runs"
    (data / "images").mkdir(parents=True)
    rows = []
    for i, size in enumerate([(300, 300), (900, 700), (250, 240)], 1):
        f = data / "images" / f"{i}.png"
        Image.new("RGBA", size, (0, 0, 0, 0) if i == 3 else (250, 250, 250, 255)).save(f)
        rows.append({"id": i, "image": f"images/{i}.png", "caption": f"Figure {i}: curve", "group": "gon" if i < 3 else "day_dac",
                     "size": list(size), "claim_ids": ["validation-SECRET"], "sha256": rc.sha(f.read_bytes())})
    (data / "data.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    key = rc.sha((data / "data.jsonl").read_bytes())
    return data, out, rc.prepare(data, out, key, 3), key


def test_real_prompt_is_the_locked_one():
    assert rc.sha(rc.CHART_PROMPT) == rc.PROMPT_SHA256


def test_both_models_get_identical_inputs_without_claims(ds):
    _, out, index, _ = ds
    fa, fb = Fake(), Fake()
    rc.read_all(A, index, out, lambda s: fa, {})
    rc.read_all(B, index, out, lambda s: fb, {})
    assert fa.seen == fb.seen and len(fa.seen) == 3
    assert all(r.temperature == 0.0 and r.seed == 0 and r.max_tokens == 3072 and len(r.images) == 1 for r in fa.seen)
    assert "SECRET" not in repr([r.prompt for r in fa.seen]) and "claim_ids" not in json.dumps(index)
    assert "Figure 2" in fa.seen[0].prompt                          # ảnh lớn nhất trước
    res = rc.compare(out, index, A, B)
    assert res["groups"]["tất cả"][A]["ok"] == 3 and res["white_background"] == [3]


def test_both_models_see_transparent_chart_on_white(ds):
    _, out, index, _ = ds
    im = Image.open(out / "inputs" / "03.jpg").convert("L")
    assert min(im.getdata()) > 245 and index["items"][2]["white_background"] is True
    assert [i["white_background"] for i in index["items"][:2]] == [False, False]


def test_inputs_made_before_white_background_are_refused(ds):
    data, out, index, key = ds
    old = {k: v for k, v in index.items() if k != "background_rule"}
    (out / "inputs" / "index.json").write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(rc.Stop):
        rc.prepare(data, out, key, 3)


def test_changed_data_or_image_is_refused(ds):
    data, out, index, key = ds
    with pytest.raises(rc.Stop):
        rc.load_rows(data, "0" * 64, 3)
    (out / "inputs" / "01.jpg").write_bytes(b"x")
    with pytest.raises(rc.Stop):
        rc.prepare(data, out, key, 3)
    (data / "images" / "2.png").write_bytes(b"x")
    with pytest.raises(rc.Stop):
        rc.load_rows(data, key, 3)


def test_crash_then_resume_reads_only_the_rest(ds):
    _, out, index, _ = ds
    with pytest.raises(RuntimeError):
        rc.read_all(A, index, out, lambda s: Fake(die_at=1), {})
    with pytest.raises(rc.Stop):
        rc.load_run(out / A, index)                                  # chưa xong thì không so được
    f = out / A / "readings.jsonl"
    f.write_bytes(f.read_bytes() + b'{"id": 1, "ima')                # máy tắt giữa lúc ghi
    again = Fake()
    rc.read_all(A, index, out, lambda s: again, {})
    assert len(again.seen) == 2
    assert sorted(r["id"] for r in rc.read_done(f)) == [1, 2, 3]
    rc.read_all(A, index, out, lambda s: pytest.fail("đã xong thì không nạp model"), {})


def test_changed_setting_does_not_mix_with_old_run(ds, monkeypatch):
    _, out, index, _ = ds
    rc.read_all(A, index, out, lambda s: Fake(), {})
    monkeypatch.setitem(rc.MODELS[A], "revision", "other")
    with pytest.raises(rc.Stop):
        rc.read_all(A, index, out, lambda s: Fake(), {})


def test_compare_refuses_edited_results_and_unequal_settings(ds, monkeypatch):
    _, out, index, _ = ds
    rc.read_all(A, index, out, lambda s: Fake(), {})
    monkeypatch.setattr(rc, "C1", {"max_chart_tokens": 100, "max_rows": 40})
    rc.read_all(B, index, out, lambda s: Fake(), {})
    with pytest.raises(rc.Stop):
        rc.compare(out, index, A, B)
    f = out / A / "readings.jsonl"
    f.write_text(f.read_text(encoding="utf-8").replace("2.5", "9.9"), encoding="utf-8")
    with pytest.raises(rc.Stop):
        rc.load_run(out / A, index)


def test_truncated_and_missing_tables_are_counted_not_hidden(ds):
    _, out, index, _ = ds
    rc.read_all(A, index, out, lambda s: Fake(finish="length"), {})
    rc.read_all(B, index, out, lambda s: Fake(text="I cannot read it"), {})
    g = rc.compare(out, index, A, B)["groups"]["tất cả"]
    assert g[A]["truncated"] == 3 and g[B]["parse_error"] == 3 and g[A]["ok"] == g[B]["ok"] == 0


def test_abnormal_finish_stops_without_recording(ds):
    _, out, index, _ = ds
    with pytest.raises(rc.Stop):
        rc.read_all(A, index, out, lambda s: Fake(finish="abort"), {})
    assert rc.read_done(out / A / "readings.jsonl") == []
