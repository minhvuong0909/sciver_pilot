"""X5IC_NEW (số liệu biểu đồ do model khác đọc) và X5IC_FAKE (bảng của biểu đồ khác)."""

import argparse
import json
import sys
from pathlib import Path

import pytest

from sciverx import chart_readings as cr
from sciverx import cli
from sciverx.chart_assist import NOTES_LABEL
from sciverx.llm import ScriptedLLM
from sciverx.m1_prepare.units import whitespace_counter as wc
from sciverx.oracle_assist import CELLS_LABEL
from sciverx.schemas import VerifierOutput, VerifierRequest
from sciverx.utils.io import read_jsonl
from test_c1 import CHART_ANSWER, _cfg
from test_x5_oracle_assist import _responder as x5_responder

pytest.importorskip("PIL")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import read_charts  # noqa: E402

READER = "Qwen/Other-32B@abc"


def _rec(path, table="| x | A |\n|---|---|\n| 1 | 5.5 |", status="ok", reader=READER, prompt=1):
    return {"image_path": path, "status": status, "table": table if status == "ok" else "", "reader": reader,
            "chart_prompt": prompt}


def _write(path, recs):
    path.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return path


def test_swap_uses_other_paper_similar_size_and_is_repeatable():
    def tab(n, v):
        return "| x | A |\n|---|---|\n" + "\n".join(f"| {i} | {v}.{i} |" for i in range(n))
    recs = {f"{p}{k}": _rec(f"{p}{k}", tab(3 if k % 2 else 20, 10 + 10 * i + k))
            for i, p in enumerate("abcdef") for k in range(4)}
    recs["c9"] = _rec("c9", status="truncated")
    paper = {k: k[0] for k in recs}
    s = cr.swap_tables(recs, paper)
    assert s == cr.swap_tables(recs, paper) and set(s) == set(recs) - {"c9"}      # ảnh đọc hỏng không nhận gì
    assert sorted(s.values()) == sorted(s)                                        # mỗi bảng cho mượn đúng một lần
    assert all(paper[k] != paper[d] and recs[k]["table"] != recs[d]["table"] for k, d in s.items())
    assert all(len(recs[k]["table"]) == len(recs[d]["table"]) for k, d in s.items())


def test_swap_needs_another_paper():
    with pytest.raises(cr.ReadingsError):
        cr.swap_tables({"a1": _rec("a1"), "a2": _rec("a2", "| y | B |\n|---|---|\n| 2 | 1 |")}, {"a1": "a", "a2": "a"})


@pytest.mark.parametrize("recs", [
    [_rec("a")],                                             # thiếu ảnh b
    [_rec("a"), _rec("b", reader="Other/Model@1")],          # trộn hai model
    [_rec("a"), _rec("b", reader=None)],                     # không rõ model
    [_rec("a"), _rec("b", prompt=2)],                        # prompt khác
    [_rec("a"), _rec("b"), _rec("b")],                       # trùng ảnh
    [_rec("a", reader="V/7B@1"), _rec("b", reader="V/7B@1")],  # chính verifier đọc
])
def test_bad_readings_files_are_refused(tmp_path, recs):
    with pytest.raises(cr.ReadingsError):
        cr.load_readings(_write(tmp_path / "r.jsonl", recs), ["a", "b"], "V/7B")


def _run(cfg, llm):
    assert cli.resolve_stage("verify")(cfg, argparse.Namespace(), llm=llm, count=wc, load_image=lambda p: b"") == 0
    return next(Path(cfg["paths"]["outputs"]).iterdir())


@pytest.fixture
def full(mini_sciver, tmp_path):
    conds = ["IMG", "X5IC", "X5IC_NEW", "X5IC_FAKE"]
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", conds)
    cfg["verifier"]["reuse_identical"] = {"X5IC": "IMG", "X5IC_NEW": ["X5IC", "IMG"],
                                          "X5IC_FAKE": ["X5IC_NEW", "X5IC", "IMG"]}
    cfg["x5"], cfg["c1"] = {"calculator": True, "max_retries": 1}, {"notes_version": 2}
    items = read_charts.list_charts(cfg)
    assert len({it["paper_id"] for it in items}) >= 2
    recs = [_rec(it["image_path"], f"| Step | NEW{k} |\n|---|---|\n| 1 | {k}7.25 |") for k, it in enumerate(items)]
    f = _write(tmp_path / "new.jsonl", recs)
    cfg["chart_readings"] = {"file": str(f)}
    llm = ScriptedLLM(responder=lambda r: CHART_ANSWER if r.prompt.startswith("Read the chart") else x5_responder(r))
    return cfg, llm, f, recs


def _reqs(run_dir, cond):
    return {r.claim_id: r for r in read_jsonl(run_dir / cond / "verifier_requests.jsonl", VerifierRequest)}


def test_only_the_chart_block_differs_between_the_three_conditions(full):
    cfg, llm, _, recs = full
    run_dir = _run(cfg, llm)
    img, old, new, fake = (_reqs(run_dir, c) for c in ("IMG", "X5IC", "X5IC_NEW", "X5IC_FAKE"))
    n_chart = 0
    for cid, base in img.items():
        parts = []
        for r in (old[cid], new[cid], fake[cid]):
            assert r.prompt_id == base.prompt_id and r.image_sha256 == base.image_sha256 and r.text.endswith(base.text)
            head = r.text[:-len(base.text)]
            parts.append((head.split(NOTES_LABEL)[0].strip(), NOTES_LABEL in head))
        assert len(set(parts)) == 1                                  # cùng ghi chú bảng, cùng có hay không có số liệu
        if parts[0][1]:
            n_chart += 1
            assert len({old[cid].text, new[cid].text, fake[cid].text}) == 3
            assert "NEW" in new[cid].text and "NEW" in fake[cid].text and "81.0" not in new[cid].text
    assert n_chart and any(CELLS_LABEL in r.text for r in new.values())
    # verifier chỉ đọc biểu đồ cho X5IC; bảng của model mới không bị đọc lại
    assert sum(q.prompt.startswith("Read the chart") for q in llm.requests) == len(recs)
    # claim không có biểu đồ: chép câu trả lời, không sinh lại
    for cond in ("X5IC_NEW", "X5IC_FAKE"):
        for o in read_jsonl(run_dir / cond / "verifier_outputs.jsonl", VerifierOutput):
            assert bool(o.reused_from) == (NOTES_LABEL not in new[o.claim_id].text)


def test_failed_reading_gives_no_note_and_is_not_reread(full):
    cfg, llm, f, recs = full
    recs[0] = _rec(recs[0]["image_path"], status="truncated")
    # chỉ còn một bảng thì không làm được ghi chú giả: kiểm riêng X5IC_NEW
    cfg["verifier"]["table_conditions"] = ["IMG", "X5IC", "X5IC_NEW"]
    _write(f, recs)
    run_dir = _run(cfg, llm)
    img, new = _reqs(run_dir, "IMG"), _reqs(run_dir, "X5IC_NEW")
    outs = {o.claim_id: o for o in read_jsonl(run_dir / "X5IC_NEW" / "verifier_outputs.jsonl", VerifierOutput)}
    empty = [c for c in img if new[c].text == img[c].text]
    assert empty and all(outs[c].reused_from == "IMG" for c in empty if NOTES_LABEL in _reqs(run_dir, "X5IC")[c].text)
    assert sum(q.prompt.startswith("Read the chart") for q in llm.requests) == len(recs)


def test_changed_readings_file_stops_a_resumed_run(full):
    cfg, llm, f, recs = full
    _run(cfg, llm)
    n = len(llm.requests)
    _run(cfg, llm)
    assert len(llm.requests) == n                                    # chạy lại: không sinh gì thêm
    recs[0]["table"] = recs[0]["table"].replace("7.25", "9.99")
    _write(f, recs)
    with pytest.raises(cr.ReadingsError):
        _run(cfg, llm)


def test_read_all_resumes_and_refuses_another_model(full, tmp_path):
    cfg, _, _, recs = full
    items, out = read_charts.list_charts(cfg), tmp_path / "read.jsonl"
    seen = []

    def client():
        return ScriptedLLM(responder=lambda r: seen.append(r.prompt) or CHART_ANSWER)
    read_charts.read_all(items[:1], out, READER, {"chunk_size": 1}, client, lambda p: b"")
    read_charts.read_all(items, out, READER, {"chunk_size": 1}, client, lambda p: b"")
    assert len(seen) == len(items) == len(read_jsonl(out))
    assert cr.load_readings(out, [it["image_path"] for it in items], "V/7B")
    claims = read_jsonl(Path(cfg["paths"]["work"]) / "claims_input.jsonl") if (
        Path(cfg["paths"]["work"]) / "claims_input.jsonl").exists() else []
    assert all(c["text"] not in p for c in claims for p in seen)
    with pytest.raises(SystemExit):
        read_charts.read_all(items, out, "Another/Model@1", {}, client, lambda p: b"")


def test_main_gives_the_new_reader_white_background(full, tmp_path, monkeypatch):
    import io
    from PIL import Image
    cfg, _, _, _ = full
    items = read_charts.list_charts(cfg)
    for k, it in enumerate(items):      # ảnh đầu trong suốt với màu ẩn đen, các ảnh khác xám đục
        Image.new("RGBA", (300, 300), (0, 0, 0, 0) if k == 0 else (90, 90, 90, 255)).save(it["path"])
    cfg["c1"].update(max_chart_tokens=1536, max_rows=40)
    cfg["chart_readings"] = {"file": str(tmp_path / "white.jsonl"), "max_chart_tokens": 3072}
    seen, limits = [], set()

    def responder(r):
        limits.add(r.max_tokens)
        seen.append(Image.open(io.BytesIO(r.images[0])).convert("L").getpixel((9, 9)))
        return CHART_ANSWER
    monkeypatch.setattr(read_charts, "load_config", lambda p: cfg)
    monkeypatch.setattr(read_charts.rc, "preflight", lambda m: {})
    monkeypatch.setattr(read_charts.rc, "make_vllm", lambda s: ScriptedLLM(responder=responder))
    assert read_charts.main(["--config", "x", "--model", "qwen3vl_32b", "--gpu-ok"]) == 0
    got = sorted(seen)
    assert len(got) == len(items) >= 2 and got[-1] > 245 and all(85 < g < 95 for g in got[:-1])
    assert all(r["reader"].endswith("+white") for r in read_jsonl(tmp_path / "white.jsonl"))
    assert limits == {3072}                                  # không phải 1536 của verifier
    cfg["chart_readings"].pop("max_chart_tokens")            # khác lượt thử 30 ảnh → dừng
    with pytest.raises(read_charts.rc.Stop):
        read_charts.main(["--config", "x", "--model", "qwen3vl_32b", "--gpu-ok"])


def test_real_config_keeps_x5ic_as_reported():
    from sciverx.config import load_config
    d = Path(__file__).resolve().parents[1] / "configs" / "experiments"
    new, old = load_config(d / "x5ic_reader_t0.yaml"), load_config(d / "final_cloud_t0.yaml")
    assert {"notes_version": 1, **old["c1"]} == new["c1"] and new["x5"] == old["x5"]
    own = {"table_conditions", "reuse_identical"}
    assert {k: v for k, v in new["verifier"].items() if k not in own} == {
        k: v for k, v in old["verifier"].items() if k not in own}
    assert new["chart_readings"]["max_chart_tokens"] == read_charts.rc.C1["max_chart_tokens"]


def test_report_compares_new_with_old_and_fake_on_chart_claims(full):
    from sciverx.evaluation.gold_access import load_gold
    from sciverx.evaluation.verdict_report import build_report
    from sciverx.m1_prepare import work_dir
    cfg, llm, _, _ = full
    rep = build_report(_run(cfg, llm), load_gold(work_dir(cfg) / "gold.jsonl"), None)["compare"]
    for ref in ("X5IC", "IMG", "X5IC_FAKE"):                 # ba cặp trong tiêu chí của x5ic_reader_t0.yaml
        assert rep[f"X5IC_NEW_vs_{ref}/pred_new/has_chart"]["t0"]["n"] >= 1
    assert "X5IC_FAKE_vs_IMG/pred_new" in rep
