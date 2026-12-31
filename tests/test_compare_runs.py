import importlib.util
from pathlib import Path

import pytest

from sciverx.config import load_config
from sciverx.schemas import GoldInfo, VerifierOutput, VerifierRequest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("compare_runs", ROOT / "scripts/compare_runs.py")
cr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cr)


def out(cid, pred, **kw):
    d = dict(claim_id=cid, run_id="r", system="P0", evidence_setting="S-oracle", table_condition="IMG", prompt_id="sciver_p1",
             request_hash="h", sample_name="t0", temperature=0.0, seed=0, response="Answer", finish_reason="stop", n_images=1,
             pred_old=pred, pred_new=pred)
    return VerifierOutput(**{**d, **kw})


def req(cid, h):
    return VerifierRequest(claim_id=cid, prompt_id="sciver_p1", text="x", image_sha256=[], request_hash=h)


def test_config_changes_only_the_model_and_its_engine():
    new = load_config(ROOT / "configs/experiments/img_qwen35_9b_t0.yaml")
    old = load_config(ROOT / "configs/experiments/x1_cloud_full_t0.yaml")
    changed = {k for k in {*new["verifier"], *old["verifier"]} if new["verifier"].get(k) != old["verifier"].get(k)}
    assert changed == {"model", "revision", "table_conditions", "chat_template_kwargs", "engine", "log_claims"}
    assert new["verifier"]["chat_template_kwargs"] == {"enable_thinking": False} and len(new["verifier"]["revision"]) == 40
    assert new["verifier"]["sample_names"] == ["t0"] and new["verifier"]["max_tokens"] == 10240
    assert {k: v for k, v in new.items() if k not in ("verifier", "experiment", "compare")} == \
           {k: v for k, v in old.items() if k not in ("verifier", "experiment", "compare")}
    sh = (ROOT / "scripts/run_qwen35.sh").read_text(encoding="utf-8")
    assert f"REV={new['verifier']['revision']}" in sh and f"MODEL={new['verifier']['model']}" in sh


def test_same_requests_reports_changed_and_missing():
    assert cr.same_requests([req("a", "1"), req("b", "2"), req("c", "3")], [req("a", "1"), req("b", "x")]) == ["b", "c"]


@pytest.mark.parametrize("bad, word", [({"response": "<think>x"}, "think"), ({"finish_reason": "length"}, "bị cắt"),
                                       ({"status": "error"}, "lỗi chạy")])
def test_smoke_stops_on_technical_problems(bad, word):
    good = [out(f"c{i}", True) for i in range(19)]
    assert cr.smoke_problems([*good, out("z", True)], 20) == []
    assert word in cr.smoke_problems([*good, out("z", True, **bad)], 20)[0]


def test_smoke_allows_one_unreadable_answer():
    outs = [out(f"c{i}", True) for i in range(18)]
    bad = [out(f"b{i}", None, status="parse_error") for i in range(2)]
    assert cr.smoke_problems([*outs, out("ok", True), bad[0]], 20) == []
    assert "không đọc được" in cr.smoke_problems([*outs, *bad], 20)[0]


def golds(n):
    return {f"c{i}": GoldInfo(claim_id=f"c{i}", label=i % 2 == 0, claim_type="direct", section_ids=[],
                              visual_items=[{"item_id": "t", "item_type": "table", "image_path": "x"}]) for i in range(n)}


def test_report_counts_the_new_model_as_b_and_skips_failed_claims():
    g = golds(60)
    old = [out(c, x.label if i % 3 else not x.label) for i, (c, x) in enumerate(g.items())]
    new = [out(c, x.label) for c, x in g.items()]
    new[1] = out("c1", None, status="error")
    text, ok = cr.report(old, new, g, {c: c for c in g}, {"c0"}, ("cũ", "mới"))
    assert ok and "mới hơn cũ" in text and "| 58 |" in text and "19 / 0" in text
    text, ok = cr.report(new[2:], old[2:], g, {c: c for c in g}, set(), ("cũ", "mới"))
    assert not ok and "chưa kết luận được" in text
