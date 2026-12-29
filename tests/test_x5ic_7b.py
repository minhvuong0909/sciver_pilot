"""X5IC_FIX, X5IC_ROUND, X5IC_FAKE, X5IC_ROUND_FAKE: verifier tự làm mọi bước, không dùng model khác."""

import argparse
import io
from pathlib import Path

import pytest
from PIL import Image

from sciverx import cli
from sciverx.chart_assist import NOTES_LABEL
from sciverx.chart_readings import ReadingsError
from sciverx.config import load_config
from sciverx.evaluation.gold_access import load_gold
from sciverx.evaluation.verdict_report import build_report
from sciverx.llm import LLMResponse, ScriptedLLM
from sciverx.m1_prepare import work_dir
from sciverx.m1_prepare.units import whitespace_counter as wc
from sciverx.oracle_assist import COMPUTED_LABEL, ROUND_PREFIX, _half_unit, _pair_lines
from sciverx.schemas import GoldInfo, NumericCheck, Operand, VerifierRequest
from sciverx.utils.io import read_jsonl
from sciverx.verifier.run_vllm import preprocess_image

from test_c1 import _cfg
from test_x5_oracle_assist import _assist, _responder


def _setup(root, tmp_path, second):
    cfg = _cfg(root, tmp_path, "S-oracle", ["IMG", "X5IC", "X5IC_FIX", "X5IC_ROUND", "X5IC_FAKE", "X5IC_ROUND_FAKE"])
    cfg["verifier"]["reuse_identical"] = {"X5IC": "IMG", "X5IC_FIX": ["X5IC", "IMG"],
                                          "X5IC_ROUND": ["X5IC_FIX", "X5IC", "IMG"], "X5IC_FAKE": ["X5IC", "IMG"],
                                          "X5IC_ROUND_FAKE": ["X5IC_ROUND", "X5IC_FIX", "X5IC", "IMG"]}
    cfg["x5"], cfg["c1"] = {"calculator": True, "max_retries": 1}, {"max_chart_tokens": 1536}
    cfg["x5ic_fix"] = {"max_chart_tokens": 3072}
    for p in (root / "images").glob("*.png"):
        Image.new("RGB", (300, 300), (200, 200, 200)).save(p)
    Image.new("RGBA", (300, 300), (0, 0, 0, 0)).save(root / "images/2409.00001v1_figure_1.png")
    Image.new("RGB", (300, 300), second).save(root / "images/2409.00002v2_figure_1.png")
    return cfg


class LLM(ScriptedLLM):
    def __init__(self):
        super().__init__(responder=_responder)
        self.reads, self.verify = [], 0

    def generate(self, reqs):
        out = []
        for r in reqs:
            if not r.prompt.startswith("Read the chart"):
                self.verify += 1
                out += super().generate([r])
                continue
            s = round(Image.open(io.BytesIO(r.images[0])).convert("L").getpixel((9, 9)), -1)
            self.reads.append((s, r.max_tokens))
            cut = s == 90 and r.max_tokens == 1536
            out.append(LLMResponse(text=f"| Step | S{s} |\n|---|---|\n| 1 | {s}.5 |",
                                   finish_reason="length" if cut else "stop"))
        return out


def _run(cfg, llm):
    assert cli.resolve_stage("verify")(cfg, argparse.Namespace(), llm=llm, count=wc, load_image=preprocess_image) == 0
    return next(Path(cfg["paths"]["outputs"]).iterdir())


def _reqs(d, c):
    return {r.claim_id: r for r in read_jsonl(d / c / "verifier_requests.jsonl", VerifierRequest)}


def test_same_reader_white_background_and_swapped_tables(mini_sciver, tmp_path):
    cfg, llm = _setup(mini_sciver, tmp_path, (160, 160, 160)), LLM()
    d = _run(cfg, llm)
    assert sorted(llm.reads) == [(0, 1536), (160, 1536), (260, 3072)]      # FIX chỉ đọc lại ảnh nền đen; FAKE không đọc
    img, x, fix, rnd, fake, rfake = (_reqs(d, c) for c in ("IMG", "X5IC", "X5IC_FIX", "X5IC_ROUND", "X5IC_FAKE",
                                                           "X5IC_ROUND_FAKE"))
    n = 0
    for c in img:
        assert all(r[c].text.endswith(img[c].text) for r in (x, fix, rnd, fake, rfake))   # prompt gốc không đổi một chữ
        if fix[c].text == img[c].text:
            assert rnd[c].text == img[c].text                                    # không có ghi chú thì không có lời dặn
        else:
            assert rnd[c].text.startswith(ROUND_PREFIX)
            if COMPUTED_LABEL not in fix[c].text:
                assert rnd[c].text == ROUND_PREFIX + "\n\n" + fix[c].text        # cùng ô, cùng bảng biểu đồ
        assert len({tuple(r[c].image_sha256) for r in (img, x, fix, rnd, fake, rfake)}) == 1   # ảnh cho verifier không đổi
        if NOTES_LABEL in x[c].text:
            n += 1
            assert ("S0 |" in x[c].text) == ("S160" in fake[c].text) == ("S260" in fix[c].text)
            swap = {"S260": "S160", "260.5": "160.5"} if "S260" in rnd[c].text else {"S160": "S260", "160.5": "260.5"}
            want = rnd[c].text
            for a, b in swap.items():
                want = want.replace(a, b)
            assert rfake[c].text == want != rnd[c].text                          # chỉ khác bảng biểu đồ, là bảng của FIX
        else:
            assert x[c].text == fix[c].text == fake[c].text and rfake[c].text == rnd[c].text
    assert n >= 2
    before = (len(llm.reads), llm.verify)
    _run(cfg, llm)
    assert (len(llm.reads), llm.verify) == before                              # chạy lại không gọi model
    rep = build_report(d, load_gold(work_dir(cfg) / "gold.jsonl"), None)["compare"]
    for k in ("X5IC_vs_IMG", "X5IC_vs_X5IC_FAKE", "X5IC_FIX_vs_X5IC", "X5IC_ROUND_vs_X5IC_FIX", "X5IC_ROUND_vs_IMG",
              "X5IC_ROUND_vs_X5IC_ROUND_FAKE"):
        assert rep[f"{k}/pred_new/has_chart"]["t0"]["n"] >= 1


def test_truncated_chart_is_reread_with_more_tokens(mini_sciver, tmp_path):
    cfg, llm = _setup(mini_sciver, tmp_path, (90, 90, 90)), LLM()
    cfg["verifier"]["table_conditions"] = ["IMG", "X5IC", "X5IC_FIX"]
    _run(cfg, llm)
    assert sorted(llm.reads) == [(0, 1536), (90, 1536), (90, 3072), (260, 3072)]


def test_round_fake_needs_the_fixed_tables(mini_sciver, tmp_path):
    cfg = _setup(mini_sciver, tmp_path, (160, 160, 160))
    cfg["verifier"]["table_conditions"] = ["IMG", "X5IC", "X5IC_ROUND_FAKE"]
    with pytest.raises(ReadingsError, match="X5IC_FIX chưa đọc 1 ảnh"):      # không lặng lẽ tráo bảng đọc từ nền đen
        _run(cfg, LLM())


@pytest.mark.parametrize("cond", ["X5IC_FIX", "X5IC_ROUND", "X5IC_FAKE", "X5IC_ROUND_FAKE"])
def test_needs_x5ic_first(mini_sciver, tmp_path, cond):
    cfg = _setup(mini_sciver, tmp_path, (160, 160, 160))
    cfg["verifier"]["table_conditions"] = ["IMG", cond]
    with pytest.raises(FileNotFoundError):
        _run(cfg, LLM())


def test_config_keeps_reported_x5ic():
    d = Path(__file__).resolve().parents[1] / "configs/experiments"
    new, old = load_config(d / "x5ic_7b_t0.yaml"), load_config(d / "final_cloud_t0.yaml")
    assert new["c1"] == {"notes_version": 1, **old["c1"]} and new["x5"] == old["x5"]
    assert new["verifier"]["model"] == "Qwen/Qwen2.5-VL-7B-Instruct"
    assert {"IMG", *new["verifier"]["reuse_identical"]} == set(new["verifier"]["table_conditions"])
    assert "X5IC_ROUND_FAKE" in new["verifier"]["table_conditions"] and new["eval"]["reference"] == "IMG"


def _op(text, value=None):
    return Operand(source="evidence_cell", ref=None, value_text=text, value=value or text.rstrip("%"))


def _pair(hi, lo, relation="percentage_point_diff", ranges=True):
    c = NumericCheck(check_id="c", relation=relation, claim_operands=[], evidence_operands=[_op(lo), _op(hi)],
                     comparison_set_status="not_applicable", qualifier="none", decided_by="rule")
    return _pair_lines(c, ranges)


def test_rounding_range_covers_the_last_digit_only():
    assert _pair("0.91", "0.55")[0] == "- 0.91 (0.91) - 0.55 (0.55) = 0.36 (0.35 to 0.37, inputs are rounded)"
    assert _pair("3.00", "2.00", "ratio_multiple")[1] == "- 3.00 / 2.00 = 1.5 (1.49 to 1.51, inputs are rounded)"
    assert _pair("92.4", "90.9")[1] == "- (92.4 - 90.9) / 90.9 * 100 = 1.65 (1.53 to 1.77, inputs are rounded)"


def test_no_range_for_counts_and_unusual_cells():
    assert [_half_unit(_op(t, "1")) for t in ("12", "1,234", "1.2M", "10^{-3}", "Gemini-1.5")] == [None] * 5
    assert str(_half_unit(_op("85.2 ± 0.3", "85.2"))) == "0.05"
    assert _pair("12", "10") == _pair("12", "10", ranges=False)            # giữ đúng dòng của X5IC


def test_x5ic_notes_are_unchanged_and_round_notes_keep_the_same_cells():
    r = _assist("Ours outperforms BERT by 1.7 F1 points on SQuAD.", ["r1c1", "r2c1"])
    assert r.notes.endswith("(90.9) = 1.5") and r.notes_round == r.notes + " (1.4 to 1.6, inputs are rounded)"
    assert "1.7" not in r.notes_round and "outperforms" not in r.notes_round


def test_d_prime_separates_better_judgement_from_leniency():
    from sciverx.evaluation.verdict_report import d_prime
    golds = {f"validation-{i}": GoldInfo(claim_id=f"validation-{i}", label=i < 100, claim_type="direct", section_ids=[],
                                         visual_items=[]) for i in range(200)}
    ids = list(golds)

    def pred(yes_true, yes_false):
        return {c: (i < yes_true if i < 100 else i - 100 < yes_false) for i, c in enumerate(ids)}
    base, lenient, better = (d_prime(pred(*p), ids, golds) for p in ((69, 31), (84, 50), (84, 31)))
    assert abs(base - lenient) < 0.05 and better > base + 0.4
    assert d_prime(pred(69, 31), ids[:100], golds) is None
