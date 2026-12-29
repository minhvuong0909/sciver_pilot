"""IMG_NOCTX (ô Context để trống) và hiệu chỉnh lệch yes không dùng nhãn (calibration.py)."""

import argparse
import math
from pathlib import Path

import pytest

from sciverx.config import load_config
from sciverx.llm import ScriptedLLM
from sciverx.schemas import VerifierOutput, VerifierRequest
from sciverx.utils.io import read_jsonl
from sciverx.verifier import stage
from sciverx.verifier.calibration import FLOOR, answer_logprobs, batch_calibrate, bpe_to_text
from test_c1 import _cfg


def test_answer_logprobs_reads_final_answer_token():
    toks = ["The", " claim", " says", " yes", " but", ".", " Therefore", ",", " the", " final", " answer", " is",
            ":", " Answer", ":", " No", "."]
    tops = [{} for _ in toks]
    tops[3] = {" yes": -0.01}                              # chữ "yes" trong lập luận: không phải kết luận
    tops[15] = {" No": math.log(0.7), " Yes": math.log(0.2), " no": math.log(0.05), "No": math.log(0.01)}
    a = answer_logprobs(toks, tops)
    assert a["pos"] == 15
    assert a["no"] == pytest.approx(math.log(0.76)) and a["yes"] == pytest.approx(math.log(0.2))


def test_answer_logprobs_missing_label_and_unparseable():
    toks = ["final", " answer", " is", ":", " **", "Yes", "**"]
    tops = [{} for _ in toks]
    tops[5] = {"Yes": -0.001}
    a = answer_logprobs(toks, tops)
    assert a["pos"] == 5 and a["no"] == FLOOR
    assert answer_logprobs(["I", " am", " unsure"], [{}, {}, {}]) is None


def _out(cid, pid, yes, no, pred, status="ok"):
    return VerifierOutput(claim_id=cid, run_id="r", system="P0", evidence_setting="S-oracle", table_condition="IMG",
                          prompt_id=pid, request_hash="h", sample_name="t0", temperature=0.0, seed=0, response="x",
                          finish_reason="stop", n_images=1, pred_old=pred, pred_new=pred, status=status,
                          answer_logprobs=None if yes is None else {"yes": yes, "no": no, "pos": 1})


def test_batch_calibrate_removes_mean_bias_per_prompt_without_labels():
    outs = [_out("a", "p1", 0.0, -6.0, True), _out("b", "p1", 0.0, -2.0, True),    # s = 6, 2 → b = 4
            _out("c", "p1", -1.0, 0.0, False),                                     # s = −1 → b = (6+2−1)/3
            _out("d", "p2", -3.0, 0.0, False), _out("e", "p2", 0.0, -1.0, True),   # p2: s = −3, 1 → b = −1
            _out("f", "p2", None, None, True), _out("g", "p1", 0.0, -9.0, None, "parse_error")]
    new, info = batch_calibrate(outs)
    p = {o.claim_id: o.pred_new for o in new}
    assert info["bias_by_prompt"] == {"p1": pytest.approx(7 / 3, abs=1e-3), "p2": -1.0}
    assert p == {"a": True, "b": False, "c": False, "d": False, "e": True, "f": True, "g": None}
    assert info["yes_to_no"] == 1 and info["no_to_yes"] == 0 and info["n_scored"] == 5
    assert [o.pred_old for o in new] == [o.pred_old for o in outs]          # chỉ đổi pred_new


@pytest.fixture
def cfg(mini_sciver, tmp_path):
    c = _cfg(mini_sciver, tmp_path, "S-oracle", ["IMG", "IMG_NOCTX"])
    c["verifier"]["samples"] = [{"name": "t0", "temperature": 0.0, "seed": 0}]
    c["verifier"]["reuse_identical"] = {"IMG_NOCTX": "IMG"}
    Image = pytest.importorskip("PIL.Image")
    for p in (mini_sciver / "images").iterdir():
        Image.new("RGB", (300, 300), (255, 255, 255)).save(p, format="PNG")
    return c


def test_noctx_empties_only_context(cfg):
    calls = []

    def answer(req):
        calls.append(req)
        return "Therefore, the final answer is: Yes."
    args = argparse.Namespace(stage="verify", conditions=None, dry_run=False)
    assert stage.run_verify(cfg, args, llm=ScriptedLLM(responder=answer), count=lambda s: len(s.split())) == 0
    (run_dir,) = Path(cfg["paths"]["outputs"]).iterdir()
    req = {c: {r.claim_id: r for r in read_jsonl(run_dir / c / "verifier_requests.jsonl", VerifierRequest)}
           for c in ("IMG", "IMG_NOCTX")}
    img, nox = req["IMG"], req["IMG_NOCTX"]
    assert set(img) == set(nox) and len(img) > 1
    for c in img:
        a, b = img[c].text, nox[c].text
        assert img[c].prompt_id == nox[c].prompt_id
        assert a.split("\nContext:")[0] == b.split("\nContext:")[0]                  # cùng claim
        assert a.split("\nContext:")[1].split("\n", 1)[0] != "" or a == b
        assert "\nContext: \n" in b
        tail = lambda t: t.split("Caption", 1)[1]                                      # noqa: E731
        assert tail(a) == tail(b)                                                       # cùng caption và phần sau
    assert any(img[c].request_hash != nox[c].request_hash for c in img)


def test_config():
    c = load_config("configs/experiments/img_noctx_calib_t0.yaml")
    v = c["verifier"]
    assert v["table_conditions"] == ["IMG", "IMG_NOCTX"] and v["answer_logprobs"] == 20
    assert c["eval"]["calibrate"] == ["IMG", "IMG_NOCTX"] and c["eval"]["reference"] == "IMG"
    assert not c["selection"].get("black_background_only") and str(c["paths"]["work"]).endswith("processed_full")
    assert c["eval"]["exclude_claims_file"].endswith("x1_cloud_full_t0_exclude.txt") and v["sample_names"] == ["t0"]


def test_report_adds_calibrated_rows(tmp_path):
    from sciverx.evaluation.verdict_report import build_report, to_markdown
    from sciverx.schemas import GoldInfo
    from sciverx.utils.io import write_jsonl
    golds, outs = {}, {"IMG": [], "IMG_NOCTX": []}
    for i in range(40):
        cid, lab = f"c{i}", i % 2 == 0
        golds[cid] = GoldInfo(claim_id=cid, label=lab, claim_type="direct", section_ids=["1"],
                              visual_items=[{"item_id": "t", "item_type": "table", "image_path": "x"}])
        s = (2.0 if lab else 1.0) + (i % 5) * 0.1        # model nói yes với mọi claim; Entailed điểm cao hơn
        for cond in outs:
            o = _out(cid, "sciver_p1", 0.0, -s, True)
            outs[cond].append(o.model_copy(update={"table_condition": cond}))
    for cond, os_ in outs.items():
        write_jsonl(tmp_path / cond / "verifier_outputs.jsonl", os_)
    rep = build_report(tmp_path, golds, {c: c for c in golds}, n_boot=50, calibrate=["IMG", "IMG_NOCTX"])
    assert rep["conditions"]["IMG"]["pred_new"]["samples"]["t0"]["accuracy"] == pytest.approx(0.5)
    assert rep["conditions"]["IMG_CAL"]["pred_new"]["samples"]["t0"]["accuracy"] > 0.9
    for key in ("IMG_CAL_vs_IMG/pred_new", "IMG_NOCTX_CAL_vs_IMG_NOCTX/pred_new", "IMG_NOCTX_CAL_vs_IMG/pred_new",
                "IMG_CAL_vs_IMG/pred_new/label=Refuted"):
        assert key in rep["compare"]
    assert "Hiệu chỉnh lệch yes `IMG/t0`" in to_markdown(rep)


def test_bpe_to_text_decodes_raw_vllm_tokens():
    # vLLM 0.9.0.1 trả decoded_token trong logprobs ở dạng BPE thô (đo trên Pod A40, 29/12/2026)
    assert bpe_to_text("ĠYes") == " Yes"
    assert bpe_to_text("Ċ") == "\n"
    assert bpe_to_text("is:") == "is:"
    assert bpe_to_text("<|im_end|>") == "<|im_end|>"
    assert bpe_to_text("Ã©") == "é"                 # "é" = 2 byte UTF-8
    assert bpe_to_text("Ã") == "\ufffd"            # mảnh UTF-8 dở
    assert bpe_to_text("中") == "中"                # ký tự ngoài bảng (đã là chữ thật): giữ nguyên


def test_answer_logprobs_reads_raw_bpe_tokens_after_decoding():
    raw = ["Therefore", ",", "Ġthe", "Ġfinal", "Ġanswer", "Ġis", ":", "ĠYes", ".", "<|im_end|>"]
    raw_tops = [{t: 0.0} for t in raw]
    raw_tops[7] = {"ĠYes": -0.0015, "ĠNo": -6.6265, "Ġ**": -8.88, "Yes": -11.75}
    assert answer_logprobs(raw, raw_tops) is None   # lỗi cũ: chưa giải mã thì không đọc được
    tokens = [bpe_to_text(t) for t in raw]
    tops = [{bpe_to_text(k): v for k, v in d.items()} for d in raw_tops]
    a = answer_logprobs(tokens, tops)
    assert a["pos"] == 7
    assert a["yes"] == pytest.approx(math.log(math.exp(-0.0015) + math.exp(-11.75)))
    assert a["no"] == pytest.approx(-6.6265)
