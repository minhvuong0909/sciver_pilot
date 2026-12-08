"""Kế hoạch X1 bản 1.1 trên máy Khoa: chịu sập engine, chọn claim, chạy từng điều kiện cùng
run_id, nhập kết quả code gốc của Khoa làm B0, loại claim lỗi khi so, kiểm đối xứng với SciVer."""

import argparse
import json
from pathlib import Path

import pytest

from sciverx import cli
from sciverx.config import load_config
from sciverx.llm import LLMResponse, ScriptedLLM
from sciverx.m1_prepare.units import whitespace_counter as wc
from sciverx.schemas import ClaimInput, VerifierOutput
from sciverx.utils import manifest
from sciverx.utils.io import read_jsonl
from sciverx.verifier.run_vllm import EngineFatal, is_engine_fatal, is_input_error
from sciverx.verifier.stage import CrashState, filter_claims
from test_verify_stage import _cfg, responder          # thư mục tests/ nằm trên sys.path

ROOT = Path(__file__).resolve().parents[1]


def _ns():
    return argparse.Namespace()


# ------------------------------------------------------------------ phân loại lỗi

def test_engine_fatal_vs_input_error():
    assert is_engine_fatal(RuntimeError("CUDA driver error: device not ready"))
    assert is_engine_fatal(RuntimeError("AcceleratorError: CUDA error: out of memory"))
    assert is_engine_fatal(EngineFatal("x"))
    long_prompt = ValueError("The decoder prompt (length 34597) is longer than the maximum model length of 32768.")
    assert is_input_error(long_prompt) and not is_engine_fatal(long_prompt)
    assert not is_engine_fatal(TimeoutError("timeout"))


# ------------------------------------------------------------------ chịu sập (1c)

class _CrashOn:
    """Model giả: request có claim text chứa `marker` làm engine 'sập' (RuntimeError CUDA),
    tối đa `times` lần (None = luôn sập)."""
    model_name = "mock/crash"

    def __init__(self, marker: str, times: int | None):
        self.marker, self.times = marker, times
        self.calls: list[int] = []

    def generate(self, reqs):
        self.calls.append(len(reqs))
        if any(self.marker in r.prompt for r in reqs) and (self.times is None or self.times > 0):
            if self.times is not None:
                self.times -= 1
            raise RuntimeError("CUDA driver error: device not ready")
        return [LLMResponse(text=responder(r)) for r in reqs]


def test_engine_crash_exits_3_then_isolates_then_gives_up(mini_sciver, tmp_path):
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["G1"])
    cfg["verifier"]["chunk_size"] = 3
    cfg["verifier"]["samples"] = cfg["verifier"]["samples"][:1]          # 1 lượt cho gọn
    fn = cli.resolve_stage("verify")
    claims = read_jsonl(tmp_path / "w" / "validation" / "claims_input.jsonl", ClaimInput)
    bad = claims[1].text                                                  # claim thứ 2 luôn làm sập
    run = lambda llm: fn(cfg, _ns(), llm=llm, count=wc, load_image=lambda p: b"")  # noqa: E731

    assert run(_CrashOn(bad, None)) == 3                                  # lô 3 claim sập → thoát mã 3
    run_dir = next((tmp_path / "o").iterdir())
    st = CrashState.load(run_dir / "G1" / "crash_state.json")
    assert len(st.data["in_batch"]) == 3 and not st.data["alone"]

    llm2 = _CrashOn(bad, None)
    assert run(llm2) == 3                                                 # lần 2: chạy riêng từng claim
    assert set(llm2.calls) == {1}                                         # không còn gửi cả lô
    outs = read_jsonl(run_dir / "G1" / "verifier_outputs.jsonl", VerifierOutput)
    assert sum(o.status == "ok" for o in outs) >= 1                       # claim chạy riêng được thì đã lưu

    assert run(_CrashOn(bad, None)) == 3                                  # sập riêng lần 2
    st = CrashState.load(run_dir / "G1" / "crash_state.json")
    assert st.give_up(2)                                                  # → bỏ cuộc claim đó

    llm4 = _CrashOn(bad, None)
    assert run(llm4) == 0                                                 # lần 4 xong, không gọi claim hỏng
    final = read_jsonl(run_dir / "G1" / "verifier_outputs.jsonl", VerifierOutput)
    assert len(final) == 3
    bad_out = [o for o in final if o.status == "error"]
    assert len(bad_out) == 1 and bad_out[0].error.startswith("engine_crash_alone_x")
    assert all(o.status == "ok" for o in final if o is not bad_out[0])


def test_transient_crash_recovers_and_reruns_only_missing(mini_sciver, tmp_path):
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["G1"])
    cfg["verifier"]["chunk_size"] = 3
    fn = cli.resolve_stage("verify")
    claims = read_jsonl(tmp_path / "w" / "validation" / "claims_input.jsonl", ClaimInput)
    llm = _CrashOn(claims[0].text, 1)                                     # sập đúng 1 lần
    assert fn(cfg, _ns(), llm=llm, count=wc, load_image=lambda p: b"") == 3
    assert fn(cfg, _ns(), llm=llm, count=wc, load_image=lambda p: b"") == 0
    run_dir = next((tmp_path / "o").iterdir())
    final = read_jsonl(run_dir / "G1" / "verifier_outputs.jsonl", VerifierOutput)
    assert len(final) == 6 and all(o.status == "ok" for o in final)       # 3 claim × 2 lượt


# ------------------------------------------------------------------ chọn claim (1d), từng điều kiện

def test_filter_claims_by_ids_and_limit():
    cs = [ClaimInput(claim_id=f"validation-{i}", split="validation", paper_id="p", text="t") for i in range(5)]
    assert [c.claim_id for c in filter_claims(cs, {"claim_ids": ["validation-3", "validation-1"]})] == \
        ["validation-1", "validation-3"]
    assert len(filter_claims(cs, {"claim_ids": ["validation-1", "validation-2"], "limit": 1})) == 1
    with pytest.raises(ValueError):
        filter_claims(cs, {"claim_ids": ["validation-9"]})


def test_cli_claims_file_and_conditions(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setitem(cli.STAGES, "verify", "test_x1_khoa:_capture")
    globals()["_capture"] = lambda cfg, args: seen.update(cfg) or 0
    ids = tmp_path / "ids.txt"
    ids.write_text("validation-2  # ảnh lớn\n\n# chú thích\nvalidation-7\n", encoding="utf-8")
    cfgp = ROOT / "configs" / "experiments" / "x1_khoa_t1.yaml"
    assert cli.main(["verify", "--config", str(cfgp), "--claims", str(ids), "--conditions", "G1"]) == 0
    assert seen["claim_ids"] == ["validation-2", "validation-7"] and seen["only_conditions"] == ["G1"]


def test_only_conditions_does_not_change_run_id():
    cfg = {"a": 1}
    assert manifest.config_hash(cfg) == manifest.config_hash({**cfg, "only_conditions": ["G1"]})
    assert manifest.config_hash(cfg) != manifest.config_hash({**cfg, "claim_ids": ["x"]})


def test_running_g1_then_img_shares_one_run_dir(mini_sciver, tmp_path):
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["G1", "IMG"])
    fn = cli.resolve_stage("verify")
    for cond in ("G1", "IMG"):
        assert fn({**cfg, "only_conditions": [cond]}, _ns(), llm=ScriptedLLM(responder=responder), count=wc,
                  load_image=lambda p: b"") == 0
    runs = list((tmp_path / "o").iterdir())
    assert len(runs) == 1 and {p.name for p in runs[0].iterdir() if p.is_dir()} == {"G1", "IMG"}


# ------------------------------------------------------------------ B0 từ kết quả của Khoa (2c), 2d

def test_b0_import_from_khoa_raw_with_idx_and_run_error(mini_sciver, tmp_path):
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["IMG"])
    rows = json.loads((mini_sciver / "valset.json").read_text(encoding="utf-8"))
    raw = []
    for i, q in enumerate(rows):                       # định dạng run_full.py: thêm _idx, response
        r = dict(q, _idx=i, response="Therefore, the final answer is: $NO$")
        if i == 0:
            r.update(response=None, run_error="RuntimeError: CUDA driver error: device not ready")
        raw.append(r)
    rawp = tmp_path / "khoa_e0.json"
    rawp.write_text(json.dumps(raw), encoding="utf-8")
    cfg["b0"] = {"raw_json": str(rawp), "temperature": 1.0}
    assert cli.resolve_stage("b0-import")(cfg, _ns()) == 0
    run_dir = next((tmp_path / "o").iterdir())
    outs = {o.claim_id: o for o in read_jsonl(run_dir / "B0" / "verifier_outputs.jsonl", VerifierOutput)}
    selected = {c.claim_id for c in read_jsonl(tmp_path / "w" / "validation" / "claims_input.jsonl", ClaimInput)}
    assert set(outs) == selected                                         # chỉ các claim của lượt chạy
    if "validation-0" in outs:
        assert outs["validation-0"].status == "error" and outs["validation-0"].pred_old is None
    ok = [o for o in outs.values() if o.status != "error"]
    assert ok and all(o.pred_new is False for o in ok)                    # "$NO$" đọc được bằng chấm chung


def test_report_excludes_error_claims_and_reports_agreement(mini_sciver, tmp_path):
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["IMG"])
    cfg["eval"] = {"reference": "IMG", "bootstrap_n": 50}
    rows = json.loads((mini_sciver / "valset.json").read_text(encoding="utf-8"))
    selected = [c.claim_id for c in read_jsonl(tmp_path / "w" / "validation" / "claims_input.jsonl", ClaimInput)]
    raw = [dict(q, _idx=i, response="Answer: yes") for i, q in enumerate(rows)]
    first = int(selected[0].rsplit("-", 1)[1])
    raw[first].update(response=None, run_error="RuntimeError: CUDA")
    rawp = tmp_path / "orig.json"
    rawp.write_text(json.dumps(raw), encoding="utf-8")
    cfg["b0"] = {"raw_json": str(rawp), "temperature": 0.0}
    assert cli.resolve_stage("b0-import")(cfg, _ns()) == 0
    assert cli.resolve_stage("verify")(cfg, _ns(), llm=ScriptedLLM(responder=responder), count=wc,
                                       load_image=lambda p: b"") == 0
    assert cli.resolve_stage("report")(cfg, _ns()) == 0
    run_dir = next((tmp_path / "o").iterdir())
    rep = json.loads((run_dir / "eval" / "verdict_report.json").read_text(encoding="utf-8"))
    assert rep["excluded_error_claims"] == [selected[0]] and rep["scorer"] == "strict_v2"
    row = rep["compare"]["B0_vs_IMG/pred_new"]["t0~b0"]
    assert row["n"] == len(selected) - 1 and row["n_excluded"] == 1
    assert row["agree"] == 1.0                                            # cùng trả lời yes
    assert "diff_keep" in row


# ------------------------------------------------------------------ cấu hình máy Khoa

def test_khoa_configs_load():
    t1 = load_config(ROOT / "configs" / "experiments" / "x1_khoa_t1.yaml")
    v = t1["verifier"]
    assert v["sample_names"] == ["t1_s1", "t1_s2", "t1_s3"] and v["table_conditions"] == ["G1", "IMG"]
    assert v["max_model_len"] == 45056 and v["engine"]["cpu_offload_gb"] == 7
    assert v["engine"]["gpu_memory_utilization"] == 0.86 and v["patches"]["vit_attn"] == "sdpa"
    assert {s["name"]: s["temperature"] for s in v["samples"]}["t1_s1"] == 1.0
    assert t1["b0"]["temperature"] == 1.0 and v["setting"] == "S-oracle"
    t0 = load_config(ROOT / "configs" / "experiments" / "x1_khoa_t0_parity.yaml")
    assert t0["verifier"]["sample_names"] == ["t0"] and t0["b0"]["temperature"] == 0.0
    assert t0["verifier"]["engine"] == v["engine"]                        # kế thừa cấu hình máy


# ------------------------------------------------------------------ kiểm đối xứng (3a–3b)

FAKE_INPUT_PROCESSING = '''
import base64, json, os
from io import BytesIO
from PIL import Image
from vllm.multimodal.utils import fetch_image            # code gốc import ở đầu module
from utils.constant import COT_PROMPT


def prepare_context(paper_path, section_list):
    paper = json.load(open(paper_path, encoding="utf-8"))
    top = []
    for item in section_list:
        if item.split(".")[0] not in top:
            top.append(item.split(".")[0])
    ctx = ""
    for sec in paper["sections"]:
        if sec["section_id"].split(".")[0] in top:
            ctx += sec["section_name"] + ":\\n" + sec["text"] + "\\n"
    return ctx


def prepare_caption(paper_path, item_type, item_id):
    paper = json.load(open(paper_path, encoding="utf-8"))
    return paper["image_paths"][item_id]["caption"] if item_type == "chart" else paper["tables"][item_id]["capture"]


def prepare_qa_text_input(model_name, query, prompt):
    ct = query["claim_type"]
    ctx = prepare_context(query["paper_path"], query["section"])
    if ct in ("direct", "analytical"):
        cap = prepare_caption(query["paper_path"], query["type"], query["item"])
        text = prompt[ct].substitute(claim=query["claim"], context=ctx, caption=cap)
    else:
        c1 = prepare_caption(query["paper_path"], query["item1_type"], query["item1"])
        c2 = prepare_caption(query["paper_path"], query["item2_type"], query["item2"])
        text = prompt[ct].substitute(claim=query["claim"], context=ctx, caption1=c1, caption2=c2)
    return {"type": "text", "text": text}, text


def prepare_single_image_input(model_name, image_source):
    image = Image.open(image_source).convert("RGB")
    if image.width < 224 or image.height < 224:
        r = max(224 / image.width, 224 / image.height)
        image = image.resize((int(image.width * r), int(image.height * r)), Image.BICUBIC)
    buf = BytesIO()
    image.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")
'''


def _fake_sciver(tmp_path, ctx_suffix=""):
    repo = tmp_path / "SciVerRepo"
    (repo / "utils").mkdir(parents=True)
    (repo / "utils" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "utils" / "constant.py").write_text(
        "from sciverx.verifier.prompts import PROMPTS as _P\n"
        "COT_PROMPT = {'direct': _P['sciver_p1'], 'parallel': _P['sciver_p2'], "
        "'analytical': _P['sciver_p3'], 'sequential': _P['sciver_p4']}\n", encoding="utf-8")
    src = FAKE_INPUT_PROCESSING.replace('return ctx\n', f'return ctx + {ctx_suffix!r}\n', 1)
    (repo / "utils" / "input_processing.py").write_text(src, encoding="utf-8")
    return repo


def _real_images(mini_sciver):
    pytest.importorskip("PIL")
    from PIL import Image
    for p in (mini_sciver / "images").glob("*.png"):
        Image.new("RGB", (120, 60), "white").save(p)


def test_parity_check_matches_and_detects_drift(mini_sciver, tmp_path):
    _real_images(mini_sciver)
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["IMG"])
    cfg["parity"] = {"sciver_repo": str(_fake_sciver(tmp_path))}
    assert cli.resolve_stage("parity-check")(cfg, _ns()) == 0
    rows = read_jsonl(tmp_path / "w" / "validation" / "parity" / "parity_IMG.jsonl")
    assert rows and all(r["text_equal"] and r["images_equal"] for r in rows)
    cfg["parity"] = {"sciver_repo": str(_fake_sciver(tmp_path / "drift", ctx_suffix="EXTRA"))}
    assert cli.resolve_stage("parity-check")(cfg, _ns()) == 1           # lệch context → báo lỗi
    rows = read_jsonl(tmp_path / "w" / "validation" / "parity" / "parity_IMG.jsonl")
    assert not any(r["text_equal"] for r in rows) and all(r["first_diff_at"] is not None for r in rows)


# ------------------------------------------------------------------ X1 bước 1: G1 ở T=0 so với Original

def test_g1_t0_config_loads():
    c = load_config(ROOT / "configs" / "experiments" / "x1_khoa_g1_t0.yaml")
    v = c["verifier"]
    assert v["table_conditions"] == ["G1"] and v["sample_names"] == ["t0"] and v["setting"] == "S-oracle"
    assert {s["name"]: s["temperature"] for s in v["samples"]}["t0"] == 0.0
    assert c["b0"]["temperature"] == 0.0 and "table4_qwen7b_t0/original" in c["b0"]["raw_json"]
    assert c["eval"]["reference"] == "B0" and c["experiment"] == "x1_khoa_g1_t0"
    assert c["eval"]["exclude_claims_file"] == "configs/experiments/x1_khoa_g1_t0_exclude.txt"
    assert v["engine"]["cpu_offload_gb"] == 7 and v["max_model_len"] == 45056   # kế thừa cấu hình máy Khoa


def test_g1_t0_report_compares_g1_with_original(mini_sciver, tmp_path):
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["G1"])
    cfg["verifier"]["sample_names"] = ["t0"]
    cfg["eval"] = {"reference": "B0", "bootstrap_n": 50}
    rows = json.loads((mini_sciver / "valset.json").read_text(encoding="utf-8"))
    rawp = tmp_path / "orig_t0.json"                      # Original T=0: trả lời "no" mọi claim
    rawp.write_text(json.dumps([dict(q, _idx=i, response="Answer: no") for i, q in enumerate(rows)]),
                    encoding="utf-8")
    cfg["b0"] = {"raw_json": str(rawp), "temperature": 0.0}
    assert cli.resolve_stage("b0-import")(cfg, _ns()) == 0
    assert cli.resolve_stage("verify")(cfg, _ns(), llm=ScriptedLLM(responder=responder), count=wc,
                                       load_image=lambda p: b"") == 0          # G1 trả lời "yes"
    assert cli.resolve_stage("report")(cfg, _ns()) == 0
    run_dir = next((tmp_path / "o").iterdir())
    rep = json.loads((run_dir / "eval" / "verdict_report.json").read_text(encoding="utf-8"))
    assert list(rep["conditions"]) == ["B0", "G1"] and rep["reference"] == "B0"
    row = rep["compare"]["G1_vs_B0/pred_new"]["b0~t0"]
    gold = {g["claim_id"]: g["label"] for g in read_jsonl(tmp_path / "w" / "validation" / "gold.jsonl")}
    acc_yes = sum(gold.values()) / len(gold)
    assert row["acc_a"] == pytest.approx(1 - acc_yes) and row["acc_b"] == pytest.approx(acc_yes)
    assert row["diff"] == pytest.approx(row["acc_b"] - row["acc_a"]) and row["agree"] == 0.0
