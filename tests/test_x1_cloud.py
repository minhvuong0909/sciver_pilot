"""X1 bước 1 trên máy GPU thuê: giữ tham số sinh của lượt Original T=0 của Khoa, bỏ cấu hình máy
16 GB; so parity IMG với code gốc chạy lại trên cùng máy."""

import json
import subprocess
import sys
from pathlib import Path

from sciverx.config import load_config

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "configs" / "experiments"
sys.path.insert(0, str(ROOT / "scripts"))
import x1_parity_cmp as pc  # noqa: E402

YES = "... Final answer: yes"
NO = "... Final answer: no"


def test_cloud_config_keeps_generation_and_drops_khoa_machine_settings():
    c = load_config(EXP / "x1_cloud_g1_t0.yaml")
    k = load_config(EXP / "x1_khoa_g1_t0.yaml")
    v, kv = c["verifier"], k["verifier"]
    for key in ("model", "max_tokens", "max_model_len", "revision", "setting", "system", "unified",
                "table_conditions", "sample_names"):
        assert v[key] == kv[key], key
    assert {s["name"]: s for s in v["samples"]}["t0"] == {s["name"]: s for s in kv["samples"]}["t0"]
    assert not v.get("engine") and not v.get("patches")            # không cpu_offload, không vá WSL
    assert c["eval"]["exclude_claims_file"] == k["eval"]["exclude_claims_file"]
    assert c["eval"]["reference"] == "B0" and c["b0"]["temperature"] == 0.0
    assert c["b0"]["raw_json"] == "outputs/b0_cloud/t0_run1/Qwen2.5-VL-7B-Instruct.json"
    assert c["experiment"] == "x1_cloud_g1_t0" != k["experiment"]


def test_cloud_parity_config_runs_img_without_exclusions():
    p = load_config(EXP / "x1_cloud_t0_parity.yaml")
    assert p["verifier"]["table_conditions"] == ["IMG"] and p["verifier"]["sample_names"] == ["t0"]
    assert p["eval"]["exclude_claims_file"] is None and p["experiment"] == "x1_cloud_t0_parity"
    assert p["b0"]["raw_json"] == load_config(EXP / "x1_cloud_g1_t0.yaml")["b0"]["raw_json"]


def _img(pred, resp="x"):
    return {"pred_new": pred, "response": resp, "status": "ok"}


def test_parity_cmp_passes_when_img_disagrees_no_more_than_rerun():
    ids = ["v-1", "v-2", "v-3", "v-4"]
    b0 = {"v-1": YES, "v-2": NO, "v-3": YES, "v-4": NO}
    rerun = {"v-1": YES, "v-2": YES, "v-3": YES, "v-4": NO}          # tự lệch ở v-2
    img = {"v-1": _img(True), "v-2": _img(False), "v-3": _img(False), "v-4": _img(False)}   # lệch ở v-3
    r = pc.compare(ids, b0, rerun, img)
    assert (r["img_agree_b0"], r["rerun_agree_b0"]) == (3, 3)
    assert (r["only_img_disagrees"], r["only_rerun_disagrees"]) == (1, 1) and r["mcnemar_p"] == 1.0
    assert r["pass"]


def test_parity_cmp_fails_on_missing_empty_or_many_img_disagreements():
    ids = [f"v-{i}" for i in range(8)]
    b0 = {i: YES for i in ids}
    img = {i: _img(False) for i in ids}                               # IMG lệch cả 8, code gốc không lệch
    r = pc.compare(ids, b0, dict(b0), img)
    assert r["only_img_disagrees"] == 8 and r["mcnemar_p"] < 0.05 and not r["pass"]
    r = pc.compare(ids, b0, {i: YES for i in ids[1:]}, {i: _img(True) for i in ids})
    assert r["missing"]["b0_rerun"] == ["v-0"] and not r["pass"]
    r = pc.compare(ids[:1], b0, dict(b0), {"v-0": _img(True, resp=" ")})
    assert r["empty"] == ["v-0"] and not r["pass"]


def test_parity_cmp_cli_writes_json(tmp_path):
    ids = tmp_path / "ids.txt"
    ids.write_text("# parity\nv-1\nv-2  # ghi chú\n", encoding="utf-8")
    for name, rows in (("b0.json", [{"claim_id": "v-1", "response": YES}, {"claim_id": "v-2", "response": NO}]),
                       ("rerun.json", [{"claim_id": "v-1", "response": YES}, {"claim_id": "v-2", "response": NO}])):
        (tmp_path / name).write_text(json.dumps(rows), encoding="utf-8")
    img = tmp_path / "run" / "IMG" / "verifier_outputs.jsonl"
    img.parent.mkdir(parents=True)
    img.write_text("\n".join(json.dumps({"claim_id": c, "sample_name": "t0", "pred_new": p, "response": "r",
                                         "status": "ok"}) for c, p in (("v-1", True), ("v-2", False))),
                   encoding="utf-8")
    rc = pc.main(["--claims", str(ids), "--b0", str(tmp_path / "b0.json"), "--b0-rerun", str(tmp_path / "rerun.json"),
                  "--img", str(img)])
    out = json.loads((tmp_path / "run" / "eval" / "parity_cmp.json").read_text(encoding="utf-8"))
    assert rc == 0 and out["pass"] and out["n"] == 2


def test_cloud_run_script_is_valid_bash():
    bash = "bash"
    try:
        subprocess.run([bash, "-n", str(ROOT / "scripts" / "run_x1_cloud.sh")], check=True)
    except FileNotFoundError:  # pragma: no cover - máy không có bash
        return


# ------------------------------------------------------------------ đủ 1.000 claim validation

def test_selection_modes_table_only_mixed_and_all(mini_sciver):
    import pytest
    from sciverx.data.loader import load_split
    from sciverx.data.select import select_claims
    rows = load_split(mini_sciver, "validation")                     # 5 claim: 3 chỉ bảng, 1 bảng+biểu đồ, 1 chỉ biểu đồ
    ids = lambda **kw: [c.claim_id for c in select_claims(rows, "validation", **kw)[0]]   # noqa: E731
    assert ids() == ["validation-0", "validation-2", "validation-4"]
    assert ids(allow_mixed=True) == ["validation-0", "validation-2", "validation-3", "validation-4"]
    assert ids(allow_mixed=True, include_no_table=True) == [f"validation-{i}" for i in range(5)]
    with pytest.raises(ValueError):
        select_claims(rows, "validation", include_no_table=True)


def test_full_config_uses_own_prep_dir_all_claims_and_same_generation():
    f = load_config(EXP / "x1_cloud_full_t0.yaml")
    c = load_config(EXP / "x1_cloud_g1_t0.yaml")
    assert f["paths"]["work"] == "data/processed_full" and c["paths"]["work"] == "data/processed"
    assert f["paths"]["data_root"] == c["paths"]["data_root"]
    assert f["selection"] == {"allow_mixed": True, "include_no_table": True}
    assert c["selection"] == {"allow_mixed": False}
    assert f["verifier"] == {**c["verifier"], "table_conditions": ["IMG", "G1"], "max_model_len": 49152}
    assert f["b0"]["temperature"] == 0.0
    assert f["b0"]["raw_json"] != c["b0"]["raw_json"] and f["experiment"] == "x1_cloud_full_t0"
    assert f["eval"]["exclude_claims_file"] == "configs/experiments/x1_cloud_full_t0_exclude.txt"


def test_full_exclude_list_keeps_all_h2_claims():
    from sciverx.utils.claim_list import load_claim_list
    full = load_claim_list(EXP / "x1_cloud_full_t0_exclude.txt", "validation")
    h2 = set(load_claim_list(EXP / "x1_khoa_g1_t0_exclude.txt", "validation"))
    assert len(full) == len(set(full)) == 78 and h2 <= set(full) and len(set(full) - h2) == 6
    # claim chỉ bảng có cờ no_header mà H2 đã kiểm tay và ghi "Khớp": giữ, không để lọc tự động đè lên
    assert not {"validation-193", "validation-451", "validation-489"} & set(full)


def test_full_config_states_the_main_criterion_before_running():
    head = (EXP / "x1_cloud_full_t0.yaml").read_text(encoding="utf-8")
    assert "CHÍNH: dòng \"G1_vs_IMG/pred_new/table_only\"" in head and "219 claim" in head


def test_chart_only_claims_get_the_same_request_in_g1_and_img(mini_sciver, tmp_path):
    import argparse
    from sciverx import cli
    from sciverx.llm import ScriptedLLM
    from sciverx.m1_prepare.units import whitespace_counter as wc
    from sciverx.schemas import VerifierRequest
    from sciverx.utils.io import read_jsonl
    from test_verify_stage import responder
    cfg = {"split": "validation", "seed_global": 2026, "experiment": "t_full",
           "paths": {"data_root": str(mini_sciver), "work": str(tmp_path / "w"), "outputs": str(tmp_path / "o")},
           "selection": {"allow_mixed": True, "include_no_table": True},
           "m1": {"gold": {"audit_random_n": 1}},
           "verifier": {"setting": "S-oracle", "table_conditions": ["IMG", "G1"], "unified": False,
                        "model": "mock", "max_tokens": 32, "samples": [{"name": "t0", "temperature": 0.0, "seed": 0}]}}
    for pid in ("2409.00001v1", "2409.00002v2"):                     # bộ giả chỉ có ảnh bảng; thêm ảnh biểu đồ
        (mini_sciver / "images" / f"{pid}_figure_1.png").write_bytes(b"\x89PNG fake chart")
    for st in ("select", "sources", "gold", "normalize"):
        assert cli.resolve_stage(st)(cfg, argparse.Namespace()) == 0
    assert cli.resolve_stage("verify")(cfg, argparse.Namespace(), llm=ScriptedLLM(responder=responder), count=wc,
                                       load_image=lambda p: b"") == 0
    run_dir = next((tmp_path / "o").iterdir())
    req = {cond: {r.claim_id: r for r in read_jsonl(run_dir / cond / "verifier_requests.jsonl", VerifierRequest)}
           for cond in ("IMG", "G1")}
    assert set(req["G1"]) == {f"validation-{i}" for i in range(5)}
    chart_only = req["G1"]["validation-1"]
    assert chart_only.text == req["IMG"]["validation-1"].text and chart_only.request_hash == req["IMG"]["validation-1"].request_hash
    mixed = req["G1"]["validation-3"]                                 # biểu đồ vẫn là ảnh, bảng thành chữ
    assert "Table content (as text):" in mixed.text and len(mixed.image_sha256) == 1
    assert len(req["IMG"]["validation-3"].image_sha256) == 2

    # B0 nạp từ file có sẵn: ghép sai id thì dừng; đúng thì báo cáo có G1 so IMG và từng loại bằng chứng
    import json
    rows = json.loads((mini_sciver / "valset.json").read_text(encoding="utf-8"))
    raw = tmp_path / "b0.json"
    cfg["b0"] = {"raw_json": str(raw), "temperature": 0.0}
    cfg["eval"] = {"reference": "B0", "bootstrap_n": 20, "run_dir": str(run_dir)}
    save = lambda off: raw.write_text(json.dumps([dict(q, _idx=(i + off) % 5, response="Answer: no")   # noqa: E731
                                                  for i, q in enumerate(rows)]), encoding="utf-8")
    from sciverx.evaluation import verdict_report as vr
    from sciverx.evaluation.gold_access import load_gold
    from sciverx.verifier.b0 import import_outputs
    save(1)
    assert cli.resolve_stage("b0-import")(cfg, argparse.Namespace()) == 2
    assert not (run_dir / "B0").exists()
    save(0)
    from sciverx.utils.io import write_jsonl
    write_jsonl(run_dir / "B0" / "verifier_outputs.jsonl",
                import_outputs(json.loads(raw.read_text(encoding="utf-8")), "r", temperature=0.0))
    rep = vr.build_report(run_dir, load_gold(tmp_path / "w" / "validation" / "gold.jsonl"), None, "B0",
                          prereg_exclude={"validation-0"})
    n = {k: rep["compare"][f"G1_vs_IMG/pred_new{k}"]["t0"]["n"]
         for k in ("", "/table_only", "/table+chart", "/chart_only", "/all_claims")}
    assert n == {"": 4, "/table_only": 2, "/table+chart": 1, "/chart_only": 1, "/all_claims": 5}
    assert rep["compare"]["G1_vs_IMG/pred_new/table_only/all_claims"]["t0"]["n"] == 3   # cùng nhóm, không loại
    assert "G1_vs_B0/pred_new/chart_only/all_claims" in rep["compare"]
    assert {"IMG_vs_B0/pred_new", "G1_vs_B0/pred_new/chart_only"} <= set(rep["compare"])
    assert "| G1_vs_IMG/pred_new/chart_only | t0 | 1 |" in vr.to_markdown(rep)
