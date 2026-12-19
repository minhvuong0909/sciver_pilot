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
