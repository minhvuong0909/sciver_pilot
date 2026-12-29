"""half_check: cùng cách tính với verdict_report (không đọc được đáp án = sai, lỗi chạy = bỏ)."""

import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("half_check", Path(__file__).resolve().parents[1] / "scripts/half_check.py")
hc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hc)


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def _out(i, pred, status="ok"):
    return {"claim_id": f"c{i}", "sample_name": "t0", "status": status, "pred_new": pred}


def test_unparseable_is_wrong_error_is_dropped_last_record_wins(tmp_path):
    p = tmp_path / "o.jsonl"
    _write(p, [_out(0, None, "parse_error"), _out(1, True), _out(2, None, "error"), _out(3, None, "error"), _out(3, False),
               _out(4, True), _out(4, None, "error")])
    assert hc.read_preds(p) == {"c0": None, "c1": True, "c3": False}


def test_main_counts_unparseable_and_survives_an_empty_label(tmp_path, monkeypatch, capsys):
    _write(tmp_path / "w/gold.jsonl", [{"claim_id": f"c{i}", "label": True} for i in range(4)])     # không có Refuted
    _write(tmp_path / "w/claims_input.jsonl", [{"claim_id": f"c{i}", "paper_id": f"p{i}"} for i in range(4)])
    _write(tmp_path / "r/C1/verifier_outputs.jsonl", [_out(0, None, "parse_error"), _out(1, True), _out(2, True), _out(3, True)])
    _write(tmp_path / "r/IMG/verifier_outputs.jsonl", [_out(0, True), _out(1, True), _out(2, None, "empty"), _out(3, None, "error")])
    monkeypatch.setattr("sys.argv", ["half_check", "--run-dir", str(tmp_path / "r"), "--work", str(tmp_path / "w")])
    assert hc.main() == 0
    text = capsys.readouterr().out.split("mọi claim")[1]
    assert "[tất cả] n=3 IMG 66.7 -> C1 66.7" in text and "chỉ C1 đúng 1, chỉ IMG đúng 1" in text and "[Refuted] n=0" in text
