"""Trang kiểm tay H2: một khối cho mỗi bảng bằng chứng, bảng chữ đúng như model nhận ở G1,
cảnh báo tự động, không lộ nhãn."""

import json

from sciverx.data.loader import load_paper
from sciverx.evaluation import table_review as tr
from sciverx.evaluation.gold_access import load_gold
from sciverx.m1_prepare import tables_path, work_dir
from sciverx.schemas import ClaimInput, TableRecord
from sciverx.utils.io import read_jsonl
from sciverx.verifier.build_inputs import OracleEvidenceLocator, build_oracle
from test_verify_stage import _cfg


def _load(cfg):
    golds = load_gold(work_dir(cfg) / "gold.jsonl")
    claims = read_jsonl(work_dir(cfg) / "claims_input.jsonl", ClaimInput)
    return golds, claims, read_jsonl(tables_path(cfg, "G1"), TableRecord)


def test_one_item_per_evidence_table_with_its_claims(mini_sciver, tmp_path):
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["G1"])
    golds, claims, recs = _load(cfg)
    items = tr.build_items(golds, claims, recs, mini_sciver)
    by_key = {it["key"]: it for it in items}
    assert set(by_key) == {"2409.00001v1::1", "2409.00002v2::1", "2409.00002v2::2"}
    # select chỉ giữ claim toàn bảng: validation-0, -2, -4
    assert [c["claim_id"] for c in by_key["2409.00002v2::2"]["claims"]] == [
        "validation-2", "validation-4"]
    assert all(it["image_src"].startswith("data:image/png;base64,") for it in items)
    assert all(not it["issues"] and not it["diff"]["lost"] for it in items)


def test_text_is_exactly_what_the_model_gets_in_g1(mini_sciver, tmp_path):
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["G1"])
    golds, claims, recs = _load(cfg)
    it = next(i for i in tr.build_items(golds, claims, recs, mini_sciver) if i["key"] == "2409.00001v1::1")
    c = next(c for c in claims if c.claim_id == "validation-0")
    tables = {r.table_id: r for r in recs if r.paper_id == c.paper_id}
    b = build_oracle(c, OracleEvidenceLocator.from_gold(golds[c.claim_id]),
                     load_paper(mini_sciver, f"papers/{c.paper_id}.json"), "G1", tables, mini_sciver)
    assert f"{tr.TEXT_LABEL}\n{it['text']}\n" in b.request.text


def test_missing_table_is_flagged_first_and_preselected(mini_sciver, tmp_path):
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["G1"])
    golds, claims, recs = _load(cfg)
    recs = [r for r in recs if (r.paper_id, r.table_id) != ("2409.00002v2", "2")]
    items = tr.build_items(golds, claims, recs, mini_sciver)
    first = items[0]
    assert first["key"] == "2409.00002v2::2" and first["issues"] == ["missing"] and first["certain_exclude"]
    assert tr.EMPTY_TEXT in first["text"]
    page = tr.render_html(items, "t", "G1", len(golds), "x_exclude.txt")
    assert 'data-default="exclude"' in page and 'data-claims="validation-2 validation-4"' in page


def test_lost_numbers_and_multi_part_are_flagged(mini_sciver, tmp_path):
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["G1"])
    golds, claims, recs = _load(cfg)
    rec = next(r for r in recs if (r.paper_id, r.table_id) == ("2409.00001v1", "1"))
    cut = rec.model_copy(update={"cells": [c for c in rec.cells if c.text_raw != "92.4"]})
    html_src = load_paper(mini_sciver, "papers/2409.00001v1.json")["tables"]["1"]["table_html"]
    diff = tr.number_diff(html_src, cut)
    assert diff["lost"] == ["92.4"] and diff["extra"] == []
    assert tr.auto_issues(cut, diff, "Table 1: (a) dev, (b) test.", html_src) == ["lost_numbers=1", "multi_part?"]


def test_numbers_are_compared_after_minus_and_thousands_normalization():
    src = "<figure><figcaption>Table 9: 2024 results</figcaption><table><tr><td>−1.5</td><td>12,345</td></tr></table></figure>"
    assert sorted(tr.html_numbers(src).elements()) == ["-1.5", "12345"]


def test_page_has_no_labels_and_main_writes_html_and_json(mini_sciver, tmp_path):
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["G1"])
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(json.dumps({**cfg, "eval": {"exclude_claims_file": "configs/experiments/x_exclude.txt"}}),
                        encoding="utf-8")
    prio = tmp_path / "errors.csv"
    prio.write_text("idx,category\n4,E5_doc_sai_bang\n", encoding="utf-8")
    out = tmp_path / "h2" / "page.html"
    assert tr.main(["--config", str(cfg_path), "--priority-errors", str(prio), "--out", str(out)]) == 0
    page = out.read_text(encoding="utf-8")
    assert "LEAK" not in page and "origin_statement" not in page and "perturbed" not in page
    assert "data-out='x_exclude.txt'" in page and "Tải danh sách loại" in page
    summary = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert summary[0]["key"] == "2409.00002v2::2" and summary[0]["priority"] is True


def test_log_records_sources_and_per_table_comparison(mini_sciver, tmp_path):
    cfg = _cfg(mini_sciver, tmp_path, "S-oracle", ["G1"])
    recs = read_jsonl(tables_path(cfg, "G1"), TableRecord)
    from sciverx.utils.io import write_jsonl
    write_jsonl(tables_path(cfg, "G1"), [r.model_copy(update={"cells": [c for c in r.cells if c.text_raw != "92.4"]})
                                         if (r.paper_id, r.table_id) == ("2409.00001v1", "1") else r for r in recs])
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    out = tmp_path / "h2" / "page.html"
    assert tr.main(["--config", str(cfg_path), "--priority-errors", "", "--out", str(out)]) == 0
    log = (tmp_path / "h2" / "page_log.md").read_text(encoding="utf-8")
    from sciverx.utils.hashing import sha256_file
    assert f"`{sha256_file(tables_path(cfg, 'G1'))}`" in log
    assert "| Bảng bằng chứng | 3 |" in log and "| Cảnh báo `lost_numbers` | 1 |" in log
    assert "| 1 | `2409.00001v1::1` | validation-0 | lost_numbers=1 | 2 / 1 | 92.4 | - |" in log
