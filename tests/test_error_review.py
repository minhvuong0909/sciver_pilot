import csv
import json
from pathlib import Path

import pytest

from sciverx.evaluation import error_review as er

ROOT = Path(__file__).resolve().parents[1]


def _write_csv(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def _inputs(mini_sciver, tmp_path, categories=("E5_doc_sai_bang", "R5_lap_lai_so_cua_claim")):
    rows = json.loads((mini_sciver / "valset.json").read_text(encoding="utf-8"))
    errors = [{"idx": i, "category": c, "claim_type": rows[i]["claim_type"], "label": "Entailed",
               "pred": "no", "A_correct": 1, "E0_correct": 0, "paperid": rows[i]["paperid"],
               "claim": rows[i]["claim"]} for i, c in zip((0, 2), categories)]
    responses = [{"idx": i, "response": f"The table shows 92.4 and 90.9 <b>x</b> for claim {i}. Answer: no"}
                 for i in range(len(rows))]
    return _write_csv(tmp_path / "errors.csv", errors), _write_csv(tmp_path / "resp.csv", responses)


def test_page_contains_tables_responses_and_form(mini_sciver, tmp_path):
    err, resp = _inputs(mini_sciver, tmp_path)
    out = tmp_path / "review.html"
    assert er.main(["--errors", str(err), "--responses", str(resp), "--data-root", str(mini_sciver),
                    "--out", str(out)]) == 0
    page = out.read_text(encoding="utf-8")
    assert page.count('class="card"') == 2
    assert page.index('data-idx="2"') < page.index('data-idx="0"')         # R5 đứng trước E5
    assert "data:image/png;base64," in page                                  # ảnh nhúng sẵn
    assert "<td>92.4</td>" in page                                           # bảng chuẩn của dataset
    assert "<mark>92.4</mark>" in page and "&lt;b&gt;x&lt;/b&gt;" in page    # tô số, escape câu trả lời
    assert "perturbed_explanation" not in page and "LEAK: this statement" in page   # đáp án nằm trong mục riêng
    assert "id='export'" in page and "error_review_result.csv" in page


def test_category_filter_and_unknown_category(mini_sciver, tmp_path):
    err, resp = _inputs(mini_sciver, tmp_path)
    out = tmp_path / "r5.html"
    args = ["--errors", str(err), "--responses", str(resp), "--data-root", str(mini_sciver), "--out", str(out)]
    assert er.main(args + ["--category", "R5_lap_lai_so_cua_claim"]) == 0
    assert out.read_text(encoding="utf-8").count('class="card"') == 1
    with pytest.raises(SystemExit):
        er.main(args + ["--category", "khong_co"])


def test_claim_mismatch_is_rejected(mini_sciver, tmp_path):
    err, resp = _inputs(mini_sciver, tmp_path)
    rows = er.read_csv(err)
    rows[0]["claim"] = "a different claim"
    _write_csv(err, rows)
    with pytest.raises(ValueError, match="khác claim"):
        er.main(["--errors", str(err), "--responses", str(resp), "--data-root", str(mini_sciver),
                 "--out", str(tmp_path / "x.html")])


def test_sanitize_table_html():
    dirty = ('<table onclick="evil()"><tr><td><a href="javascript:alert(1)">a</a></td>'
             '<td><img src="http://x/y.png">1</td></tr></table><script>alert(1)</script>')
    clean = er.sanitize_table_html(dirty)
    assert "onclick" not in clean and "javascript:" not in clean
    assert "<script" not in clean and "<img" not in clean and "<td>1</td>" in clean


def test_highlight_numbers():
    assert er.highlight_numbers("F1 is 92.4% vs -3,5 and GPT-4's") == (
        "F1 is <mark>92.4%</mark> vs <mark>-3,5</mark> and GPT-<mark>4</mark>&#x27;s")


def test_committed_error_file_matches_categories():
    rows = er.read_csv(ROOT / "docs" / "error_review" / "original_t0_errors.csv")
    assert len(rows) == 70 and len({r["idx"] for r in rows}) == 70
    assert {r["category"] for r in rows} <= set(er.CATEGORIES)
    assert all(r["category"][0] == ("E" if r["label"] == "Entailed" else "R") for r in rows)
