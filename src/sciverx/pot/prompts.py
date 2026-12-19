"""Prompt của PoT. Lượt 1 (pot_code_v4; v1–v3 dùng ở ba lượt thử 20 claim ngày 18/12: v2 nhắc
"result = {}" ở cuối nên model 7B chép nguyên mẫu đó cho mọi claim): viết code tra ô và tính. Lượt 2: prompt CoT gốc của
IMG, chèn thêm khối bằng chứng tính được ngay sau phần Claim/Context/Caption. Không có gì để
chèn (bảng không dùng được, code lỗi, kết quả rỗng) thì lượt 2 GIỐNG HỆT IMG.
"""

from __future__ import annotations

import json

CODE_PROMPT_ID = "pot_code_v4"
REPAIR_PROMPT_ID = "pot_repair_v1"
DECIDE_PROMPT_ID = {"exec": "pot_v1", "noexec": "pot_noexec_v1"}

CODE_PROMPT = """Claim: {claim}
{captions}

You are given the table image(s) above and a machine-readable copy of each table, identified by the labels below.{chart_note}
Do NOT decide whether the claim is true. Instead, write a short Python program that looks up the table numbers behind the claim and computes what the claim says about them.
Almost every claim about a table mentions or implies table values (a number, a model or setting, a "best", "higher", "improves", "drops", "outperforms"). Look up EVERY such value, and compute every comparison or calculation the claim makes: differences, percentage changes, ratios, averages, which value is highest or lowest, whether one value is larger than another. Put the comparison itself in result as True or False.

Tables (labels exactly as in the machine-readable copy; "first rows" shows how the copy is laid out):
{tables}

Available functions (already defined; only the math and statistics modules can be imported, there is no pandas or numpy):
- cell(table, row, col) -> float, e.g. cell("T1", "Ours", "F1"); a two-level column can be given as one label "Group / Sub" or as two arguments cell("T1", "Ours", "Group", "Sub")
- find(table, value) -> list of {{"row", "col", "value"}} for cells equal to a number you read in the image, e.g. find("T1", 92.4). Use it when the row or column label in the image is not in the label lists above.
- cell_text(table, row, col) -> str; is_bold(table, row, col) -> bool
- rows(table), cols(table) -> list of labels
- col_values(table, col) -> {{row: float}}; row_values(table, row) -> {{col: float}}
- pct_change(old, new) -> percent change; ratio(a, b) -> a / b
Labels are matched case-insensitively and a unique part of a label is enough.

Examples (adapt the labels to the tables above):
# "Ours improves F1 over BERT by more than 1 point"
result = {{"Ours F1": cell("T1", "Ours", "F1"), "BERT F1": cell("T1", "BERT", "F1")}}
result["gain"] = result["Ours F1"] - result["BERT F1"]
result["gain > 1"] = result["gain"] > 1
# "Model X achieves the best accuracy"
acc = col_values("T1", "Accuracy")
result = {{"Accuracy by row": acc, "best row": max(acc, key=acc.get)}}
result["X is best"] = "X" in result["best row"]
# "Latency drops by about 30% when pruning is used" (label not found: locate the value read in the image)
result = {{"cells with 12.5": find("T1", 12.5), "cells with 8.7": find("T1", 8.7)}}
result["drop %"] = -pct_change(12.5, 8.7)
result["drop about 30%"] = abs(result["drop %"] - 30) <= 5
# Two tables (T1 and T2): look up the value in each table, then compare
result = {{"T1 value": cell("T1", "Ours", "BLEU"), "T2 value": cell("T2", "Ours", "BLEU")}}
result["T2 > T1"] = result["T2 value"] > result["T1 value"]

Your program must call cell(...) or find(...) at least once and store at least one looked-up value in result.
Answer with one ```python code block and nothing else."""

EXEC_BLOCK = ("Computed evidence: a Python program looked up cells in a machine-readable copy of the table(s) "
              "and computed the values below. It may have used a wrong row or column, so check the cells it "
              "used against the table image before relying on them.\nCells used:\n{cells}\nComputed:\n{result}")
NOEXEC_BLOCK = ("A Python program was written to check the claim against a machine-readable copy of the "
                "table(s); it was not run.\n```python\n{code}\n```")
_ANCHORS = ("\n\nYour task", "\n\nYou will be provided")


def code_prompt(claim: str, captions: list[str], frame_text: str, has_chart: bool) -> str:
    caps = "\n".join(f"Caption {i}: {c}" for i, c in enumerate(captions, 1) if c)
    note = " Charts have no machine-readable copy; read them from the image only." if has_chart else ""
    return CODE_PROMPT.format(claim=claim, captions=caps, tables=frame_text, chart_note=note)


def cells_used(lookups: list[dict] | None, limit: int = 20) -> str:
    """Ô code đã tra, theo NHÃN HÀNG/CỘT của bảng (không phải nhãn đáp án). Khớp lỏng được ghi rõ."""
    lines = []
    for lk in (lookups or [])[:limit]:
        loose = ""
        if lk["match"] == "loose":
            how = ("row and column swapped" if lk.get("swapped") else
                   "row found by a text cell, not by its label" if lk.get("row_by_text") else "partial label match")
            loose = f" (asked for row {lk['asked_row']!r}, column {lk['asked_col']!r}; {how})"
        lines.append(f"- {lk['table']} row {lk['row']!r}, column {lk['col']!r} = {lk['value']}{loose}")
    if lookups and len(lookups) > limit:
        lines.append(f"- ... {len(lookups) - limit} more")
    return "\n".join(lines) or "- (none recorded)"


def evidence_block(mode: str, *, result: dict | None = None, code: str | None = None,
                   lookups: list[dict] | None = None) -> str | None:
    """Khối chèn vào prompt lượt 2; None nếu không có gì đáng chèn."""
    if mode == "exec":
        return EXEC_BLOCK.format(cells=cells_used(lookups),
                                 result=json.dumps(result, ensure_ascii=False, indent=1)) if result else None
    if mode == "noexec":
        # đối chứng: cùng tập claim với POT (chỉ khi lượt chạy code cho kết quả không rỗng), chỉ bỏ phần kết quả
        return NOEXEC_BLOCK.format(code=code) if code and result else None
    raise ValueError(f"mode lạ: {mode}")


def insert_block(img_text: str, block: str) -> str:
    """Chèn ngay trước phần hướng dẫn ("Your task..." / "You will be provided...") của prompt gốc."""
    for a in _ANCHORS:
        i = img_text.find(a)
        if i >= 0:
            return img_text[:i] + "\n\n" + block + img_text[i:]
    return img_text.rstrip() + "\n\n" + block + "\n"


REPAIR_SUFFIX = """

Your previous program for this claim {problem}.
Previous program:
```python
{code}
```
{error}Write a corrected program. Use only the row and column labels listed above, or find(table, value) with a number you read in the image. Only the math and statistics modules are available.
Answer with one ```python code block and nothing else."""


def repair_prompt(code_prompt_text: str, attempt: dict) -> str:
    """Lượt tự sửa (một lần): prompt viết code ban đầu + code cũ + lỗi (kèm nhãn ứng viên nếu tra sai)."""
    if not attempt.get("code"):
        problem, err = "did not contain a Python code block", ""
    elif not attempt.get("exec_ok"):
        problem, err = "failed when it was run", f"Error: {attempt.get('error')}\n"
    else:
        problem, err = "ran but stored no looked-up value in result (it must look up at least one table value)", ""
    return code_prompt_text + REPAIR_SUFFIX.format(problem=problem, code=attempt.get("code") or "(none)", error=err)
