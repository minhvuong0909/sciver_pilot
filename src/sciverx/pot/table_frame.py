"""Bảng G1 → khung máy đọc được cho PoT: nhãn hàng, nhãn cột, giá trị số, in đậm.

Khung là dict thuần (JSON được) để đưa vào sandbox chạy ở tiến trình riêng:
    {"id": "T1", "table_id": "3", "caption": ..., "columns": [...],
     "rows": [{"label": ..., "cells": {cột: {"text": ..., "num": float|None, "bold": bool}}}]}

- Nhãn cột: tiêu đề nhiều tầng gộp "Cấp 1 / Cấp 2" (không làm phẳng mất tầng nào).
  Cột đầu tiên là nhãn hàng nên không thành cột dữ liệu.
- Nhãn hàng: ghép các cột nhãn đứng đầu (cột mà phần lớn ô không phải số), vd "Textures / Ours".
- Nhãn rỗng → "C<j>" / "R<i>"; nhãn trùng → thêm " #2", " #3".
- Số: số chính của ô (bỏ "± sai số", %, ký hiệu chú thích); giữ nguyên chữ của ô.
"""

from __future__ import annotations

import re

from sciverx.m5_numeric.parse import cell_number
from sciverx.schemas import TableRecord
from sciverx.tables.grid import build_grid, merged_column_headers

_MARKS = re.compile(r"\s*\[[^\]]*\]\s*$")   # "92.4 [*]" (dấu chú thích sau chuẩn hóa)


def _dedupe(labels: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for lab in labels:
        seen[lab] = seen.get(lab, 0) + 1
        out.append(lab if seen[lab] == 1 else f"{lab} #{seen[lab]}")
    return out


def _num(text: str) -> float | None:
    t = _MARKS.sub("", text or "").strip()
    if not t or not re.search(r"\d", t):
        return None
    d = cell_number(t)
    return float(d) if d is not None else None


def _numeric_text(t: str) -> bool:
    """Ô chủ yếu là số ("92.4", "-1.5 ± 0.2", "12%"), không phải tên có chữ số ("Caltech101", "GPT-4")."""
    letters = sum(ch.isalpha() for ch in t)
    return _num(t) is not None and letters <= 3


def _label_cols(grid, nh: int, max_cols: int = 3) -> int:
    """Số cột nhãn đứng đầu: các cột liền nhau từ trái mà phần lớn ô thân bảng không phải số
    (vd cột dataset rồi cột phương pháp). Ít nhất 1, tối đa `max_cols`, luôn chừa ít nhất 1 cột dữ liệu."""
    k = 0
    for j in range(min(max_cols, grid.n_cols - 1)):
        texts = []
        for r in range(nh, grid.n_rows):
            c = grid.cell_at(r, j)
            t = ((c.text_norm or c.text_raw) if c else "").strip()
            if t:
                texts.append(t)
        if texts and sum(_numeric_text(t) for t in texts) / len(texts) >= 0.5:
            break
        k += 1
    return max(1, k)


def table_frame(rec: TableRecord, frame_id: str) -> dict | None:
    """None nếu bảng không có ô nào (bảng rỗng: PoT bỏ qua, quay về IMG).
    Nhãn hàng = ghép các cột nhãn đứng đầu ("Textures / Ours"); ô cột đầu trống thì mang giá trị của hàng
    trên (nhóm hàng không gộp ô). Cột dữ liệu là các cột còn lại."""
    if not rec.cells:
        return None
    grid = build_grid(rec.cells)
    nh = rec.n_header_rows
    k = _label_cols(grid, nh)
    heads = merged_column_headers(grid, nh) if nh else [""] * grid.n_cols
    cols = _dedupe([h.strip() or f"C{j}" for j, h in enumerate(heads)][k:])
    rows_out, labels, carry = [], [], ""
    for r in range(nh, grid.n_rows):
        parts = []
        for j in range(k):
            c = grid.cell_at(r, j)
            t = ((c.text_norm or c.text_raw) if c else "").strip()
            if j == 0 and k > 1:
                t, carry = (t or carry), (t or carry)
            if t and (not parts or parts[-1] != t):
                parts.append(t)
        labels.append(" / ".join(parts) or f"R{r - nh + 1}")
    labels = _dedupe(labels)
    for i, r in enumerate(range(nh, grid.n_rows)):
        cells = {}
        for j in range(k, grid.n_cols):
            c = grid.cell_at(r, j)
            text = ((c.text_norm or c.text_raw) if c else "").strip()
            cells[cols[j - k]] = {"text": text, "num": _num(text), "bold": bool(c and c.bold)}
        rows_out.append({"label": labels[i], "cells": cells})
    return {"id": frame_id, "table_id": rec.table_id, "caption": rec.caption, "columns": cols, "rows": rows_out,
            "label_columns": k}


def frame_ok(frame: dict | None) -> bool:
    """Dùng được cho PoT: có ít nhất một cột, một hàng và một ô có số."""
    return bool(frame and frame["columns"] and frame["rows"]
                and any(v["num"] is not None for row in frame["rows"] for v in row["cells"].values()))


def describe(frame: dict, max_labels: int = 60, preview_rows: int = 3, preview_cols: int = 6) -> str:
    """Nhãn hàng/cột để model viết code tra ô, kèm vài hàng đầu (nhãn + vài ô) để model biết cột nào là
    nhãn hàng trong bản máy đọc được. Lượt kết luận vẫn đọc giá trị từ ảnh."""
    def show(xs: list[str]) -> str:
        shown = ", ".join(repr(x) for x in xs[:max_labels])
        return shown + (f", ... ({len(xs) - max_labels} more)" if len(xs) > max_labels else "")
    rows = [r["label"] for r in frame["rows"]]
    bold = sum(v["bold"] for r in frame["rows"] for v in r["cells"].values())
    preview = []
    for r in frame["rows"][:preview_rows]:
        cells = list(r["cells"].items())[:preview_cols]
        preview.append(f"    {r['label']!r}: " + ", ".join(f"{c!r}={v['text']!r}" for c, v in cells))
    return (f"{frame['id']} ({frame['caption'][:160].strip() or 'table ' + frame['table_id']})\n"
            f"  columns: [{show(frame['columns'])}]\n  rows: [{show(rows)}]"
            + (f"\n  {bold} cells are in bold (use is_bold)" if bold else "")
            + ("\n  first rows:\n" + "\n".join(preview) if preview else ""))
