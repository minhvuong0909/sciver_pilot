"""PoT v2, bước 1: model chỉ KHAI BÁO số trong claim, ô bảng cần tra và loại so sánh (JSON). Không tính, không kết luận.

Thử trên 50 claim trước khi viết phần Python so sánh: configs/experiments/pot_declare_50.yaml, scripts/pot_declare.py.
"""

from __future__ import annotations

import json
import re

from sciverx.pot.sandbox import run_code
from sciverx.pot.table_frame import describe

PROMPT_ID = "pot_declare_v2"  # v2: thêm mục Rules và ví dụ "from ... to ...", sửa từ 36 claim thử
# loại so sánh → (số ô ít nhất, số ô nhiều nhất, có cần số trong claim không)
KINDS = {"value": (1, 1, True), "difference": (2, 2, True), "percent_change": (2, 2, True), "ratio": (2, 2, True),
         "greater": (2, 2, False), "less": (2, 2, False), "equal": (2, 2, False),
         "highest": (1, 40, False), "lowest": (1, 40, False)}
BOUNDS = ("exact", "about", "more_than", "less_than")

PROMPT = """Claim: {claim}
{captions}

You are given the table image(s) above and a machine-readable copy of each table, whose labels are listed below.
Do NOT decide whether the claim is true and do NOT calculate anything. Only declare which table cells must be looked up and how they must be compared in order to check the claim. A program will do the lookup and the arithmetic afterwards.
The claim may be wrong. Copy its numbers exactly as the claim states them, even if the table shows other numbers.

Tables (labels exactly as in the machine-readable copy):
{tables}

Split the claim into every separate statement that the table can check, and write one entry in "checks" for each:
- "part": the words of the claim being checked.
- "kind": one of
  "value": cell A equals the claimed number;
  "difference": A - B in the units of the table (points, seconds, ...);
  "percent_change": relative change from B to A, in percent of B;
  "ratio": A divided by B ("N times");
  "greater" / "less" / "equal": A compared with B, when the claim gives no number;
  "highest" / "lowest": A is the best or worst of several cells.
- "claimed": one plain number that the claim states for this statement (write 2600, not 2.6K), or null if it states none.
- "bound": "exact", "about", "more_than" or "less_than", following the wording of the claim.
- "cells": the cells, A first and then B, each as {{"table": ..., "row": ..., "col": ..., "value": the number you read in the image}}. Use the row and column labels listed above.
- "among": only for "highest" / "lowest" with a single cell: "column" if A is compared with all rows of its column, "row" if with all columns of its row. To compare with only some cells, list A first and then those cells.
Put every statement that cannot be checked this way (explanations, averages, information that is not in the table) in "cannot_check" as a short text.

Rules:
- "value" has exactly ONE cell and one number. A statement with two numbers, such as "from 40 to 52" or "52 vs 40", needs one "value" entry for each number.
- "difference", "percent_change", "ratio", "greater", "less" and "equal" have exactly TWO different cells. If the table itself already prints the gain or the percentage in one cell, use "value" with that cell.
- "kind" must be one of the nine words above, never null and never "cannot_check". A statement that fits none of them goes only in the "cannot_check" list, as text, not in "checks".

Example of the format (invented table, do not copy its content):
Claim: "Alpha scores 71.5 on Dev, over 3 points more than Beta, rises from 71.5 on Dev to 74 on Test, and is the fastest model because it is small."
{{"checks": [
 {{"part": "Alpha scores 71.5 on Dev", "kind": "value", "claimed": 71.5, "bound": "exact", "cells": [{{"table": "T1", "row": "Alpha", "col": "Dev", "value": 71.5}}]}},
 {{"part": "over 3 points more than Beta", "kind": "difference", "claimed": 3, "bound": "more_than", "cells": [{{"table": "T1", "row": "Alpha", "col": "Dev", "value": 71.5}}, {{"table": "T1", "row": "Beta", "col": "Dev", "value": 69.0}}]}},
 {{"part": "from 71.5 on Dev", "kind": "value", "claimed": 71.5, "bound": "exact", "cells": [{{"table": "T1", "row": "Alpha", "col": "Dev", "value": 71.5}}]}},
 {{"part": "to 74 on Test", "kind": "value", "claimed": 74, "bound": "exact", "cells": [{{"table": "T1", "row": "Alpha", "col": "Test", "value": 73.8}}]}},
 {{"part": "is the fastest model", "kind": "lowest", "claimed": null, "bound": "exact", "cells": [{{"table": "T1", "row": "Alpha", "col": "Time (s)", "value": 12}}], "among": "column"}}],
 "cannot_check": ["because it is small"]}}

Answer with one JSON object in this format and nothing else."""


def declare_prompt(claim: str, captions: list[str], frames: list[dict]) -> str:
    caps = "\n".join(f"Caption {i}: {c}" for i, c in enumerate(captions, 1) if c)
    tables = "\n".join(describe(f) for f in frames).replace(" (use is_bold)", "")
    return PROMPT.format(claim=claim, captions=caps, tables=tables)


def _number(x):
    """Số trong JSON; nhận cả chuỗi như "8.1%" hay "1,200". None nếu không phải một con số."""
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, (int, float)):
        return x
    m = re.fullmatch(r"[~≈+]?\s*([-−]?\d[\d,]*\.?\d*(?:e[-+]?\d+)?)\s*(?:%|x|×|times|points?)?", str(x).strip(), re.I)
    return float(m.group(1).replace(",", "").replace("−", "-")) if m else None


def parse_declaration(text: str) -> tuple[dict | None, str | None]:
    """(khai báo đã chuẩn hóa, None) hoặc (None, lý do hỏng). Không sửa hộ model: thiếu hay lạ là hỏng."""
    raw = text or ""
    a, b = raw.find("{"), raw.rfind("}")
    try:
        d = json.loads(raw[a:b + 1]) if 0 <= a < b else None
    except json.JSONDecodeError as exc:
        return None, f"JSON hỏng: {exc.msg}"
    if not isinstance(d, dict) or not isinstance(d.get("checks"), list):
        return None, "không có JSON với mục checks"
    skipped = d.get("cannot_check") or []
    skipped = [str(s) for s in skipped] if isinstance(skipped, list) else [str(skipped)]
    out = []
    for i, c in enumerate(d["checks"], 1):
        if not isinstance(c, dict) or c.get("kind") not in KINDS:
            return None, f"ý {i}: loại so sánh lạ {c.get('kind') if isinstance(c, dict) else c!r}"
        lo, hi, need = KINDS[c["kind"]]
        cells = c.get("cells")
        if not isinstance(cells, list) or not lo <= len(cells) <= hi:
            return None, f"ý {i}: {c['kind']} cần {lo if lo == hi else f'{lo} đến {hi}'} ô"
        if not all(isinstance(x, dict) and all(str(x.get(k) or "").strip() for k in ("table", "row", "col")) for x in cells):
            return None, f"ý {i}: ô thiếu table, row hoặc col"
        claimed = _number(c.get("claimed"))
        if need and claimed is None:
            return None, f"ý {i}: {c['kind']} thiếu số của claim"
        bound = c.get("bound") or "exact"
        if bound not in BOUNDS:
            return None, f"ý {i}: bound lạ {bound!r}"
        among = c.get("among") if c["kind"] in ("highest", "lowest") and len(cells) == 1 else None
        if c["kind"] in ("highest", "lowest") and len(cells) == 1 and among not in ("column", "row"):
            return None, f"ý {i}: {c['kind']} thiếu among"
        out.append({"part": str(c.get("part") or ""), "kind": c["kind"], "claimed": claimed, "bound": bound, "among": among,
                    "cells": [{"table": str(x["table"]), "row": str(x["row"]), "col": str(x["col"]),
                               "value": _number(x.get("value"))} for x in cells]})
    if not out and not skipped:
        return None, "khai báo rỗng"
    return {"checks": out, "cannot_check": skipped}, None


def resolve_cells(decl: dict, frames: list[dict]) -> str | None:
    """Tra từng ô bằng đúng luật của sandbox PoT và ghi `found` vào ô. Trả lý do nếu có ô không tra được."""
    for i, c in enumerate(decl["checks"], 1):
        for x in c["cells"]:
            r = run_code(f"result = {{'v': cell_text({x['table']!r}, {x['row']!r}, {x['col']!r})}}", frames)
            if not r.ok or not r.lookups:
                return f"ý {i}: không tra được ô {x['table']} / {x['row']} / {x['col']}"
            hit = r.lookups[0]
            x["found"] = {k: hit[k] for k in ("row", "col", "value", "match")}
    return None
