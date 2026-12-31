"""PoT v3, phần Qwen: chọn ô cho từng số [X] trong claim (chỉ số đang hỏi bị che), bằng cách trả lời MỘT mã trong danh sách.

Đầu tiên Qwen tả số đang hỏi bằng một câu, chỉ từ claim. Rồi hỏi lần lượt: bảng (khi claim có hai bảng) → hàng → cột. Mỗi câu gửi kèm ảnh bảng và bản chữ có gắn mã. Cả quy trình
chạy hai lượt; lượt hai đảo thứ tự bảng, hàng và cột rồi đánh mã lại. Hai lượt ra cùng một ô thì coi là CHẮC, khác nhau thì
không dùng. Model không thấy giá trị thật của số đang hỏi (đã che trong claim), nhãn, hay đáp án.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

from sciverx.llm import LLMRequest
from sciverx.pot.cell_choice import NONE, clean, mask

PROMPT_ID = "cell_pick_v2"
DESCRIBE = """In the claim below from a scientific paper, one number is hidden and written as [{key}]. [#] marks a hidden difference or ratio.

Claim: {claim}

In one short sentence, say exactly what [{key}] measures: which method, model or group it belongs to, which metric, and which dataset, setting or condition. Several items may be compared in the claim; describe only the one that [{key}] belongs to. Do not guess the number."""
HEAD = """You are given {n} from a scientific paper and a claim about it. Codes such as {codes} are labels added to the table text; they do not appear in the image.

{tables}

Claim: {claim}

One number in the claim is hidden and written as [{key}]. [#] marks a hidden difference or ratio.
What [{key}] measures: {what}

Find the cell that reports the value of [{key}]. The row and column must fit the method, metric, dataset and setting of [{key}] itself, not of another item in the claim. The value may also be missing from the table, for example when it comes from the text or from a calculation; then the answer is NONE.
"""
ASK = {"table": "Which table contains the value of [{key}]? Answer with one code: {codes}. Answer NONE if neither table contains it.",
       "row": "Which row of table {table} contains the value of [{key}]? Answer with one row code (R1 to R{n}). Answer NONE if the "
              "table does not contain it.",
       "column": "The value of [{key}] is in row {row} ({row_name}) of table {table}. Which column contains it? Answer with one "
                 "column code (C1 to C{n}). Answer NONE if no column of this row contains it."}


@dataclass
class Item:
    """Một số cần tìm ô. `images`: ảnh JPEG theo thứ tự `frames`."""
    claim_id: str
    key: str
    masked: str
    frames: list[dict]
    captions: list[str]
    images: list[bytes] = field(default_factory=list)
    what: str = ""           # Qwen tự tả số đang hỏi, chỉ từ claim (bước describe)


def hide_one(claim: str, key: str) -> str:
    """Chỉ che số đang hỏi, mọi chỗ khác có cùng giá trị, và các mức chênh. Các số còn lại giữ nguyên vì chúng thường là
    điều kiện để tìm đúng ô ("trained with 700 samples/class")."""
    text, ask, _ = mask(claim)
    value = next(x.value for x in ask if x.key == key)
    for x in ask:
        text = text.replace(f"[{x.key}]", f"[{key}]" if x.value == value else x.text)
    return text


def _cell(text: str) -> str:
    return clean(text or "").replace("|", "/") or "-"


def order(n: int, flipped: bool) -> list[int]:
    return list(range(n))[::-1] if flipped else list(range(n))


def table_text(frame: dict, caption: str, code: str, flipped: bool) -> str:
    """Bảng Markdown có mã hàng R.. và mã cột C.. theo thứ tự đang hiển thị."""
    rows, cols = [order(len(frame[k]), flipped) for k in ("rows", "columns")]
    names = [frame["columns"][j] for j in cols]
    lines = [f"Table {code}: {_cell(caption)}", "| row | " + " | ".join(f"C{j}: {_cell(c)}" for j, c in enumerate(names, 1)) + " |",
             "|" + " --- |" * (len(cols) + 1)]
    for i, k in enumerate(rows, 1):
        r = frame["rows"][k]
        lines.append(f"| R{i}: {_cell(r['label'])} | " + " | ".join(_cell(r["cells"][c]["text"]) for c in names) + " |")
    return "\n".join(lines)


def prompt(it: Item, step: str, flipped: bool, table: int | None = None, row: int | None = None) -> tuple[str, tuple[str, ...], list[bytes]]:
    """(câu hỏi, các mã được phép, ảnh). `table`, `row` là vị trí GỐC đã chọn ở bước trước."""
    shown = order(len(it.frames), flipped)
    if step == "table":
        use, codes = shown, tuple(f"T{i}" for i in range(1, len(shown) + 1)) + (NONE,)
        q = ASK[step].format(key=it.key, codes=" or ".join(codes[:-1]))
    else:
        use, frame = [table], it.frames[table]
        code = f"T{shown.index(table) + 1}"
        n = len(frame["rows" if step == "row" else "columns"])
        codes = tuple(f"{'R' if step == 'row' else 'C'}{i}" for i in range(1, n + 1)) + (NONE,)
        more = {} if step == "row" else {"row": f"R{order(len(frame['rows']), flipped).index(row) + 1}", "row_name": _cell(frame["rows"][row]["label"])}
        q = ASK[step].format(key=it.key, table=code, n=n, **more)
    text = "\n\n".join(table_text(it.frames[k], it.captions[k], f"T{shown.index(k) + 1}", flipped) for k in use)
    head = HEAD.format(n="a table (as an image and as text)" if len(use) == 1 else "two tables (as images, in this order, and as text)",
                       claim=it.masked, tables=text, key=it.key, codes="T1, R1 and C1", what=it.what)
    return head + "\n" + q, codes, [it.images[k] for k in use] if it.images else []


def describe(items: Sequence[Item], ask: Callable[[list[LLMRequest]], list], seed: int = 0) -> None:
    """Bước đầu, chung cho hai lượt: Qwen tả số đang hỏi bằng một câu. Không gửi bảng hay ảnh, nên không thể dò theo con số."""
    reqs = [LLMRequest(prompt=DESCRIBE.format(key=it.key, claim=it.masked), temperature=0.0, seed=seed, max_tokens=96) for it in items]
    for it, resp in zip(items, ask(reqs)):
        it.what = " ".join(resp.text.split())


def pick(items: Sequence[Item], ask: Callable[[list[LLMRequest]], list], flipped: bool, seed: int = 0) -> list[dict]:
    """[{table, row, col, raw}] với vị trí gốc đếm từ 0; row/col/table None khi model trả NONE hoặc mã không hợp lệ."""
    got = [{"table": 0 if len(it.frames) == 1 else None, "row": None, "col": None, "raw": {}, "none": False} for it in items]
    for step, name in (("table", "table"), ("row", "row"), ("column", "col")):
        todo = [(it, g) for it, g in zip(items, got) if not g["none"] and g[name] is None]
        reqs, meta = [], []
        for it, g in todo:
            text, codes, images = prompt(it, step, flipped, g["table"], g["row"])
            reqs.append(LLMRequest(prompt=text, images=images, temperature=0.0, seed=seed, max_tokens=8, choices=codes))
            meta.append((it, g, codes))
        for (it, g, codes), resp in zip(meta, ask(reqs) if reqs else []):
            answer = resp.text.strip()
            g["raw"][step] = answer
            if answer == NONE or answer not in codes:
                g["none"] = True
                continue
            size = len(it.frames) if step == "table" else len(it.frames[g["table"]]["rows" if step == "row" else "columns"])
            g[name] = order(size, flipped)[int(answer[1:]) - 1]
    return got
