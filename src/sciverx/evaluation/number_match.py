"""Số trong claim có XUẤT HIỆN ở một nguồn dạng chữ hay không (stage compare-log).

Chỉ trả lời "có thấy số đó không". Cùng một số có thể thuộc dòng, cột hay mô hình khác, nên kết quả KHÔNG nói claim
đúng hay sai. Số trong nguồn chỉ được đọc thành giá trị khi viết thuần ("92.4", "1,234", "-0.5", "12%", "3x").
Dạng khác ("1.2M", "10^{-3}", "Gemini-1.5") chỉ so nguyên chuỗi: m5_numeric.parse.cell_number đọc sai các dạng này.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from functools import lru_cache

from sciverx.m5_numeric.parse import _SCALE, quantities, to_decimal

EXACT, ROUNDED, NOT_FOUND, NO_SOURCE = "exact", "rounded", "not_found", "no_source"
MAX_HITS = 3

# Trước số: không dính chữ, dấu chấm, ^, {, hay dấu trừ nối từ; "0.35-0.37" thì được vì trước dấu nối là chữ số.
_BEFORE = r"(?:(?<![\w.^{+\-−–])|(?<=\d[-−–+]))"
# Sau số: không dính chữ (trừ đơn vị x, ms, s), phần thập phân, số mũ, hay hệ số nghìn/triệu/tỉ.
_AFTER = (r"(?!\.\d|,\d{3}|\s*[\^]|\s*(?:[×x·*]|\\times|\\cdot)\s*10\b|\s*(?:[kKMB]|thousand|million|billion)\b)"
          r"(?=(?:x|ms|s)\b|[^\w{]|$)")
_PLAIN = re.compile(_BEFORE + r"(?P<num>[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)" + _AFTER)
_CHUNK = re.compile(r"\S*\d\S*(?:\s(?:[kKMB]|thousand|million|billion)\b)?")
_EDGE = "()[],.;:*|\"'“”‘’`$~≈<>=?!"


@dataclass
class ClaimNumber:
    text: str                       # như viết trong claim
    context: str                    # đoạn chữ quanh số
    value: Decimal | None           # None: dạng lạ, chỉ so nguyên chuỗi
    step: Decimal                   # đơn vị của chữ số cuối, để làm tròn số trong nguồn
    keys: set[str] = field(default_factory=set)    # nguyên chuỗi, chỉ cho dạng lạ và số kèm hệ số ("1.2M")


@dataclass
class Hit:
    status: str
    value: str
    where: str
    start: int
    end: int


def _key(text: str) -> str:
    return re.sub(r"\s+", "", text.strip(_EDGE + " "))


def claim_numbers(text: str) -> list[ClaimNumber]:
    out = []
    for q in quantities(text, skip_years=False):
        chunk = next((m.group() for m in _CHUNK.finditer(text) if m.start() <= q.start < m.end()), q.text)
        # số thuần, hoặc số kèm hệ số đọc chắc được ("1.2M", "1.2 million") mà không dính chữ phía trước
        plain = any(m.start() <= q.start < m.end() for m in _PLAIN.finditer(text))
        scaled = q.scale is not None and not re.search(r"[\w.^{+\-−–]$", text[:q.start])
        value = q.value if plain or scaled else None
        step = Decimal(1).scaleb(-q.precision_decimals) * (_SCALE[q.scale] if q.scale else 1)
        a, b = max(0, q.start - 40), min(len(text), q.end + 40)
        keys = {_key(q.text)} if scaled else set() if plain else {_key(chunk)}
        if value is None and any(n.keys == keys for n in out):     # "10^{-3}" là một số, không phải hai
            continue
        out.append(ClaimNumber(text=q.text if value is not None else chunk.strip(_EDGE),
                               context=" ".join(text[a:b].split()), value=value, step=step, keys=keys - {""}))
    return out


@lru_cache(maxsize=512)
def _scan(text: str) -> tuple[list, list]:
    """Tách một nguồn một lần cho mọi số của claim: số thuần (chữ, giá trị, đầu, cuối) và các chuỗi còn lại có chữ số."""
    plain = [(m.group("num"), to_decimal(m.group("num")), m.start(), m.end()) for m in _PLAIN.finditer(text)]
    chunks, i = [], 0
    for m in _CHUNK.finditer(text):
        while i < len(plain) and plain[i][3] <= m.start():
            i += 1
        if i == len(plain) or plain[i][2] >= m.end():
            chunks.append((_key(m.group()), m.group().strip(_EDGE), m.start(), m.end()))
    return plain, chunks


def _rounds_to(v: Decimal, num: ClaimNumber) -> bool:
    try:
        return (v / num.step).quantize(Decimal(1), rounding=ROUND_HALF_UP) * num.step == num.value
    except InvalidOperation:             # số dài quá độ chính xác của Decimal
        return False


def find(num: ClaimNumber, entries: list[tuple[str, str]], limit: int | None = MAX_HITS) -> list[Hit]:
    """entries = [(vị trí, chữ)]. Có chỗ đúng hệt thì chỉ trả các chỗ đúng hệt; không thì các chỗ khớp khi làm tròn."""
    exact, rounded = [], []
    for where, text in entries:
        plain, chunks = _scan(text or "")
        for shown, v, a, b in plain if num.value is not None else ():
            if v is None:
                continue
            if v == num.value:
                exact.append(Hit(EXACT, shown, where, a, b))
            elif _rounds_to(v, num):
                rounded.append(Hit(ROUNDED, shown, where, a, b))
        exact += [Hit(EXACT, shown, where, a, b) for key, shown, a, b in chunks if key in num.keys]
    hits = exact or rounded
    return hits if limit is None else hits[:limit]


def cell_text(num: ClaimNumber, entries: list[tuple[str, str]] | None) -> str:
    """Một ô của numbers.csv. entries None: chưa có log (ô trống); []: claim không có nguồn này."""
    if entries is None:
        return ""
    if not entries:
        return NO_SOURCE
    hits = find(num, entries)
    return f"{hits[0].status}: " + "; ".join(f"{h.value} @ {h.where}" for h in hits) if hits else NOT_FOUND


def status_of(cell: str) -> str:
    return cell.split(":", 1)[0]
