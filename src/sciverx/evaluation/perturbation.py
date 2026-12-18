"""Phân loại chỗ bị sửa trong claim sai (Refuted) của SciVer, chỉ dùng để phân tích.

Claim sai = `perturbed_statement`, sinh ra bằng cách sửa `origin_statement`. So hai câu theo từ:
- `kind`: các đoạn bị đổi có số không:
    numeric   — mọi đoạn đổi đều có chữ số (đổi con số),
    mixed     — có đoạn có số và đoạn không có số,
    text      — không đoạn nào có số (đổi chữ: hướng so sánh, đối tượng, diễn giải),
    rewrite   — hai câu giống nhau dưới 50% (viết lại gần hết, không tách được chỗ sửa).
- `where`: các đoạn bị đổi nằm ở đâu so với mệnh đề diễn giải (bắt đầu từ từ nối như "suggesting",
  "indicating", "due to", "because", "thanks to"):
    fact           — mọi đoạn đổi nằm trước từ nối (phần dữ kiện),
    interpretation — mọi đoạn đổi nằm sau từ nối (chỉ phần diễn giải bị sửa),
    both           — có cả hai,
    no_clause      — câu không có mệnh đề diễn giải.

Không bao giờ đưa vào model: đây là đáp án của dataset.
"""

from __future__ import annotations

import difflib
import re

_TOKEN = re.compile(r"\w+(?:[.,]\d+)*%?|[^\w\s]")
_DIGIT = re.compile(r"\d")
MARKERS = ("suggesting", "suggests", "indicating", "indicates", "demonstrating", "demonstrates", "showing that",
           "implying", "implies", "due to", "because", "thanks to", "reflecting", "reflects", "highlighting",
           "highlights", "underscoring", "underscores", "confirming", "confirms", "revealing", "reveals",
           "attributable to", "owing to", "which means", "meaning that", "likely because", "as a result",
           "illustrating", "illustrates", "hence", "thus", "therefore", "consistent with", "supporting",
           "signifying", "emphasizing", "pointing to", "evidencing", "showcasing", "exposing")


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text or "")


def clause_start(toks: list[str]) -> int | None:
    """Vị trí token đầu tiên của mệnh đề diễn giải trong câu gốc, None nếu không có."""
    low = [t.lower() for t in toks]
    best = None
    for m in MARKERS:
        parts = m.split()
        for i in range(len(low) - len(parts) + 1):
            if low[i:i + len(parts)] == parts:
                best = i if best is None else min(best, i)
                break
    return best


def classify(origin: str, perturbed: str) -> dict:
    a, b = tokens(origin), tokens(perturbed)
    sm = difflib.SequenceMatcher(a=[t.lower() for t in a], b=[t.lower() for t in b], autojunk=False)
    ratio = sm.ratio()
    spans = [(i1, i2, j1, j2) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal"]
    changed = [" ".join(a[i1:i2] + b[j1:j2]) for i1, i2, j1, j2 in spans]
    if not spans:
        kind = "none"
    elif ratio < 0.5:
        kind = "rewrite"
    else:
        has = [bool(_DIGIT.search(c)) for c in changed]
        kind = "numeric" if all(has) else "text" if not any(has) else "mixed"
    cut = clause_start(a)
    if not spans or kind == "rewrite":
        where = "-"
    elif cut is None:
        where = "no_clause"
    else:
        before = any(i1 < cut for i1, i2, _, _ in spans)
        after = any(i2 > cut or (i1 == i2 and i1 >= cut) for i1, i2, _, _ in spans)
        where = "both" if before and after else "interpretation" if after else "fact"
    return {"kind": kind, "where": where, "similarity": round(ratio, 3),
            "changed": [{"from": " ".join(a[i1:i2]), "to": " ".join(b[j1:j2])} for i1, i2, j1, j2 in spans][:8]}
