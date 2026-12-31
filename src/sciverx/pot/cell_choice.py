"""PoT v3, phần Python: che số trong claim, lập danh sách hàng/cột có mã, lấy số ở ô đã chọn, so, và tìm ngược.

Model (bước sau) chỉ CHỌN mã hàng và mã cột cho từng [X] trong claim đã che số; nó không thấy con số của claim nên không
chép lại được, và không viết tên ô nên không sai định dạng. Mọi phép đọc số và so sánh ở đây là Python.

Phạm vi bản đầu: số là GIÁ TRỊ của một ô ("đạt 93.4"). Mức chênh, tỉ lệ, ngưỡng, số đếm ("cao hơn 5 điểm", "over 60%") được tách ra
và KHÔNG hỏi: kiểm chúng cần hai ô.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal

from sciverx.m5_numeric.tolerance import half_unit

NONE = "NONE"
_NUM = r"\d{1,3}(?:[,\u2009\u202f\u00a0]\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
CLAIM_NUM = re.compile(rf"(?<![\w.\-−–])(?<![A-Za-z]/)(?P<sign>[-−])?(?P<num>{_NUM})(?P<tail>\s?%|\s?(?:[kKMB]|million|billion|thousand)\b)?"
                       r"(?![\w]|\.\d|[-–−][A-Za-z])")
CELL_NUM = re.compile(rf"(?<![\w.])[-−]?(?:{_NUM}|\.\d+)(?:[eE][-+−]?\d+)?(?:\s?[kKMB]\b)?")
SCALE = {"k": 1000, "thousand": 1000, "m": 10**6, "million": 10**6, "b": 10**9, "billion": 10**9}
# số thứ tự, tên mốc, cài đặt ("K=200"), cỡ model ("7B"): không phải số liệu
MODEL_SIZE = re.compile(r"\d+(?:\.\d+)?B$")
ORDINAL = re.compile(r"(?:\b[A-Za-z]\w{0,3}\s?=|\b(?:tables?|figures?|figs?\.?|sections?|eqs?\.?|top|level|layers?|turns?|steps?|"
                     r"epochs?|stage|phase|version|seed)\s*[@~-]?)\s*$", re.I)
DELTA_BEFORE = re.compile(r"(?:\bby|increas\w*|decreas\w*|improv\w*|reduc\w*|drop\w*|gain\w*|gap\w*|margin\w*|difference\w*|"
                          r"rise|rises|declin\w*|outperform\w*|surpass\w*|exceed\w*)(?:\s+(?:of|by|up to|nearly|about|around|over|"
                          r"approximately|roughly|almost|more than|less than|only|a|an|just|is|was))*\s*[~≈+]?\s*$", re.I)
DELTA_AFTER = re.compile(r"^\s*(?:%|percent)?\s*[- ]?(?:percentage[- ]points?|points?|pp\b|times\b|×|x\b|-?fold|"
                         r"(?:%|percent)?\s*(?:higher|lower|more|less|fewer|faster|slower|better|worse|larger|smaller|greater|"
                         r"improvement|increase|decrease|reduction|drop|gain|gap|difference|margin|decline))", re.I)
# "0.016 BLEU improvement", "3.9% “All” accuracy gains": danh từ chỉ mức chênh đứng sau tối đa bốn từ, không qua dấu câu hay số
DELTA_NOUN = re.compile(r"^\s*%?\s*(?:(?!and\b|or\b|vs\b|versus\b|than\b|to\b|for\b|with\b)[^\s\d,.;:()\[\]]+\s+){0,4}"
                        r"(?:improvements?|gains?|increases?|decreases?|reductions?|drops?|uplifts?|speed-?ups?|gaps?|"
                        r"differences?|margins?|declines?|savings?)\b", re.I)
LIST_NEXT = re.compile(rf"^\s*%?\s*(?:,|and|,\s*and|or)\s*(?:{_NUM})", re.I)
COUNT_AFTER = re.compile(r"^\s*(?:[a-z\-]+\s+)?(?:models?|methods?|datasets?|tasks?|benchmarks?|settings?|categories|metrics?|cases|"
                         r"baselines?|languages?|classes|domains?|out of|of the|systems?|columns?|rows?|variants?|shots?)\b", re.I)
QUALIFIER = [("approximately", r"(?:about|around|approximately|approx\.?|roughly|nearly|almost|close to|~|≈|∼)\s*$"),
             ("bound", r"(?:over|above|below|under|at least|at most|up to|exceed\w*|more than|less than|fewer than|>|<|≥|≤)\s*$")]


@dataclass(frozen=True)
class Masked:
    key: str                 # X1, X2…
    text: str                # chuỗi gốc trong claim
    value: Decimal
    half: Decimal            # nửa đơn vị của chữ số cuối claim viết (đã nhân thang k/M/B)
    scaled: bool             # claim viết "40 million", "1.2k"
    qualifier: str           # exact | approximately


def _dec(text: str) -> Decimal:
    return Decimal(re.sub(r"[,\u2009\u202f\u00a0]", "", text).replace("−", "-"))


def mask(claim: str) -> tuple[str, list[Masked], list[tuple[str, str]]]:
    """(claim đã che, các số cần hỏi, [(số bỏ qua, lý do)]). Số bỏ qua cũng bị che thành "[#]" nếu là số liệu
    (mức chênh), để model không suy ra số bị che từ chúng; số thứ tự và số đếm giữ nguyên."""
    out, ask, skip, last = [], [], [], 0
    found = list(CLAIM_NUM.finditer(claim))
    delta = {}
    for m in reversed(found):       # "0.8%, 3.9%, and 3.1% accuracy gains": số trong một dãy theo số cuối dãy
        after = claim[m.end("num"):]
        nxt = LIST_NEXT.match(after)
        delta[m.start()] = bool(DELTA_AFTER.match(after) or DELTA_NOUN.match(after)
                                or nxt and any(s - m.end("num") <= nxt.end() and d for s, d in delta.items() if s > m.start()))
    for m in found:
        before, after, num = claim[max(0, m.start() - 45):m.start()], claim[m.end("num"):], m["num"]
        small = "." not in num and not m["tail"] and "," not in num
        q = next((name for name, pat in QUALIFIER if re.search(pat, before, re.I)), "exact")
        if ORDINAL.search(before) or MODEL_SIZE.match(m.group()):
            why = "so_thu_tu"
        elif small and (1900 <= int(num) <= 2035 or int(num) <= 12 or COUNT_AFTER.match(after)):
            why = "nam_hoac_dem"
        elif delta[m.start()] or DELTA_BEFORE.search(before) or re.search(r"\b(?:another|additional|extra)\s*$", before, re.I):
            why = "muc_chenh"
        elif q == "bound":
            why = "nguong"
        else:
            why = ""
        if why in ("so_thu_tu", "nam_hoac_dem"):
            skip.append((m.group().strip(), why))
            continue
        out.append(claim[last:m.start()])
        last = m.end()
        if why:
            skip.append((m.group().strip(), why))
            out.append("[#]")
            continue
        tail = (m["tail"] or "").strip()
        mult = SCALE.get(tail.lower(), 1)
        ask.append(Masked(f"X{len(ask) + 1}", m.group().strip(), _dec((m["sign"] or "") + num) * mult,
                          half_unit(len(num.split(".")[1]) if "." in num else 0) * mult, mult != 1, q))
        out.append(f"[{ask[-1].key}]")
    return "".join(out) + claim[last:], ask, skip


_LATEX = [(re.compile(r"\\(?:text|mathrm|mathbf|textbf|textit|mathit|mathcal|emph|operatorname)\s*\{([^{}]*)\}"), r"\1"),
          (re.compile(r"[_^]\{([^{}]*)\}"), r" \1"), (re.compile(r"\\(?:uparrow|downarrow|rightarrow|leftarrow)"), ""),
          (re.compile(r"\\([A-Za-z]+)"), r"\1"), (re.compile(r"[${}\\]|[↑↓†‡]"), "")]


def clean(label: str) -> str:
    for pat, new in _LATEX:
        label = pat.sub(new, label)
    return " ".join(label.split())


def options(frame: dict) -> tuple[dict[str, str], dict[str, str]]:
    """({mã hàng: tên}, {mã cột: tên}) theo thứ tự trong bảng; mã gắn với vị trí nên trùng tên vẫn phân biệt được."""
    return ({f"R{i}": clean(r["label"]) for i, r in enumerate(frame["rows"], 1)},
            {f"C{j}": clean(c) for j, c in enumerate(frame["columns"], 1)})


def cell_values(text: str) -> list[Decimal]:
    """Mọi số trong ô ("92.4/90.1", "93.2 ± 0.4", "1.2k"); sai số sau ± bị bỏ."""
    out = []
    for m in CELL_NUM.finditer(re.sub(r"(?:±|\+/-|\\pm)\s*[\d.]+", " ", text or "")):
        t = m.group().strip()
        mult = SCALE.get(t[-1].lower(), 1)
        out.append(_dec(t[:-1].strip() if mult != 1 else t) * mult)
    return out


def fits(x: Masked, v: Decimal) -> str:
    """khop | gan | lech. Làm tròn theo số chữ số claim viết; tỉ lệ 0–1 trong bảng so được với % trong claim.
    Claim viết "40 million" còn cột ghi theo nghìn hay triệu: so cả hai thang. `gan`: lệch ít → không kết luận, để bản
    chỉ ảnh quyết định."""
    best = "lech"
    cands = {v, abs(v)} | ({v * 100} if abs(v) <= 1 else set()) | ({v * 1000, v * 10**6} if x.scaled else set())
    for cand in cands:
        d = abs(cand - x.value)
        if d <= x.half * (10 if x.qualifier == "approximately" else 1):
            return "khop"
        if d <= max(x.half * 10, abs(x.value) * Decimal("0.02")):
            best = "gan"
    return best


def cell(frame: dict, row: str, col: str) -> str | None:
    try:
        i, j = int(row[1:]) - 1, int(col[1:]) - 1
        return frame["rows"][i]["cells"][frame["columns"][j]]["text"] if min(i, j) >= 0 else None
    except (ValueError, IndexError, KeyError):
        return None


def judge(x: Masked, frame: dict, row: str, col: str) -> str:
    """khop | gan | lech | khong_ro (chọn NONE, mã sai, hoặc ô không có số)."""
    vals = cell_values(cell(frame, row, col) or "") if NONE not in (row, col) else []
    if not vals:
        return "khong_ro"
    got = {fits(x, v) for v in vals}
    return next(k for k in ("khop", "gan", "lech") if k in got)


def locate(x: Masked, frames: list[dict]) -> list[tuple[str, str, str]]:
    """Tìm ngược: mọi ô khớp số của claim → [(mã bảng, mã hàng, mã cột)]."""
    return [(f["id"], f"R{i}", f"C{j}") for f in frames for i, r in enumerate(f["rows"], 1)
            for j, c in enumerate(f["columns"], 1) if any(fits(x, v) == "khop" for v in cell_values(r["cells"][c]["text"]))]
