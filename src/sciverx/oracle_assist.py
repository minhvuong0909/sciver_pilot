"""X5 — M4 + M5 (+ máy tính) trên nền S-oracle, giữ nguyên 4 prompt SciVer.

X5 là một điều kiện riêng của verifier, chạy cạnh IMG và G1 trong cùng lượt: bảng dạng chữ G1 cộng
khối ghi chú ngay dưới bảng. So X5 với G1 tách đúng phần đóng góp của khối ghi chú.

Khác S-align4/S-align45 (đứng trên bằng chứng do M3 tìm, prompt unified_v1*):
- Ứng viên cho M4 là đúng các bảng bằng chứng mà code gốc SciVer đưa vào
  (OracleEvidenceLocator.visual_items), dạng chữ của điều kiện đang chạy (G1...).
- M5 dựng NumericCheck từ các ô M4 chọn; nếu bật máy tính thì Python tính kết quả.
- Kết quả chỉ được ghi vào PHẦN BẰNG CHỨNG, ngay dưới khối bảng, trước prompt gốc.
  Câu lệnh của prompt (sciver_p*_text) không đổi một chữ.

Khối ghi chú chỉ chứa giá trị lấy từ bảng và phép tính trên các giá trị đó:
không chép số của claim, không so với claim, không có kết luận. Ngoài calculator.compute
(hiệu điểm %, thay đổi tương đối, tỷ số, trung bình, tổng), X5 thêm hai phép chỉ dựa vào bảng:
hiệu giữa hai ô khi claim so sánh, và giá trị lớn nhất/nhỏ nhất của cột khi claim nói
"cao nhất/tốt nhất/mọi" (chỉ khi tập so sánh đầy đủ). Không nói bên nào "tốt hơn".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from typing import Callable

from sciverx.llm import LLMClient
from sciverx.m4_align.align import AlignResult, Candidate, align_claims
from sciverx.m5_numeric.calculator import with_computed
from sciverx.m5_numeric.parse import cell_number
from sciverx.m5_numeric.relations import TableContext, build_checks
from sciverx.schemas import (AlignedEvidence, CellRef, ClaimInput, NumericCheck, Operand, OracleEvidenceLocator,
                             TableRecord)

CELLS_LABEL = "Relevant table cells:"
COMPUTED_LABEL = "Computed from the table values above:"
# X5IC_ROUND: đặt trước khối ghi chú. Ba dòng đầu chặn bác oan, hai dòng cuối chặn bỏ lọt; không nêu số hay câu của claim.
ROUND_PREFIX = """These notes are partial and were extracted automatically. The image is the primary evidence.
- If a value is not in the notes, look for it in the image, caption and context. Its absence from the notes is not evidence for or against the claim.
- Values that agree after rounding are consistent. A range such as "(0.35 to 0.37, inputs are rounded)" shows how far a computed value can move because the table values are rounded.
- Chart values are estimates. Do not decide from a small gap between the claim and an estimate; check the chart.
- A close number alone does not support the claim: the row, column, method, dataset and condition must also match.
- A clearly different value, the opposite direction or a wrong ranking contradicts the claim."""
NOTES_VERSION = 2   # 2: bỏ ô rỗng, ô không tiêu đề, phép tính trên 1 ô (19/12/2026)


@dataclass
class AssistResult:
    claim_id: str
    notes: str = ""                      # khối chèn vào phần bằng chứng ("" = không chèn gì)
    notes_round: str = ""                # cùng ô, cùng phép tính, kèm khoảng do làm tròn (X5IC_ROUND)
    align_status: str = "skipped"
    n_cells: int = 0
    n_checks: int = 0
    n_computed: int = 0
    errors: list[str] = field(default_factory=list)
    # Bản có cấu trúc của ghi chú, chỉ để ghi log (sciverx.evaluation.compare_log); không vào prompt hay meta()
    cells: list[dict] = field(default_factory=list)
    checks: list[dict] = field(default_factory=list)

    def meta(self) -> dict:
        return {"assist": "x5", "notes_version": NOTES_VERSION, "align_status": self.align_status, "n_cells": self.n_cells,
                "n_checks": self.n_checks, "n_computed": self.n_computed, "errors": self.errors[:3]}


def oracle_candidates(loc: OracleEvidenceLocator, tables: dict[str, TableRecord]) -> list[Candidate]:
    """Các bảng bằng chứng của code gốc (theo thứ tự item), chỉ bảng có ô."""
    out = []
    for k, v in enumerate(loc.visual_items, 1):
        rec = tables.get(v["item_id"]) if v["item_type"] == "table" else None
        if rec is not None and rec.cells:
            out.append(Candidate(f"table:{v['item_id']}", k, table=rec))
    return out


def _headers(row: str | None, col: str | None) -> str:
    """Tên ô từ tiêu đề dòng và cột; bỏ phần rỗng (không in "C /  = …")."""
    return " / ".join(h.strip() for h in (row or "", col or "") if h and h.strip())


def _cell_lines(evidence: list[AlignedEvidence]) -> list[str]:
    """Một dòng cho mỗi ô M4 chọn. Bỏ ô rỗng (không có giá trị) và ô không có cả tiêu đề dòng lẫn cột:
    các dòng đó không cho model thêm thông tin, chỉ gây nhiễu (lượt X5I 19/12: 70/413 claim có dòng như vậy)."""
    lines, seen = [], set()
    for e in evidence:
        pid = e.evidence_id.split(":", 1)[1]
        for c in e.cells:
            key = (c.table_record_id, c.cell_id)
            value, name = (c.text_norm or c.text_raw or "").strip(), _headers(c.row_header, c.col_header)
            if key in seen or not value or not name:
                continue
            seen.add(key)
            lines.append(f"- Table {pid}: {name} = {value}")
    return lines


def _decimals(text: str) -> int:
    m = re.search(r"\.(\d+)", text)
    return len(m.group(1)) if m else 0


def _fmt(value: Decimal, places: int) -> str:
    """Làm tròn tới `places` chữ số thập phân, bỏ số 0 thừa (1.6502 → "1.65", 1.50 → "1.5")."""
    q = value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    out = format(q, "f")
    return out.rstrip("0").rstrip(".") if "." in out else out


def _places(ops: list[Operand]) -> int:
    """Độ chính xác hiển thị: số chữ số thập phân lớn nhất của toán hạng + 2."""
    return max((_decimals(o.value_text) for o in ops), default=0) + 2


def _label(op: Operand) -> str:
    ref = op.ref
    return (_headers(ref.row_header, ref.col_header) or op.value_text) if isinstance(ref, CellRef) else op.value_text


_PAIR_RELATIONS = ("percentage_point_diff", "relative_change", "comparison", "ratio_multiple")


_ROUNDED_CELL = re.compile(r"[-+−]?\d[\d,]*\.\d+\s*%?(?:\s*(?:±|\+/-)\s*[\d.]+\s*%?)?")


def _half_unit(op: Operand) -> Decimal | None:
    """Nửa đơn vị của chữ số cuối ("0.36" → 0.005). None khi không chắc ô đã làm tròn (số nguyên có thể là số đếm chính
    xác) hoặc ô không phải số thập phân thuần ("1.2M", "10^{-3}"): khi đó không in khoảng."""
    text = op.value_text.strip()
    if not _ROUNDED_CELL.fullmatch(text):
        return None
    return Decimal(5).scaleb(-_decimals(text) - 1)


def _ranged(line: str, lo: Decimal, hi: Decimal, places: int) -> str:
    """Thêm khoảng do làm tròn vào cuối dòng; làm tròn ra ngoài để khoảng không hẹp hơn thực tế."""
    step = Decimal(1).scaleb(-places)
    a, b = (_fmt(v.quantize(step, rounding=r), places) for v, r in ((lo, ROUND_FLOOR), (hi, ROUND_CEILING)))
    return f"{line} ({a} to {b}, inputs are rounded)"


def _calc_line(c: NumericCheck, ranges: bool = False) -> str | None:
    """Phép không phụ thuộc thứ tự ô (trung bình, tổng) của máy tính M5, làm tròn cho dễ đọc; cần ≥ 2 ô."""
    if not c.computed or c.relation in _PAIR_RELATIONS:
        return None
    if len(c.evidence_operands) < 2:   # "mean of 1 values = x" chỉ lặp lại giá trị ô
        return None
    value, places = Decimal(c.computed["value"]), _places(c.evidence_operands)
    halves = [_half_unit(o) for o in c.evidence_operands]
    if ranges and None not in halves:
        width = sum(halves) / (len(halves) if c.relation == "average" else 1)
        shown = places - 2 if c.relation == "sum" else places - 1       # tổng: như ô trong bảng; trung bình: thêm một chữ số
        return _ranged(f"- {c.computed['formula']} = {_fmt(value, shown)}", value - width, value + width, places - 1)
    return f"- {c.computed['formula']} = {_fmt(value, places)}"


def _pair_lines(c: NumericCheck, ranges: bool = False) -> list[str]:
    """Hiệu, thay đổi tương đối, tỉ số giữa ĐÚNG hai ô số, không theo thứ tự ô.

    Máy tính M5 lấy mốc theo thứ tự ô M4 trả về ((v1 - v0) / v0), nên có thể sai mốc hoặc sai dấu.
    Ở đây luôn lấy lớn trừ nhỏ, và ghi thay đổi tương đối theo CẢ HAI mốc; model tự chọn mốc đúng
    với claim. Hơn hai ô thì không tính gì (chỉ liệt kê ô), để không chọn bừa một cặp."""
    if c.relation not in _PAIR_RELATIONS:
        return []
    ops = [o for o in c.evidence_operands if o.value is not None]
    if len(ops) != 2:
        return []
    hi, lo = sorted(ops, key=lambda o: Decimal(o.value), reverse=True)
    vh, vl, places = Decimal(hi.value), Decimal(lo.value), _places(ops)
    a, b = f"{_label(hi)} ({hi.value_text})", f"{_label(lo)} ({lo.value_text})"
    eh, el = (_half_unit(hi), _half_unit(lo)) if ranges else (None, None)
    if eh is not None and el is not None and vl - el > 0:
        lines = [_ranged(f"- {a} - {b} = {_fmt(vh - vl, places - 2)}", vh - vl - eh - el, vh - vl + eh + el, places - 1)]
        small, big = (vh - eh) / (vl + el), (vh + eh) / (vl - el)       # tỉ số nhỏ nhất và lớn nhất
        if c.relation in ("relative_change", "percentage_point_diff"):
            lines.append(_ranged(f"- ({hi.value_text} - {lo.value_text}) / {lo.value_text} * 100 = {_fmt((vh - vl) / vl * 100, 2)}",
                                 (small - 1) * 100, (big - 1) * 100, 2))
            lines.append(_ranged(f"- ({hi.value_text} - {lo.value_text}) / {hi.value_text} * 100 = {_fmt((vh - vl) / vh * 100, 2)}",
                                 (1 - 1 / small) * 100, (1 - 1 / big) * 100, 2))
        if c.relation == "ratio_multiple":
            lines.append(_ranged(f"- {hi.value_text} / {lo.value_text} = {_fmt(vh / vl, 2)}", small, big, 2))
        return lines
    lines = [f"- {a} - {b} = {_fmt(vh - vl, places)}"]
    if c.relation in ("relative_change", "percentage_point_diff") and vl != 0 and vh != 0:
        lines.append(f"- ({hi.value_text} - {lo.value_text}) / {lo.value_text} * 100 = {_fmt((vh - vl) / vl * 100, 2)}")
        lines.append(f"- ({hi.value_text} - {lo.value_text}) / {hi.value_text} * 100 = {_fmt((vh - vl) / vh * 100, 2)}")
    if c.relation == "ratio_multiple" and vl != 0:
        lines.append(f"- {hi.value_text} / {lo.value_text} = {_fmt(vh / vl, 2)}")
    return lines


def _extremum_line(c: NumericCheck) -> str | None:
    """extremum / universal với tập so sánh đầy đủ: giá trị lớn nhất và nhỏ nhất của cột."""
    if c.relation not in ("extremum", "universal") or c.comparison_set_status != "complete":
        return None
    vals = [(cell_number(r.text_norm or r.text_raw), r) for r in c.comparison_set]
    vals = [(v, r) for v, r in vals if v is not None]
    if len(vals) < 2:
        return None
    (vmax, rmax), (vmin, rmin) = max(vals, key=lambda x: x[0]), min(vals, key=lambda x: x[0])
    col = rmax.col_header
    return (f"- Column \"{col}\" ({len(vals)} rows): highest = {rmax.row_header} ({rmax.text_norm or rmax.text_raw}); "
            f"lowest = {rmin.row_header} ({rmin.text_norm or rmin.text_raw})")


def _computed_lines(checks: list[NumericCheck], ranges: bool = False) -> list[str]:
    lines, seen = [], set()
    for c in checks:
        for line in [_calc_line(c, ranges), *_pair_lines(c, ranges), _extremum_line(c)]:
            if line and line not in seen:
                seen.add(line)
                lines.append(line)
    return lines


def render_notes(evidence: list[AlignedEvidence], checks: list[NumericCheck], ranges: bool = False) -> str:
    cells = _cell_lines(evidence)
    if not cells:
        return ""
    parts = [CELLS_LABEL, *cells]
    computed = _computed_lines(checks, ranges)
    if computed:
        parts += [COMPUTED_LABEL, *computed]
    return "\n".join(parts)


def _cell_log(evidence: list[AlignedEvidence]) -> list[dict]:
    return [{"table_id": e.evidence_id.split(":", 1)[1], "table_record_id": c.table_record_id, "cell_id": c.cell_id,
             "row_header": c.row_header, "col_header": c.col_header, "text_raw": c.text_raw, "text_norm": c.text_norm}
            for e in evidence for c in e.cells]


def _check_log(checks: list[NumericCheck], calc: bool) -> list[dict]:
    """Mỗi phép tính M5 một dòng. `lines` / `lines_round`: đúng các dòng in trong notes / notes_round; hiệu và tỉ số
    của hai ô nằm ở đây, vì `computed` của máy tính M5 lấy mốc theo thứ tự ô nên không được in ra."""
    return [{"relation": c.relation, "claim_values": [o.value_text for o in c.claim_operands],
             "evidence_values": [{"value_text": o.value_text, "value": o.value,
                                  "cell_id": o.ref.cell_id if isinstance(o.ref, CellRef) else None}
                                 for o in c.evidence_operands],
             "formula": (c.computed or {}).get("formula"), "value": (c.computed or {}).get("value"),
             "lines": _computed_lines([c]) if calc else [],
             "lines_round": _computed_lines([c], ranges=True) if calc else []} for c in checks]


def _finish(res: AssistResult, al: AlignResult, cands: list[Candidate], claim_text: str, cfg: dict) -> AssistResult:
    res.align_status, res.errors = al.status, list(al.errors)
    evidence = al.evidence or al.candidates          # ambiguous: đưa mọi phương án
    if not evidence:
        return res
    contexts = {c.evidence_id: TableContext(c.table, None) for c in cands}
    checks = build_checks(claim_text, evidence, contexts).checks
    calc = cfg.get("calculator", True)
    if calc:
        checks = with_computed(checks)
    res.n_cells = sum(len(e.cells) for e in evidence)
    res.n_checks = len(checks)
    res.notes = render_notes(evidence, checks if calc else [])
    res.notes_round = render_notes(evidence, checks if calc else [], ranges=True)
    res.n_computed = len(_computed_lines(checks)) if calc else 0
    res.cells, res.checks = _cell_log(evidence), _check_log(checks, calc)
    return res


def oracle_assist_many(items: list[tuple[ClaimInput, OracleEvidenceLocator, dict[str, TableRecord]]],
                       llm: LLMClient, cfg: dict | None = None,
                       count: Callable[[str], int] = lambda t: len(t.split())) -> list[AssistResult]:
    """X5 cho nhiều claim; M4 gửi mọi claim trong một lời gọi (engine gom lô). cfg = khối `x5` của config:
    {calculator: bool, max_retries: int, max_align_tokens: int}."""
    cfg = cfg or {}
    out: list[AssistResult] = [AssistResult(c.claim_id) for c, _, _ in items]
    cands = [oracle_candidates(loc, tables) for _, loc, tables in items]
    todo = [k for k, cs in enumerate(cands) if cs]
    for k, cs in enumerate(cands):
        if not cs:
            out[k].align_status = "no_text_table"
    als = align_claims([(items[k][0], cands[k]) for k in todo], llm, cfg.get("max_retries", 2),
                       cfg.get("max_align_tokens", 12000), count)
    for k, al in zip(todo, als):
        _finish(out[k], al, cands[k], items[k][0].text, cfg)
    return out


def oracle_assist(claim: ClaimInput, loc: OracleEvidenceLocator, tables: dict[str, TableRecord],
                  llm: LLMClient, cfg: dict | None = None,
                  count: Callable[[str], int] = lambda t: len(t.split())) -> AssistResult:
    return oracle_assist_many([(claim, loc, tables)], llm, cfg, count)[0]
