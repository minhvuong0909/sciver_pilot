"""C1 — đọc biểu đồ ra bảng số (kiểu DePlot), giữ nguyên ảnh và 4 prompt SciVer.

C1 là một điều kiện riêng của verifier, chạy cạnh IMG trong cùng lượt: request giống hệt IMG (ảnh
bảng và ảnh biểu đồ vẫn đưa nguyên), chỉ thêm khối "số liệu đọc từ biểu đồ" đặt trước prompt gốc,
đúng vị trí khối ghi chú của X5I. So C1 với IMG tách đúng phần đóng góp của khối này.

Cơ sở: DePlot (Liu và cs., Findings of ACL 2023, arXiv 2212.10505) đổi biểu đồ thành bảng rồi để LLM
suy luận trên bảng; ChartCheck (Findings of ACL 2024) kiểm chứng claim trên biểu đồ bằng cả model nhìn
ảnh lẫn model chart-to-table.

Bước đọc biểu đồ:
- Do chính model verifier (Qwen2.5-VL-7B) làm, T=0, một lời gọi cho mỗi ẢNH biểu đồ (không theo
  claim): model KHÔNG thấy claim, nên bảng đọc ra không thể nghiêng theo claim.
- Kết quả phải là bảng Markdown đọc được (dòng tiêu đề + ít nhất một dòng số liệu, có ít nhất một ô
  là số). Không đạt, hoặc bị cắt vì hết max_tokens, thì không chèn gì: request giống hệt IMG.
- Khối ghi chú chỉ chứa số liệu đọc từ biểu đồ, ghi rõ là giá trị xấp xỉ; không so với claim, không
  kết luận.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Sequence

from sciverx.llm import LLMClient, LLMRequest
from sciverx.utils.hashing import sha256_bytes
from sciverx.verifier.run_vllm import image_size

CHART_PROMPT_VERSION = 1
NOTES_LABEL = "Data read from the chart image(s) (approximate values, extracted automatically):"

CHART_PROMPT = """Read the chart in the image and write the data it shows as a Markdown table.
- First row: column headers (the x-axis label or category name, then one column per series or legend entry).
- One row per x value or category, in the order shown in the chart.
- Use the numbers printed on the chart when present; otherwise estimate each value from the axis ticks.
- If the image has several panels or subplots, add a first column that names the panel.
Output only the table, nothing else.
Figure caption: {caption}"""

_NO_NUMBER = "không có ô nào là số"
_NUM = re.compile(r"[-+]?\d+(?:[.,]\d+)?")


@dataclass
class ChartTable:
    image_path: str
    status: str = "skipped"              # ok | parse_error | truncated | no_number | skipped
    table: str = ""                      # bảng Markdown đã chuẩn hóa ("" nếu không dùng được)
    n_rows: int = 0
    raw_tail: str = ""
    errors: list[str] = field(default_factory=list)
    # Nhật ký đối chiếu (sciverx.evaluation.compare_log); không dùng để dựng prompt. Bản ghi cũ không có các trường này.
    raw_text: str = ""                   # toàn bộ chữ model trả về
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    max_chart_tokens: int | None = None
    image_sent_sha256: str | None = None  # của đúng bytes JPEG đã gửi model
    image_sent_size: list[int] | None = None
    background: str = "original"         # white: ảnh được đặt lên nền trắng trước khi gửi

    def record(self) -> dict:
        return {"image_path": self.image_path, "status": self.status, "table": self.table,
                "n_rows": self.n_rows, "raw_tail": self.raw_tail[-300:], "errors": self.errors[:3],
                "chart_prompt": CHART_PROMPT_VERSION, "raw_text": self.raw_text, "finish_reason": self.finish_reason,
                "prompt_tokens": self.prompt_tokens, "output_tokens": self.output_tokens,
                "max_chart_tokens": self.max_chart_tokens, "image_sent_sha256": self.image_sent_sha256,
                "image_sent_size": self.image_sent_size, "background": self.background}


def chart_prompt(caption: str) -> str:
    return CHART_PROMPT.format(caption=" ".join((caption or "").split())[:600])


def _cells(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def _is_separator(cells: list[str]) -> bool:
    return all(re.fullmatch(r":?-+:?", c.replace(" ", "")) for c in cells if c) and any(cells)


def parse_markdown_table(text: str, max_rows: int = 40) -> tuple[str, int, str]:
    """(bảng chuẩn hóa, số dòng số liệu, lỗi). Lấy khối bảng Markdown ĐẦU TIÊN trong câu trả lời.
    Dòng có số cột khác dòng tiêu đề được đệm hoặc cắt cho đủ; quá max_rows dòng thì cắt và ghi chú."""
    lines = [ln for ln in (text or "").splitlines()]
    start = next((i for i, ln in enumerate(lines) if ln.strip().startswith("|") and ln.count("|") >= 2), None)
    if start is None:
        return "", 0, "không có bảng Markdown"
    block = []
    for ln in lines[start:]:
        if not (ln.strip().startswith("|") and ln.count("|") >= 2):
            break
        block.append(_cells(ln))
    rows = [r for r in block if not _is_separator(r)]
    if len(rows) < 2:
        return "", 0, "bảng thiếu dòng số liệu"
    head, body = rows[0], rows[1:]
    w = len(head)
    if w < 2:
        return "", 0, "bảng chỉ có một cột"
    body = [(r + [""] * w)[:w] for r in body]
    if not any(_NUM.search(c) for r in body for c in r[1:] or r):
        return "", 0, _NO_NUMBER
    cut = len(body) > max_rows
    body = body[:max_rows]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * w]
    out += ["| " + " | ".join(r) + " |" for r in body]
    if cut:
        out.append(f"(table cut to the first {max_rows} rows)")
    return "\n".join(out), len(body), ""


def extract_charts(items: Sequence[tuple[str, str]], llm: LLMClient, cfg: dict | None,
                   load_image: Callable[[str], bytes],
                   is_white: Callable[[str], bool] = lambda path: False) -> list[ChartTable]:
    """items = [(khóa ảnh, đường dẫn ảnh thật, chú thích)] → một ChartTable cho mỗi ảnh.
    Một lần llm.generate cho cả lô (engine gom lô).
    is_white(đường dẫn): `load_image` có đặt ảnh đó lên nền trắng không (chỉ để ghi log)."""
    cfg = cfg or {}
    max_tokens = int(cfg.get("max_chart_tokens", 1536))
    reqs, out = [], []
    for key, path, caption in items:
        data = load_image(path)
        out.append(ChartTable(key, max_chart_tokens=max_tokens, image_sent_sha256=sha256_bytes(data),
                              image_sent_size=image_size(data), background="white" if is_white(path) else "original"))
        reqs.append(LLMRequest(prompt=chart_prompt(caption), images=[data], temperature=0.0,
                               seed=0, max_tokens=max_tokens))
    for ct, resp in zip(out, llm.generate(reqs)):
        ct.raw_text = ct.raw_tail = resp.text or ""
        ct.finish_reason, ct.prompt_tokens, ct.output_tokens = resp.finish_reason, resp.prompt_tokens, resp.output_tokens
        if resp.finish_reason == "length":
            ct.status, ct.errors = "truncated", ["hết max_chart_tokens"]
            continue
        table, n, err = parse_markdown_table(resp.text, int(cfg.get("max_rows", 40)))
        if err:
            ct.status, ct.errors = ("no_number" if err == _NO_NUMBER else "parse_error"), [err]
            continue
        ct.status, ct.table, ct.n_rows = "ok", table, n
    return out


def _num(text: str) -> float | None:
    """Số ở ĐẦU ô ("75", "75%", "0.9 s"); None nếu ô không bắt đầu bằng số."""
    m = _NUM.match(text.strip().lstrip("~≈").replace(",", "")) if text else None
    return float(m.group()) if m else None


def mark_approx(table: str) -> str:
    """Thêm "~" trước mỗi giá trị số trong phần dữ liệu (không đụng tiêu đề và cột đầu), để mỗi con số tự mang dấu
    "xấp xỉ": ở nửa chẩn đoán, model coi 75 (đọc từ biểu đồ) và 76 (claim) là mâu thuẫn dù nhãn khối đã ghi "approximate"."""
    lines = table.splitlines()
    out = lines[:2]
    for ln in lines[2:]:
        if not ln.startswith("|"):
            out.append(ln)
            continue
        cells = _cells(ln)
        cells = cells[:1] + [("~" + c if _num(c) is not None and not c.startswith(("~", "≈")) else c)
                             for c in cells[1:]]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def render_chart_notes(tables: Sequence[tuple[int, str]], version: int = 1) -> str:
    """tables = [(thứ tự item trong claim, bảng)] của các biểu đồ đọc được. "" nếu không có bảng nào.
    version 2 (c1.notes_version): đánh "~" trước mỗi giá trị số."""
    tables = [(k, t) for k, t in tables if t]
    if version >= 2:
        tables = [(k, mark_approx(t)) for k, t in tables]
    if not tables:
        return ""
    parts = [NOTES_LABEL]
    for k, t in tables:
        parts += [f"Chart (item {k}):", t]
    return "\n".join(parts)
