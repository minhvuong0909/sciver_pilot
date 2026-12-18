"""Chạy đoạn Python do model viết, trên khung bảng (table_frame), ở tiến trình riêng.

An toàn (đủ cho code do model sinh, không phải cho code thù địch):
- kiểm cú pháp trước (AST): chỉ cho import `math`, `statistics`; cấm tên/thuộc tính bắt đầu
  bằng "_" và các hàm eval/exec/open/compile/getattr/...;
- chạy bằng `python -I` ở tiến trình con, builtins rút gọn, giới hạn thời gian;
- đầu ra là biến `result` (dict) dạng JSON.
API cho model: cell, cell_text, is_bold, find, rows, cols, col_values, row_values, pct_change, ratio.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field

ALLOWED_IMPORTS = {"math", "statistics"}
FORBIDDEN_NAMES = {"eval", "exec", "open", "compile", "getattr", "setattr", "delattr", "globals", "locals",
                   "vars", "input", "breakpoint", "exit", "quit", "help", "memoryview", "type", "object",
                   "classmethod", "staticmethod", "super", "property"}
_CODE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n?(.*?)```", re.S | re.I)
_BARE_RESULT = re.compile(r"^\s*result\s*=", re.M)


@dataclass
class ExecResult:
    ok: bool
    result: dict = field(default_factory=dict)
    error: str | None = None
    stdout: str = ""
    # ô đã tra: {table, row, col, asked_row, asked_col, value, match: exact|loose}
    lookups: list[dict] = field(default_factory=list)


def extract_code(response: str) -> str | None:
    """Khối ```python``` đầu tiên; không có khối thì nhận cả câu trả lời nếu nó gán `result = ...`
    (model hay trả `result = {...}` trần, không bọc khối code). None nếu không có code."""
    text = response or ""
    m = _CODE_BLOCK.search(text)
    code = m.group(1).strip() if m else ""
    if not code and _BARE_RESULT.search(text):
        code = text.replace("```python", "").replace("```", "").strip()
    return code or None


def trim_unparsable(code: str, max_cut: int = 40) -> tuple[str, int]:
    """Code bị cắt giữa chừng (chạm max_tokens): bỏ dần các dòng cuối tới khi cú pháp hợp lệ.
    Trả (code, số dòng đã bỏ); không cứu được (hoặc phần còn lại không gán `result`) thì trả nguyên code, 0."""
    try:
        ast.parse(code)
        return code, 0
    except SyntaxError:
        pass
    lines = code.splitlines()
    for cut in range(1, min(max_cut, len(lines) - 1) + 1):
        head = "\n".join(lines[:-cut])
        try:
            ast.parse(head)
        except SyntaxError:
            continue
        return (head, cut) if _BARE_RESULT.search(head) else (code, 0)
    return code, 0


def check_code(code: str) -> str | None:
    """Lý do từ chối, hoặc None nếu được chạy."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc.msg} (line {exc.lineno})"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad = [a.name for a in node.names if a.name.split(".")[0] not in ALLOWED_IMPORTS]
            if bad:
                return f"import not allowed: {bad}"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                return f"import not allowed: {node.module}"
        elif isinstance(node, ast.Name) and (node.id.startswith("_") or node.id in FORBIDDEN_NAMES):
            return f"name not allowed: {node.id}"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return f"attribute not allowed: {node.attr}"
        elif isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await)):
            return f"statement not allowed: {type(node).__name__}"
    return None


_RUNNER = r'''
import json, math, re, statistics, sys, io, contextlib
payload = json.loads(sys.stdin.read())
FRAMES = {f["id"]: f for f in payload["frames"]}
LOOKUPS = []

def _norm(s):
    s = re.sub(r"\*\*|\[[^\]]*\]", "", str(s))
    return " ".join(s.lower().split())

def _find(labels, want, kind, tname):
    """(nhãn thật, "exact" | "loose"). Loose = khớp một phần; được ghi lại để kiểm."""
    w = _norm(want)
    exact = [l for l in labels if _norm(l) == w]
    if exact:
        return exact[0], "exact"
    part = [l for l in labels if w and w in _norm(l)]
    if not part:
        part = [l for l in labels if len(_norm(l)) >= 3 and _norm(l) in w]
    if len(part) == 1:
        return part[0], "loose"
    hint = part[:5] if part else labels[:8]
    raise LookupError(f"{kind} {want!r} not found uniquely in {tname}; candidates: {hint}")

def _table(t):
    if t not in FRAMES:
        raise LookupError(f"unknown table {t!r}; tables: {list(FRAMES)}")
    return FRAMES[t]

def _row_by_text(f, want):
    """Hàng duy nhất có một ô chữ (không phải số) đúng bằng `want` (tên nằm ở cột khác cột nhãn)."""
    w = _norm(want)
    hits = [x["label"] for x in f["rows"]
            if any(cv["num"] is None and _norm(cv["text"]) == w for cv in x["cells"].values())]
    return hits[0] if len(hits) == 1 else None

def _cell(t, row, col):
    """Ô (hàng, cột). Không tìm được thì thử: (1) đổi chỗ hai nhãn (bảng xoay ngang so với cách model đọc
    ảnh), (2) tìm hàng duy nhất có ô chữ đúng bằng nhãn hàng (tên nằm ở cột khác cột nhãn). Cả hai ghi là
    khớp lỏng (kèm swapped / row_by_text) để kiểm và để model thấy trong khối bằng chứng."""
    f = _table(t)
    labels = [x["label"] for x in f["rows"]]
    swapped = via_text = False
    try:
        r, mr = _find(labels, row, "row", t)
        c, mc = _find(f["columns"], col, "column", t)
    except LookupError as first:
        try:
            r, mr = _find(labels, col, "row", t)
            c, mc = _find(f["columns"], row, "column", t)
            swapped = True
        except LookupError:
            r = _row_by_text(f, row)
            if r is None:
                raise first from None
            c, mc = _find(f["columns"], col, "column", t)
            mr = "loose"
            via_text = True
    v = next(x for x in f["rows"] if x["label"] == r)["cells"][c]
    if len(LOOKUPS) < 100:
        LOOKUPS.append({"table": t, "row": r, "col": c, "asked_row": str(row), "asked_col": str(col),
                        "value": v["text"], "match": "exact" if mr == mc == "exact" and not swapped else "loose",
                        **({"swapped": True} if swapped else {}), **({"row_by_text": True} if via_text else {})})
    return v

def _col(col, more):
    return " / ".join(str(c) for c in (col, *more))

def cell(t, row, col, *more):
    col = _col(col, more)
    v = _cell(t, row, col)
    if v["num"] is None:
        raise ValueError(f"cell ({row!r}, {col!r}) of {t} has no number: {v['text']!r}")
    return v["num"]

def cell_text(t, row, col, *more):
    return _cell(t, row, _col(col, more))["text"]

def is_bold(t, row, col, *more):
    return bool(_cell(t, row, _col(col, more))["bold"])

def find(t, value, tol=None):
    """Ô có số bằng `value` (sai số tol, mặc định theo số chữ số thập phân): [{row, col, value}]."""
    f = _table(t)
    v = float(value)
    if tol is None:
        dec = len(str(value).split(".")[1]) if "." in str(value) else 0
        tol = 0.5 * 10 ** (-dec) + 1e-9
    hits = []
    for x in f["rows"]:
        for c, cv in x["cells"].items():
            if cv["num"] is not None and abs(cv["num"] - v) <= tol:
                hits.append({"row": x["label"], "col": c, "value": cv["num"]})
                if len(LOOKUPS) < 100:
                    LOOKUPS.append({"table": t, "row": x["label"], "col": c, "asked_row": "find",
                                    "asked_col": str(value), "value": cv["text"], "match": "value"})
    return hits

def rows(t):
    return [x["label"] for x in _table(t)["rows"]]

def cols(t):
    return list(_table(t)["columns"])

def _log_line(t, kind, got, asked, m):
    if len(LOOKUPS) < 100:
        LOOKUPS.append({"table": t, "row": got if kind == "row" else "*", "col": got if kind == "column" else "*",
                        "asked_row": str(asked) if kind == "row" else "*", "asked_col": str(asked) if kind == "column" else "*",
                        "value": "(whole " + kind + ")", "match": m})

def col_values(t, col):
    f = _table(t)
    c, m = _find(f["columns"], col, "column", t)
    _log_line(t, "column", c, col, m)
    return {x["label"]: x["cells"][c]["num"] for x in f["rows"] if x["cells"][c]["num"] is not None}

def row_values(t, row):
    f = _table(t)
    r, m = _find([x["label"] for x in f["rows"]], row, "row", t)
    _log_line(t, "row", r, row, m)
    return {k: v["num"] for k, v in next(x for x in f["rows"] if x["label"] == r)["cells"].items() if v["num"] is not None}

def pct_change(old, new):
    return (new - old) / abs(old) * 100

def ratio(a, b):
    return a / b

def _imp(name, *a, **k):
    if name.split(".")[0] not in ("math", "statistics"):
        raise ImportError(name)
    return __import__(name, *a, **k)

SAFE = {n: getattr(__builtins__, n) if hasattr(__builtins__, n) else __builtins__[n] for n in (
    "abs", "min", "max", "round", "sum", "len", "sorted", "range", "enumerate", "zip", "float", "int",
    "str", "bool", "list", "dict", "set", "tuple", "any", "all", "isinstance", "print", "map", "filter",
    "reversed", "ValueError", "LookupError", "KeyError", "ZeroDivisionError", "Exception")}
SAFE["__import__"] = _imp
env = {"__builtins__": SAFE, "math": math, "statistics": statistics, "cell": cell, "cell_text": cell_text,
       "is_bold": is_bold, "find": find, "rows": rows, "cols": cols, "col_values": col_values, "row_values": row_values,
       "pct_change": pct_change, "ratio": ratio}

def _js(x):
    if isinstance(x, float):
        return round(x, 6) if math.isfinite(x) else str(x)
    if isinstance(x, (bool, int, str)) or x is None:
        return x
    if isinstance(x, dict):
        return {str(k): _js(v) for k, v in list(x.items())[:50]}
    if isinstance(x, (list, tuple, set)):
        return [_js(v) for v in list(x)[:50]]
    if callable(x):
        return "<function>"   # repr có địa chỉ bộ nhớ: mỗi lần chạy một khác
    return str(x)

buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        exec(compile(payload["code"], "<model_code>", "exec"), env)
    res = env.get("result", {})
    if not isinstance(res, dict):
        res = {"result": res}
    out = {"ok": True, "result": _js(res), "stdout": buf.getvalue()[-1000:], "lookups": LOOKUPS}
except BaseException as e:
    out = {"ok": False, "error": f"{type(e).__name__}: {e}"[:500], "stdout": buf.getvalue()[-1000:],
           "lookups": LOOKUPS}
sys.stdout.write("\n@@RESULT@@" + json.dumps(out))
'''


def run_code(code: str, frames: list[dict], timeout_s: float = 5.0) -> ExecResult:
    reason = check_code(code)
    if reason:
        return ExecResult(False, error=reason)
    try:
        p = subprocess.run([sys.executable, "-I", "-c", _RUNNER], input=json.dumps({"code": code, "frames": frames}),
                           capture_output=True, text=True, timeout=timeout_s, encoding="utf-8")
    except subprocess.TimeoutExpired:
        return ExecResult(False, error=f"timeout after {timeout_s}s")
    tail = p.stdout.rsplit("@@RESULT@@", 1)
    if len(tail) != 2:
        return ExecResult(False, error=f"runner failed: {(p.stderr or p.stdout)[-300:]}")
    out = json.loads(tail[1])
    return ExecResult(out["ok"], out.get("result") or {}, out.get("error"), out.get("stdout", ""),
                      out.get("lookups") or [])
