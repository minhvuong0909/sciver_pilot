"""Chấm câu trả lời của verifier — SPEC 8.4.

- pred_old: 'yes' xuất hiện ở bất kỳ đâu (như acc_evaluation.py của SciVer).
  Đầu ra rỗng → None (tính là sai), vì code gốc bỏ qua mẫu có `response` rỗng
  (`if item["response"]`) nên mẫu đó sai ở cả hai nhãn.
- pred_new: BỘ CHẤM CHẶT CHUNG của nhóm (= "chặt v2" trong src/scoring.py của repo
  capstone-project-experiment, kế hoạch X1 bước 2b): kết luận CUỐI sau "final answer (is)"
  hoặc "answer", chấp nhận ":", **, _, dấu nháy, ngoặc, $ và "Answer:"/"$ANSWER" lồng nhau
  (vd "Answer: **no**", "final answer is: 'Yes'", "final answer is: $NO$"). Không đọc được →
  None (tính là sai). Thiết kế chỉ trên câu trả lời validation; đóng băng trước X1.
  Bản trước (SCORER_VERSION "v1") bắt buộc có ":" sau "answer" và không đọc "$NO$".
- verifier_status: phân loại mỗi đầu ra để báo riêng tỷ lệ lỗi kỹ thuật, đầu ra
  rỗng và parse_error (hyper_parameter.md mục 5.1, 9.1).
"""

from __future__ import annotations

import re
from typing import Literal

SCORER_VERSION = "strict_v2"

_V2 = re.compile(
    r"(?:final\s+answer(?:\s+is)?|answer)"      # mốc: "final answer (is)" hoặc "answer"
    r"[\s*_]*[:：]?[\s*_]*"                       # **: , : , khoảng trắng, xuống dòng
    r"(?:\$?answer[\s*_]*[:：]?[\s*_]*)?"         # "Answer:" hoặc "$ANSWER" lồng bên trong
    r"[(\[\"'`$\s*_]*"                            # nháy, ngoặc, $, **, _ (in nghiêng)
    r"(yes|no)\b",
    re.IGNORECASE,
)

VerifierStatus = Literal["ok", "parse_error", "empty", "error"]


def pred_old(response: str) -> bool | None:
    if not response:
        return None
    return "yes" in response.lower()


def pred_new(response: str) -> bool | None:
    if not response:
        return None
    last = None
    for m in _V2.finditer(response):
        last = m
    return None if last is None else last.group(1).lower() == "yes"


def verifier_status(response: str, error: str | None) -> VerifierStatus:
    """error: lỗi kỹ thuật (OOM, timeout, vượt context…); empty: đầu ra chỉ có
    khoảng trắng; parse_error: có chữ nhưng không đọc được kết luận; ok: còn lại.
    Đầu ra bị cắt (finish_reason = length) vẫn có thể là ok hoặc parse_error;
    tỷ lệ bị cắt được báo riêng theo finish_reason."""
    if error:
        return "error"
    if not response.strip():
        return "empty"
    if pred_new(response) is None:
        return "parse_error"
    return "ok"


def is_correct(pred: bool | None, label: bool) -> bool:
    return pred is not None and pred == label
