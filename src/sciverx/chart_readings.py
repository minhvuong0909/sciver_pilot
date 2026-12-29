"""Các điều kiện so với X5IC, đều do CHÍNH verifier (Qwen2.5-VL-7B) đọc biểu đồ, không dùng model khác.
  X5IC_FIX   như X5IC, nhưng khi đọc biểu đồ thì ảnh bị nền đen được đặt lên nền trắng và giới hạn token cao hơn
  X5IC_ROUND như X5IC_FIX, cùng bảng đọc từ biểu đồ; chỉ khác lời ghi chú (sciverx.oracle_assist.ROUND_PREFIX)
  X5IC_FAKE  như X5IC, nhưng mỗi biểu đồ nhận bảng (do X5IC đọc) của biểu đồ thuộc BÀI KHÁC, cỡ gần nhất
  X5IC_ROUND_FAKE như X5IC_ROUND (cùng lời dặn, cùng ghi chú bảng), nhưng tráo các bảng biểu đồ của X5IC_ROUND
Module không nhận claim hay nhãn: chỉ thấy đường dẫn ảnh, mã bài và bảng.
"""

from __future__ import annotations

import random
from collections import Counter

FIX, ROUND, FAKE, ROUND_FAKE = "X5IC_FIX", "X5IC_ROUND", "X5IC_FAKE", "X5IC_ROUND_FAKE"
X5IC_ALL = ("X5IC", FIX, ROUND, FAKE, ROUND_FAKE)
ROUND_NOTES = (ROUND, ROUND_FAKE)       # có lời dặn và khoảng làm tròn trong ghi chú


class ReadingsError(ValueError):
    """Không đủ biểu đồ để làm ghi chú giả."""


def _usable(rec: dict) -> bool:
    return rec.get("status") == "ok" and bool(rec.get("table"))


def swap_tables(recs: dict[str, dict], paper_of: dict[str, str], seed: int = 2026) -> dict[str, str]:
    """image_path → image_path cho mượn bảng. Mỗi ảnh có bảng nhận bảng của ảnh thuộc bài khác, nội dung khác,
    độ dài gần nhất có thể; mỗi bảng cho mượn đúng một lần. Ảnh không có bảng không nhận gì, nên bản tráo và
    bản thật có ghi chú ở đúng cùng các biểu đồ."""
    keys = sorted(k for k, r in recs.items() if _usable(r))
    if not keys:
        return {}
    random.Random(seed).shuffle(keys)
    keys.sort(key=lambda k: paper_of[k])
    size = {k: len(recs[k]["table"]) for k in keys}

    def cost(k: str, d: str) -> int:
        bad = paper_of[d] == paper_of[k] or recs[d]["table"] == recs[k]["table"]
        return abs(size[d] - size[k]) + (10 ** 9 if bad else 0)

    # Xoay qua cả bài lớn nhất: ai cũng nhận bảng của bài khác. Rồi đổi chéo từng cặp tới khi hết giảm lệch cỡ.
    shift = max(Counter(paper_of[k] for k in keys).values())
    out = {k: keys[(i + shift) % len(keys)] for i, k in enumerate(keys)}
    now = {k: cost(k, d) for k, d in out.items()}
    better = True
    while better:
        better = False
        for i, x in enumerate(keys):
            for y in keys[i + 1:]:
                if not now[x] + now[y]:
                    continue
                cx, cy = cost(x, out[y]), cost(y, out[x])
                if cx + cy < now[x] + now[y]:
                    out[x], out[y], now[x], now[y], better = out[y], out[x], cx, cy, True
    if max(now.values()) >= 10 ** 9:
        raise ReadingsError("không đủ biểu đồ thuộc bài khác để làm ghi chú giả")
    return out


def fake_tables(recs: dict[str, dict], paper_of: dict[str, str], seed: int = 2026) -> dict[str, str]:
    """image_path → bảng của biểu đồ khác; "" nếu bản thật không đọc được ảnh đó."""
    lent = swap_tables(recs, paper_of, seed)
    return {k: recs[lent[k]]["table"] if k in lent else "" for k in recs}
