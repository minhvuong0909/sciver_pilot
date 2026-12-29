"""Hiệu chỉnh lệch "yes" của verifier, KHÔNG dùng nhãn (batch calibration).

Vì sao: ở lượt img_zoom_t0 (29/12), IMG trả lời Yes cho 613/1000 claim trong khi chỉ ~51% claim là Entailed;
claim Refuted chỉ đúng ~48%. MuSciClaims (arXiv 2506.04585) cũng thấy VLM nghiêng về "supported".
Cách làm (Zhou et al., "Batch Calibration", ICLR 2024, arXiv 2309.17249; cùng ý với contextual calibration của
Zhao et al., ICML 2021): ước lượng độ lệch của model bằng TRUNG BÌNH điểm "yes so với no" trên chính lô claim
(không nhìn nhãn), rồi trừ đi. Prompt, ảnh, câu trả lời của model giữ nguyên; chỉ đổi cách đọc kết luận.

Điểm của một claim: s = log p(yes) − log p(no) tại token kết luận cuối (token mà bộ chấm strict_v2 đọc).
Độ lệch b_g = trung bình s trong nhóm g (nhóm = prompt_id, vì 4 prompt SciVer khác nhau về độ khắt khe).
Kết luận sau hiệu chỉnh: yes khi s − b_g > 0. Claim không có điểm (lỗi, không đọc được) giữ kết luận cũ.
"""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import mean

from sciverx.verifier.scoring import _V2

CAL_VERSION = "batch_v1"
_STRIP = " \t\n*_'\"`$([.:,!)]"
FLOOR = -30.0      # log p của nhãn không có trong top-k (gần như 0)


def _bytes_to_unicode() -> dict[int, str]:
    """Bảng byte → ký tự của tokenizer BPE mức byte (GPT-2, Qwen): byte in được giữ nguyên, byte còn lại
    dời lên vùng 256+ (vd dấu cách 0x20 → "Ġ", xuống dòng 0x0A → "Ċ")."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_BYTE_OF = {c: b for b, c in _bytes_to_unicode().items()}


def bpe_to_text(tok: str) -> str:
    """Token BPE thô (vLLM 0.9.0.1 trả decoded_token trong logprobs ở dạng này, vd "ĠYes") → chữ thật (" Yes").
    Byte UTF-8 bị cắt giữa hai token thành U+FFFD. Chuỗi có ký tự ngoài bảng (đã là chữ thật) giữ nguyên."""
    try:
        return bytes(_BYTE_OF[c] for c in tok).decode("utf-8", errors="replace")
    except KeyError:
        return tok


def _word(tok: str) -> str | None:
    w = tok.strip(_STRIP).lower()
    return w if w in ("yes", "no") else None


def answer_logprobs(tokens: list[str], tops: list[dict[str, float]]) -> dict | None:
    """tokens: chuỗi token đã sinh (đã giải mã); tops: với mỗi vị trí, {token giải mã: logprob} của top-k.
    Tìm token chứa chữ yes/no mà bộ chấm strict_v2 đọc (kết luận CUỐI), cộng xác suất các biến thể
    ("Yes", " yes", "YES"…) ở vị trí đó. Trả {"yes", "no", "pos"} hoặc None nếu không đọc được."""
    text = "".join(tokens)
    last = None
    for m in _V2.finditer(text):
        last = m
    if last is None:
        return None
    start, pos = last.start(1), 0
    for i, t in enumerate(tokens):
        if pos + len(t) > start:
            break
        pos += len(t)
    else:
        return None
    probs = {"yes": 0.0, "no": 0.0}
    for tok, lp in (tops[i] if i < len(tops) else {}).items():
        w = _word(tok)
        if w:
            probs[w] += math.exp(lp)
    if probs["yes"] == 0.0 and probs["no"] == 0.0:
        return None
    return {k: (math.log(v) if v > 0 else FLOOR) for k, v in probs.items()} | {"pos": i}


def score(out) -> float | None:
    a = getattr(out, "answer_logprobs", None)
    if not a or getattr(out, "status", "ok") != "ok":
        return None
    return a["yes"] - a["no"]


def batch_calibrate(outs: list) -> tuple[list, dict]:
    """Trả (đầu ra đã đổi pred_new, thông tin hiệu chỉnh). Không đọc nhãn. Độ lệch tính theo prompt_id."""
    groups = defaultdict(list)
    for o in outs:
        s = score(o)
        if s is not None:
            groups[o.prompt_id].append(s)
    bias = {g: mean(v) for g, v in groups.items()}
    new, flips = [], {"yes_to_no": 0, "no_to_yes": 0}
    for o in outs:
        s = score(o)
        if s is None or o.prompt_id not in bias:
            new.append(o)
            continue
        p = s - bias[o.prompt_id] > 0
        if o.pred_new is not None and p != o.pred_new:
            flips["yes_to_no" if o.pred_new else "no_to_yes"] += 1
        new.append(o.model_copy(update={"pred_new": p}))
    info = {"version": CAL_VERSION, "bias_by_prompt": {g: round(b, 4) for g, b in sorted(bias.items())},
            "n_scored": sum(len(v) for v in groups.values()), "n": len(outs), **flips}
    return new, info
