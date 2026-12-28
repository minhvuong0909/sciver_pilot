"""Số liệu biểu đồ do MỘT MODEL KHÁC đọc (X5IC_NEW) và ghi chú giả (X5IC_FAKE).

Hướng "đổi model đọc biểu đồ": verifier (Qwen2.5-VL-7B), ghi chú bảng, ảnh và prompt giữ như X5IC; chỉ khối
"số liệu đọc từ biểu đồ" đổi nguồn.
  X5IC       bảng do Qwen2.5-VL-7B đọc
  X5IC_NEW   bảng do model khác đọc trước, nạp từ file (scripts/read_charts.py)
  X5IC_FAKE  như X5IC_NEW, nhưng mỗi biểu đồ nhận bảng của một biểu đồ thuộc BÀI KHÁC, cỡ gần nhất

Ảnh model mới đọc hỏng thì không có ghi chú ở cả hai điều kiện; verifier KHÔNG đọc lại, để không trộn hai nguồn.
Module không nhận claim hay nhãn: chỉ thấy đường dẫn ảnh, mã bài và bảng.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from pathlib import Path

from sciverx.chart_assist import CHART_PROMPT_VERSION
from sciverx.utils.io import read_json, read_jsonl

NEW, FAKE = "X5IC_NEW", "X5IC_FAKE"
CONDITIONS = (NEW, FAKE)


class ReadingsError(ValueError):
    """File số liệu thiếu, trộn nguồn, hoặc đổi giữa hai lần chạy."""


def load_readings(path: str | Path, needed: list[str], verifier_model: str | None = None) -> dict[str, dict]:
    """image_path → bản ghi, cho đúng các ảnh cần dùng. Thiếu một ảnh cũng dừng."""
    path = Path(path)
    if not path.is_file():
        raise ReadingsError(f"không thấy file số liệu biểu đồ {path}; chạy scripts/read_charts.py trước")
    recs: dict[str, dict] = {}
    for r in read_jsonl(path):
        if r["image_path"] in recs:
            raise ReadingsError(f"{path}: ảnh {r['image_path']} có hai bản ghi")
        recs[r["image_path"]] = r
    missing = [k for k in needed if k not in recs]
    if missing:
        raise ReadingsError(f"{path} thiếu {len(missing)}/{len(needed)} ảnh, vd {missing[:3]}")
    recs = {k: recs[k] for k in needed}
    if any(r.get("chart_prompt") != CHART_PROMPT_VERSION for r in recs.values()):
        raise ReadingsError(f"{path}: prompt đọc biểu đồ khác bản {CHART_PROMPT_VERSION}, không so được với X5IC")
    readers = {r.get("reader") for r in recs.values()}
    if len(readers) > 1 or None in readers:
        raise ReadingsError(f"{path}: cần đúng một model đọc, thấy {sorted(map(str, readers))}")
    if verifier_model and any(r.split("@")[0] == verifier_model for r in readers):
        raise ReadingsError(f"{path}: model đọc trùng verifier ({verifier_model}), đó là X5IC chứ không phải {NEW}")
    return recs


def _usable(rec: dict) -> bool:
    return rec.get("status") == "ok" and bool(rec.get("table"))


def swap_tables(recs: dict[str, dict], paper_of: dict[str, str], seed: int = 2026) -> dict[str, str]:
    """image_path → image_path cho mượn bảng. Mỗi ảnh có bảng nhận bảng của ảnh thuộc bài khác, nội dung khác,
    độ dài gần nhất có thể; mỗi bảng cho mượn đúng một lần. Ảnh không có bảng không nhận gì, nên X5IC_FAKE và
    X5IC_NEW có ghi chú ở đúng cùng các biểu đồ."""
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


def chart_tables(cond: str, cfg: dict, images: list[tuple[str, str]], verifier_model: str | None = None,
                 lock_dir: Path | None = None) -> tuple[dict[str, str], dict]:
    """(image_path → bảng dùng cho điều kiện này, thông tin nguồn). images = [(image_path, paper_id)].
    lock_dir: ghi nguồn lần đầu; lần chạy tiếp mà file số liệu đã đổi thì dừng, không trộn hai bộ ghi chú."""
    if cond not in CONDITIONS:
        raise ValueError(f"điều kiện lạ: {cond}")
    c = cfg.get("chart_readings") or {}
    if not c.get("file"):
        raise ReadingsError(f"{cond} cần chart_readings.file trong config")
    paper_of = dict(images)
    recs = load_readings(c["file"], sorted(paper_of), verifier_model)
    info = {"file_sha256": hashlib.sha256(Path(c["file"]).read_bytes()).hexdigest(),
            "reader": next(iter(recs.values()))["reader"] if recs else None,
            "n_images": len(recs), "n_tables": sum(map(_usable, recs.values()))}
    if cond == NEW:
        tables = {k: r["table"] if _usable(r) else "" for k, r in recs.items()}
    else:
        seed = int(c.get("fake_seed", 2026))
        lent = swap_tables(recs, paper_of, seed)
        tables = {k: recs[lent[k]]["table"] if k in lent else "" for k in recs}
        info.update({"fake_seed": seed, "swap": lent})
    if lock_dir is not None:
        import json
        f = Path(lock_dir) / "chart_source.json"
        if f.exists():
            if read_json(f) != info:
                raise ReadingsError(f"số liệu biểu đồ khác lần chạy trước ({f}); dùng lại đúng file cũ")
        else:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return tables, info
