"""Đếm ảnh bằng chứng có nền trong suốt và ảnh THẬT SỰ bị đen khi chuyển sang RGB (chỉ CPU).

Cả pipeline (preprocess_image) lẫn code SciVer gốc gọi `Image.open(...).convert("RGB")`: điểm ảnh trong
suốt giữ màu RGB bên dưới, thường là (0, 0, 0), nên nền thành đen và chữ đen trên đó biến mất. Ảnh có kênh
trong suốt chưa chắc bị hỏng (nền bên dưới có thể là trắng); ảnh được tính là "bị đen" khi:
  - phần trong suốt (alpha < 128) chiếm ít nhất `--min-area` diện tích (mặc định 20%), VÀ
  - ít nhất `--min-dark` (mặc định 50%) điểm trong suốt có màu tối sau khi chuyển (độ sáng < 40).

    python scripts/count_transparent_images.py --config configs/experiments/pot_cloud_t0.yaml

Ghi <work>/transparent_images.json: từng ảnh (claim, loại, item, trong suốt, bị đen, tỉ lệ) và số đếm
theo loại bằng chứng và nhóm claim.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def inspect_image(path: Path, min_area: float = 0.2, min_dark: float = 0.5) -> dict:
    from PIL import Image
    with Image.open(path) as im:
        has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
        if not has_alpha:
            return {"transparent": False, "black": False, "transparent_area": 0.0, "dark_share": 0.0}
        rgba = im.convert("RGBA")
        rgb = im.convert("RGB")        # đúng như pipeline và code gốc
    import numpy as np
    clear = np.asarray(rgba.getchannel("A")) < 128
    gray = np.asarray(rgb.convert("L"))
    n_clear = int(clear.sum())
    area = n_clear / clear.size if clear.size else 0.0
    dark = float((gray[clear] < 40).mean()) if n_clear else 0.0
    return {"transparent": n_clear > 0, "black": area >= min_area and dark >= min_dark,
            "transparent_area": round(area, 3), "dark_share": round(dark, 3)}


def count(cfg: dict, min_area: float = 0.2, min_dark: float = 0.5) -> dict:
    from sciverx.evaluation.gold_access import load_gold
    from sciverx.evaluation.retrieval_metrics import evidence_kind
    from sciverx.m1_prepare import work_dir
    root = Path(cfg["paths"]["data_root"])
    rows, missing = [], []
    for cid, g in sorted(load_gold(work_dir(cfg) / "gold.jsonl").items()):
        for v in g.visual_items:
            p = root / v["image_path"]
            if not p.exists():
                missing.append(str(p))
                continue
            rows.append({"claim_id": cid, "group": evidence_kind(g), "item_type": v["item_type"],
                         "item_id": str(v["item_id"]), **inspect_image(p, min_area, min_dark)})
    by_type = Counter((r["item_type"], r["transparent"], r["black"]) for r in rows)
    claims_black = {}
    for r in rows:
        if r["black"]:
            claims_black.setdefault(r["claim_id"], {"group": r["group"], "types": set()})["types"].add(r["item_type"])
    return {
        "n_images": len(rows), "missing_images": missing,
        "images": {f"{t}/{'black' if b else 'transparent_ok' if tr else 'opaque'}": n
                   for (t, tr, b), n in sorted(by_type.items())},
        "claims_with_black_table_image": sorted(c for c, x in claims_black.items() if "table" in x["types"]),
        "claims_with_black_chart_image": sorted(c for c, x in claims_black.items() if x["types"] - {"table"}),
        "rule": {"min_area": min_area, "min_dark": min_dark}, "per_image": rows}


def main(argv: list[str] | None = None) -> int:
    from sciverx.config import load_config
    from sciverx.m1_prepare import work_dir
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--min-area", type=float, default=0.2)
    ap.add_argument("--min-dark", type=float, default=0.5)
    ap.add_argument("--out", default=None, help="mặc định <work>/transparent_images.json")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    res = count(cfg, a.min_area, a.min_dark)
    out = Path(a.out) if a.out else work_dir(cfg) / "transparent_images.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    # chỉ ASCII: console Windows (cp1252) không in được tiếng Việt
    print(f"[transparent] {res['n_images']} images, missing {len(res['missing_images'])}: {res['images']}")
    print(f"[transparent] claims with a black TABLE image: {len(res['claims_with_black_table_image'])}; "
          f"with a black CHART image: {len(res['claims_with_black_chart_image'])} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
