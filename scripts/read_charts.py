"""Cho MỘT model (không phải verifier) đọc mọi biểu đồ của một config, ghi file cho X5IC_NEW / X5IC_FAKE.

Chỉ chạy sau khi lượt thử 30 ảnh (scripts/run_chart30.sh) đã được chấm tay và model mới đọc đúng hơn rõ rệt.
Model, bản, môi trường và kiểm GPU lấy từ scripts/read_chart30.py; prompt và cách tách bảng lấy từ pipeline.
Ảnh bị nền đen được đặt lên nền trắng như ở lượt thử 30 ảnh (cùng luật IMG_WHITE); tên model ghi thêm "+white".
Giới hạn token lấy từ chart_readings.max_chart_tokens, không lấy từ c1 (phần đó là của verifier ở X5IC).
Model đọc không thấy claim hay nhãn. Bị ngắt: chạy lại đúng lệnh, ảnh đã đọc được giữ nguyên.

    python scripts/read_charts.py --config configs/experiments/x5ic_reader_t0.yaml --list      # đếm ảnh, không cần GPU
    HF_HUB_OFFLINE=1 /workspace/envs/qwen3vl/bin/python scripts/read_charts.py \
        --config configs/experiments/x5ic_reader_t0.yaml --model qwen3vl_32b --gpu-ok
--gpu-ok nghĩa là đã hỏi người cầm máy.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import read_chart30 as rc  # noqa: E402

from sciverx.chart_assist import extract_charts  # noqa: E402
from sciverx.config import load_config  # noqa: E402
from sciverx.evaluation.gold_access import load_gold  # noqa: E402
from sciverx.m1_prepare import work_dir  # noqa: E402
from sciverx.schemas import ClaimInput, OracleEvidenceLocator  # noqa: E402
from sciverx.utils.io import read_jsonl  # noqa: E402
from sciverx.verifier.stage import append_jsonl, chart_caption, chart_images, filter_claims, filter_evidence_kinds  # noqa: E402


def list_charts(cfg: dict) -> list[dict]:
    """Mọi ảnh biểu đồ của các claim trong config (kể cả claim trong danh sách loại, như pipeline)."""
    root = Path(cfg["paths"]["data_root"])
    claims = filter_evidence_kinds(filter_claims(read_jsonl(work_dir(cfg) / "claims_input.jsonl", ClaimInput), cfg), cfg)
    locs = {k: OracleEvidenceLocator.from_gold(g) for k, g in load_gold(work_dir(cfg) / "gold.jsonl").items()}
    items = [{**it, "path": root / it["image_path"], "caption": chart_caption(root, it)}
             for it in chart_images(root, claims, locs)]
    lost = [it["image_path"] for it in items if not it["path"].is_file()]
    if lost:
        raise rc.Stop(f"thiếu {len(lost)} file ảnh, vd {lost[:3]}")
    return sorted(items, key=lambda it: (-it["path"].stat().st_size, it["image_path"]))


def read_done(path: Path) -> list[dict]:
    """Bản ghi đã có; dòng cuối ghi dở (máy tắt giữa lúc ghi) bị bỏ để ảnh đó được đọc lại."""
    raw = path.read_bytes() if path.exists() else b""
    if raw and not raw.endswith(b"\n"):
        raw = raw[:raw.rfind(b"\n") + 1]
        path.write_bytes(raw)
    return [json.loads(x) for x in raw.decode("utf-8").splitlines()]


def read_all(items: list[dict], out: Path, reader: str, c1: dict, make_client, load_image) -> Counter:
    """Đọc các ảnh còn thiếu, ghi sau mỗi lô. Mỗi bản ghi mang tên model đọc; file của model khác thì dừng."""
    done = read_done(out)
    other = {r.get("reader") for r in done} - {reader}
    if other:
        raise rc.Stop(f"{out} đang chứa kết quả của {sorted(map(str, other))}; không trộn hai model")
    have = {r["image_path"] for r in done}
    todo = [it for it in items if it["image_path"] not in have]
    print(f"[{reader}] đã có {len(have)} ảnh, còn {len(todo)}", flush=True)
    counts = Counter(r["status"] for r in done)
    if todo:
        client, step = make_client(), int(c1.get("chunk_size", 64))
        for i in range(0, len(todo), step):
            part = [(it["image_path"], str(it["path"]), it["caption"]) for it in todo[i:i + step]]
            recs = [{**t.record(), "reader": reader} for t in extract_charts(part, client, c1, load_image)]
            append_jsonl(out, recs)
            counts.update(r["status"] for r in recs)
            print(f"[{reader}] {min(i + step, len(todo))}/{len(todo)} ảnh, {dict(counts)}", flush=True)
    return counts


def main(argv: list[str] | None = None) -> int:
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", choices=sorted(rc.MODELS))
    ap.add_argument("--list", action="store_true", help="chỉ đếm ảnh")
    ap.add_argument("--gpu-ok", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    items = list_charts(cfg)
    print(f"{len(items)} ảnh biểu đồ, {len({it['paper_id'] for it in items})} bài")
    if a.list:
        return 0
    if not a.model or not a.gpu_ok:
        raise rc.Stop("cần --model, và --gpu-ok sau khi đã hỏi người cầm máy")
    spec = rc.MODELS[a.model]
    if spec["model"] == cfg["verifier"]["model"]:
        raise rc.Stop("đây là model verifier; X5IC tự đọc bằng model này rồi")
    c1 = {**(cfg.get("c1") or {}), "max_chart_tokens": (cfg.get("chart_readings") or {}).get("max_chart_tokens")}
    if any(c1.get(k) != v for k, v in rc.C1.items()):
        raise rc.Stop(f"model đọc phải dùng đúng thiết lập của lượt thử 30 ảnh {rc.C1}, config có "
                      f"{ {k: c1.get(k) for k in rc.C1} }")
    from sciverx.verifier.run_vllm import preprocess_image_readable
    out = Path(cfg["chart_readings"]["file"])
    out.parent.mkdir(parents=True, exist_ok=True)
    reader = f"{spec['model']}@{spec['revision']}+white"      # khác tên với file đọc ảnh nền đen: không trộn được
    env = rc.preflight(a.model)
    with out.with_suffix(".env.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"reader": reader, **env}, ensure_ascii=False) + "\n")
    counts = read_all(items, out, reader, c1, lambda: rc.make_vllm(spec),
                      preprocess_image_readable)
    print(f"Xong: {out}  {dict(counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
