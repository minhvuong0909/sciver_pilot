"""PoT v3, bước 1: đo phần Python trên bảng thật, không cần GPU. Luật và ngưỡng: configs/experiments/cell_choice.yaml.

    python scripts/cell_choice.py --data-root D --work W [--show 12]                       # chỉ đọc nửa dev
    python scripts/cell_choice.py --data-root D --work W --measure dev|test --preds P --out O  # luật "số vắng" so với IMG
Nửa test chỉ đo được khi mọi file đã commit, và chỉ một lần (O đã có thì dừng).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from collections import Counter
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sciverx.config import load_config  # noqa: E402
from sciverx.evaluation.gold_access import load_gold  # noqa: E402
from sciverx.m1_prepare import work_dir  # noqa: E402
from sciverx.pot import cell_choice as cc  # noqa: E402
from sciverx.pot.stage import frames_for  # noqa: E402
from sciverx.schemas import ClaimInput, OracleEvidenceLocator  # noqa: E402
from sciverx.utils.io import read_jsonl  # noqa: E402
from sciverx.verifier.stage import _tables_by_paper  # noqa: E402

CONFIG = ROOT / "configs" / "experiments" / "cell_choice.yaml"


def study(cfg: dict, part: str = "dev") -> list[dict]:
    """Mỗi claim: phần đã che, số được hỏi, số tìm thấy trong bảng. Nhãn chỉ gắn vào để thống kê."""
    gold = load_gold(work_dir(cfg) / "gold.jsonl")
    claims = {c.claim_id: c for c in read_jsonl(work_dir(cfg) / "claims_input.jsonl", ClaimInput)}
    tables = _tables_by_paper(cfg, "G1")
    split = json.loads((ROOT / cfg["cell_choice"]["split"]).read_text(encoding="utf-8"))
    out = []
    for i in split[part]:
        loc = OracleEvidenceLocator.from_gold(gold[i])
        frames = frames_for(loc, tables.get(claims[i].paper_id, {}))
        text, ask, skip = cc.mask(claims[i].text)
        out.append({"id": i, "paper": claims[i].paper_id, "label": gold[i].label, "table_only": all(v["item_type"] == "table" for v in loc.visual_items),
                    "claim": claims[i].text, "masked": text, "skip": skip, "frames": frames, "ask": ask,
                    "found": {x.key: cc.locate(x, frames) for x in ask}})
    return out


def summary(rows: list[dict]) -> dict:
    asked = [r for r in rows if r["ask"]]
    found = {lab: [bool(r["found"][x.key]) for r in asked if r["label"] is lab for x in r["ask"]] for lab in (True, False)}
    share = lambda v: sum(v) / len(v) if v else 0.0  # noqa: E731
    return {"claim": len(rows), "ap_dung": share([bool(r["ask"]) for r in rows]), "so_hoi": sum(len(r["ask"]) for r in rows),
            "co_trong_bang_claim_dung": share(found[True]), "co_trong_bang_claim_sai": share(found[False]),
            "claim_dung_du_moi_so": share([all(r["found"].values()) for r in asked if r["label"]]),
            "claim_sai_du_moi_so": share([all(r["found"].values()) for r in asked if not r["label"]]),
            "bo_qua": dict(Counter(w for r in rows for _, w in r["skip"]))}


def rule(row: dict, img: bool | None) -> bool | None:
    """Luật "số vắng": có số được hỏi mà không ô nào khớp → sai; còn lại giữ câu trả lời IMG."""
    return False if row["ask"] and not all(row["found"].values()) else img


def compare(rows: list[dict], img: dict, seed: int, n_boot: int) -> dict:
    was = {r["id"]: img[r["id"]] == r["label"] for r in rows}
    now = {r["id"]: rule(r, img[r["id"]]) == r["label"] for r in rows}
    fixed, broken = [i for i in was if now[i] and not was[i]], [i for i in was if was[i] and not now[i]]
    n = len(fixed) + len(broken)
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(len(fixed), len(broken)) + 1)) / 2 ** n) if n else 1.0
    papers: dict[str, list[int]] = {}
    for r in rows:
        papers.setdefault(r["paper"], []).append(now[r["id"]] - was[r["id"]])
    keys, rnd, deltas = sorted(papers), random.Random(seed), []
    for _ in range(n_boot):
        pick = [x for k in rnd.choices(keys, k=len(keys)) for x in papers[k]]
        deltas.append(sum(pick) / len(pick))
    deltas.sort()
    ci = [deltas[int(.025 * n_boot)], deltas[int(.975 * n_boot) - 1]]
    delta = (len(fixed) - len(broken)) / len(rows)
    return {"claim": len(rows), "paper": len(keys), "img": sum(was.values()), "luat": sum(now.values()), "sua": fixed, "hong": broken,
            "delta": delta, "p": p, "ktc95": ci, "dat": delta > 0 and p < .05 and ci[0] > 0}


def committed() -> str:
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)  # noqa: E731
    names = ["configs/experiments/cell_choice.yaml", "configs/experiments/cell_choice_split.json", "scripts/cell_choice.py",
             "src/sciverx/pot/cell_choice.py", "src/sciverx/pot/table_frame.py", "src/sciverx/m5_numeric/tolerance.py"]
    if git("ls-files", "--error-unmatch", *names).returncode or git("diff", "--quiet", "HEAD", "--", *names).returncode:
        raise SystemExit("luật, tiêu chí hoặc cách chia claim chưa commit: commit trước khi đo nửa test")
    return git("rev-parse", "HEAD").stdout.strip()


def measure(cfg: dict, part: str, preds: Path, out: Path) -> dict:
    c = cfg["cell_choice"]
    if out.exists():
        raise SystemExit(f"{out} đã có: mỗi nửa chỉ đo một lần")
    if hashlib.sha256(preds.read_bytes()).hexdigest() != c["img_predictions_sha256"]:
        raise SystemExit("file câu trả lời IMG khác bản đã khóa")
    commit = committed() if part == "test" else ""
    img, rows = json.loads(preds.read_text(encoding="utf-8"))["IMG"], study(cfg, part)
    res = {"part": part, "commit": commit}
    for name, only in (("chi_bang", True), ("bang_va_bieu_do", False)):
        r = res[name] = compare([x for x in rows if x["table_only"] is only], img, c["seed"], c["bootstrap"])
        print(f"{name}: {r['claim']} claim, {r['paper']} paper | IMG đúng {r['img']}, luật đúng {r['luat']} | sửa {len(r['sua'])}, "
              f"hỏng {len(r['hong'])} | {100 * r['delta']:+.1f} điểm, p = {r['p']:.4f}, "
              f"KTC 95% [{100 * r['ktc95'][0]:.1f}; {100 * r['ktc95'][1]:.1f}]")
    print("TIÊU CHÍ CHÍNH (chỉ bảng):", "ĐẠT" if res["chi_bang"]["dat"] else "KHÔNG ĐẠT", "" if part == "test" else "(dev: không phải kết quả)")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root")
    ap.add_argument("--work")
    ap.add_argument("--show", type=int, default=0, help="in các claim đúng có số không tìm thấy trong bảng")
    ap.add_argument("--measure", choices=["dev", "test"])
    ap.add_argument("--preds", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    cfg = load_config(CONFIG)
    cfg["paths"].update({k: v for k, v in (("data_root", a.data_root), ("work", a.work)) if v})
    if a.measure:
        measure(cfg, a.measure, a.preds, a.out)
        return
    c, rows = cfg["cell_choice"], study(cfg)
    only = [r for r in rows if r["table_only"]]
    for name, part in (("chỉ bảng", only), ("bảng + biểu đồ", [r for r in rows if not r["table_only"]])):
        print(name, json.dumps(summary(part), ensure_ascii=False, default=lambda x: round(x, 3)))
    s = summary(only)
    for k, v, need in (("ap_dung", s["ap_dung"], c["min_applicable"]), ("co_trong_bang", s["co_trong_bang_claim_dung"], c["min_found"])):
        print(f"{k}: {100 * v:.1f}% (cần ≥ {100 * need:.0f}%) → {'ĐẠT' if v >= need else 'KHÔNG ĐẠT'}")
    miss = [(r, x) for r in only if r["label"] for x in r["ask"] if not r["found"][x.key]]
    for r, x in miss[:a.show]:
        print(f"- {r['id']} {x.key}={x.text} ({x.qualifier}) | {r['masked']}")


if __name__ == "__main__":
    main()
