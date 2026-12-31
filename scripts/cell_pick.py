"""PoT v3 bước 2: Qwen chọn ô. Luật và ngưỡng: configs/experiments/cell_pick_t0.yaml.

    python scripts/cell_pick.py lock  --data-root D --work W                    # chọn số, ghi đáp án và mã prompt (trên máy, một lần)
    python scripts/cell_pick.py show  --data-root D --work W --set thu --n 2    # xem câu hỏi gửi Qwen
    python scripts/cell_pick.py run   --set thu|chinh [--out O]                 # Pod, GPU; "chinh" chạy thu → chinh → vang, chỉ khi đã commit
    python scripts/cell_pick.py score --set thu|chinh [--out O]                      # chấm, không cần GPU
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sciverx.config import load_config  # noqa: E402
from sciverx.data.loader import load_paper  # noqa: E402
from sciverx.evaluation.gold_access import load_gold  # noqa: E402
from sciverx.m1_prepare import work_dir  # noqa: E402
from sciverx.pot import cell_choice as cc  # noqa: E402
from sciverx.pot.cell_pick import DESCRIBE, NONE, PROMPT_ID, Item, describe, hide_one, pick, prompt  # noqa: E402
from sciverx.pot.stage import frames_for  # noqa: E402
from sciverx.schemas import ClaimInput, OracleEvidenceLocator  # noqa: E402
from sciverx.utils.io import read_jsonl  # noqa: E402
from sciverx.verifier.build_inputs import _caption  # noqa: E402
from sciverx.verifier.run_vllm import preprocess_image  # noqa: E402
from sciverx.verifier.stage import _tables_by_paper  # noqa: E402

CONFIG = ROOT / "configs" / "experiments" / "cell_pick_t0.yaml"
SETS = ("thu", "chinh", "vang")
GUARDED = ["configs/experiments/cell_pick_t0.yaml", "configs/experiments/cell_pick_items.json", "configs/experiments/x1_cloud_full_t0.yaml",
           "scripts/cell_pick.py", "src/sciverx/llm.py", "src/sciverx/pot/cell_pick.py", "src/sciverx/pot/cell_choice.py",
           "src/sciverx/pot/table_frame.py", "src/sciverx/verifier/run_vllm.py"]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Data:
    """Dữ liệu dựng câu hỏi. `locators` không mang nhãn; nhãn chỉ dùng khi chọn số ở bước lock."""

    def __init__(self, cfg: dict):
        self.root = Path(cfg["paths"]["data_root"])
        self.claims = {c.claim_id: c for c in read_jsonl(work_dir(cfg) / "claims_input.jsonl", ClaimInput)}
        self.gold = load_gold(work_dir(cfg) / "gold.jsonl")
        self.tables = _tables_by_paper(cfg, "G1")

    def visuals(self, cid: str) -> list[dict]:
        return OracleEvidenceLocator.from_gold(self.gold[cid]).visual_items

    def frames(self, cid: str) -> list[dict]:
        return frames_for(OracleEvidenceLocator.from_gold(self.gold[cid]), self.tables.get(self.claims[cid].paper_id, {}))

    def item(self, cid: str, key: str, load_image=None) -> Item:
        paper = load_paper(self.root, f"papers/{self.claims[cid].paper_id}.json")
        vis, frames = [v for v in self.visuals(cid) if v["item_type"] == "table"], self.frames(cid)
        if len(vis) != len(frames):
            raise SystemExit(f"{cid}: có bảng không đọc được")
        return Item(cid, key, hide_one(self.claims[cid].text, key), frames, [_caption(paper, "table", v["item_id"]) for v in vis],
                    [load_image(self.root / v["image_path"]) for v in vis] if load_image else [])


def choose(d: Data, cfg: dict) -> dict[str, list]:
    """Luật cố định → {bộ: [[claim_id, khóa, [bảng, hàng, cột]]]}, vị trí đếm từ 0."""
    c, out = cfg["cell_pick"], {"thu": [], "chinh": [], "vang": []}
    for cid in json.loads((ROOT / c["split"]).read_text(encoding="utf-8"))["dev"]:
        if d.gold[cid].label is not True:
            continue
        frames = d.frames(cid)
        masked, ask, _ = cc.mask(d.claims[cid].text)
        name = "chinh" if all(v["item_type"] == "table" for v in d.visuals(cid)) else "thu"
        for x in ask:
            hit = cc.locate(x, frames)
            if f"@[{x.key}]" in masked:
                continue
            if not hit:
                out["vang"].append([cid, x.key, None])
            elif len(hit) == 1:
                out[name].append([cid, x.key, [int(p[1:]) - 1 for p in hit[0]]])
    first = {}
    for r in sorted(out["thu"], key=lambda r: sha(f"{c['seed']}:{r[0]}:{r[1]}")):
        first.setdefault(r[0], r)
    out["thu"] = list(first.values())[:c["trial"]]
    return out


def prompt_hash(items: list[Item]) -> str:
    """Mã của mọi câu hỏi đầu tiên, hai lượt: phát hiện dữ liệu, bảng hay câu hỏi khác bản đã khóa."""
    return sha(DESCRIBE + "\n".join(prompt(it, "table" if len(it.frames) > 1 else "row", f, 0)[0] for it in items for f in (False, True)))


def lock(cfg: dict) -> None:
    d = Data(cfg)
    sets = choose(d, cfg)
    res = {"prompt_id": PROMPT_ID, "rule": "xem configs/experiments/cell_pick_t0.yaml"}
    for name, rows in sets.items():
        res[name] = {"prompts_sha256": prompt_hash([d.item(r[0], r[1]) for r in rows]), "items": rows}
        print(name, len(rows), "số,", len({r[0] for r in rows}), "claim")
    text = json.dumps(res, ensure_ascii=False, separators=(",", ":")).replace('["validation', '\n["validation')
    (ROOT / cfg["cell_pick"]["items"]).write_text(text + "\n", encoding="utf-8", newline="\n")


def locked(cfg: dict, which: str) -> dict:
    return json.loads((ROOT / cfg["cell_pick"]["items"]).read_text(encoding="utf-8"))[which]


def committed() -> str:
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)  # noqa: E731
    if git("ls-files", "--error-unmatch", *GUARDED).returncode or git("diff", "--quiet", "HEAD", "--", *GUARDED).returncode:
        raise SystemExit("tiêu chí, câu hỏi hoặc code chưa commit: commit trước khi chạy bộ chính")
    return git("rev-parse", "HEAD").stdout.strip()


def run(cfg: dict, which: str, out: Path, llm=None, load_image=preprocess_image):
    path = out / which / "chon_o.json"
    if path.exists():
        raise SystemExit(f"{path} đã có: mỗi bộ chỉ chạy một lần")
    commit = committed() if which != "thu" else ""
    lk, d = locked(cfg, which), Data(cfg)
    items = [d.item(r[0], r[1], load_image) for r in lk["items"]]
    if prompt_hash(items) != lk["prompts_sha256"]:
        raise SystemExit("câu hỏi hoặc bảng khác bản đã khóa; không chạy")
    if llm is None:  # pragma: no cover - GPU
        from sciverx.verifier.run_vllm import VllmClient
        v = cfg["verifier"]
        llm = VllmClient(v["model"], v.get("max_model_len", 32768), v.get("limit_mm_per_prompt"), revision=v.get("revision"),
                         engine=v.get("engine"), patches=v.get("patches"))
    t = time.monotonic()
    describe(items, llm.generate)
    one, two = (pick(items, llm.generate, f) for f in (False, True))
    res = {"set": which, "commit": commit, "model": cfg["verifier"]["model"], "prompt_id": PROMPT_ID, "runtime": getattr(llm, "runtime", {}),
           "seconds": round(time.monotonic() - t, 1),
           "picks": [{"claim_id": i.claim_id, "key": i.key, "what": i.what, "luot1": a, "luot2": b} for i, a, b in zip(items, one, two)]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
    codes = [a for g in one + two for a in g["raw"].values()]
    if which == "thu" and (not all(i.what for i in items) or not all(a == NONE or a[:1] in "TRC" and a[1:].isdigit() for a in codes)):
        raise SystemExit("phần thử có câu tả rỗng hoặc mã ngoài danh sách: dừng trước bộ chính")
    print(f"xong {len(items)} số, {res['seconds']} giây → {path}")
    return llm


def cell_of(g: dict) -> tuple | None:
    return None if None in (g["table"], g["row"], g["col"]) else (g["table"], g["row"], g["col"])


def score(cfg: dict, which: str, out: Path) -> dict:
    c, rows = cfg["cell_pick"], locked(cfg, which)["items"]
    picks = {(p["claim_id"], p["key"]): p for p in json.loads((out / which / "chon_o.json").read_text(encoding="utf-8"))["picks"]}
    if set(picks) != {(r[0], r[1]) for r in rows}:
        raise SystemExit("kết quả không đủ hoặc thừa số so với danh sách đã khóa")
    if which == "vang":
        return score_absent(rows, picks, out)
    data, where = [], Counter()
    for cid, key, want in rows:
        a, b = cell_of(picks[cid, key]["luot1"]), cell_of(picks[cid, key]["luot2"])
        data.append((cid, a == tuple(want), a is not None and a == b))
        if a != tuple(want):
            got = picks[cid, key]["luot1"]
            where["khong_chon" if a is None else next(n for n, k, w in zip(("sai_bang", "sai_hang", "sai_cot"), ("table", "row", "col"), want)
                                                     if got[k] != w)] += 1
    sure = [ok for _, ok, s in data if s]
    by: dict[str, list] = {}
    for r in data:
        by.setdefault(r[0], []).append(r)
    rnd, boot = random.Random(c["seed"]), []
    for _ in range(c["bootstrap"]):
        s = [ok for k in rnd.choices(sorted(by), k=len(by)) for _, ok, sure_ in by[k] if sure_]
        if s:
            boot.append(sum(s) / len(s))
    boot.sort()
    n = len(data)
    res = {"set": which, "so": n, "claim": len(by), "dung_luot1": sum(ok for _, ok, _ in data) / n, "sai_o_buoc": dict(where),
           "chac": len(sure), "phu": len(sure) / n, "dung_khi_chac": sum(sure) / len(sure) if sure else 0.0,
           "ktc95": [boot[int(.025 * len(boot))], boot[int(.975 * len(boot)) - 1]] if boot else None}
    print(f"lượt 1 đúng ô: {100 * res['dung_luot1']:.1f}% của {n} số | sai: {dict(where)}")
    print(f"chắc (hai lượt cùng ô): {len(sure)}/{n} = {100 * res['phu']:.1f}% (cần ≥ {100 * c['min_coverage']:.0f}%)")
    print(f"đúng khi chắc: {100 * res['dung_khi_chac']:.1f}% (cần ≥ {100 * c['min_precision']:.0f}%), KTC 95% {res['ktc95']}")
    (out / which / "ket_qua.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return res


def score_absent(rows: list, picks: dict, out: Path) -> dict:
    """Số không nằm ở ô nào: câu trả lời nên là NONE. "Chọn bừa mà chắc" = hai lượt cùng ra một ô."""
    a, b = ([cell_of(picks[r[0], r[1]][k]) for r in rows] for k in ("luot1", "luot2"))
    res = {"set": "vang", "so": len(rows), "claim": len({r[0] for r in rows}), "none_luot1": sum(x is None for x in a) / len(rows),
           "chon_bua_ma_chac": sum(x is not None and x == y for x, y in zip(a, b)) / len(rows)}
    print(f"số vắng: {len(rows)} | lượt 1 trả NONE {100 * res['none_luot1']:.1f}% | chọn bừa mà chắc {100 * res['chon_bua_ma_chac']:.1f}%")
    (out / "vang" / "ket_qua.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return res


def verdict(cfg: dict, out: Path) -> dict:
    """Kết luận của bộ chính: phải đạt cả ba điều kiện."""
    c, a, b = cfg["cell_pick"], score(cfg, "chinh", out), score(cfg, "vang", out)
    res = {"dung_khi_chac": a["dung_khi_chac"] >= c["min_precision"], "phu": a["phu"] >= c["min_coverage"],
           "chon_bua": b["chon_bua_ma_chac"] <= c["max_absent_guess"]}
    res["dat"] = all(res.values())
    for k in ("dung_khi_chac", "phu", "chon_bua"):
        print(f"  {k}: {'đạt' if res[k] else 'không đạt'}")
    print("TIÊU CHÍ CHÍNH:", "ĐẠT" if res["dat"] else "KHÔNG ĐẠT")
    (out / "chinh" / "ket_luan.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["lock", "show", "run", "score"])
    ap.add_argument("--set", choices=SETS, default="thu")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "cell_pick")
    ap.add_argument("--data-root")
    ap.add_argument("--work")
    ap.add_argument("--n", type=int, default=2)
    a = ap.parse_args(argv)
    cfg = load_config(CONFIG)
    cfg["paths"].update({k: v for k, v in (("data_root", a.data_root), ("work", a.work)) if v})
    if a.cmd == "lock":
        lock(cfg)
    elif a.cmd == "run":
        llm = None
        for which in ("thu", "chinh", "vang") if a.set == "chinh" else (a.set,):
            llm = run(cfg, which, a.out, llm)
    elif a.cmd == "score":
        verdict(cfg, a.out) if a.set == "chinh" else score(cfg, a.set, a.out)
    else:
        d = Data(cfg)
        for cid, key, want in locked(cfg, a.set)["items"][:a.n]:
            t, r, _ = want or (0, 0, 0)
            it = d.item(cid, key)
            for step in (["table"] if len(it.frames) > 1 else []) + ["row", "column"]:
                print(f"===== {cid} {key} {step}\n{prompt(it, step, False, t, r)[0]}\n")


if __name__ == "__main__":
    main()
