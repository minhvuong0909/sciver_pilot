"""Biểu đồ tự vẽ để tìm vì sao Qwen đọc sai số. Thiết kế, luật chấm, tiêu chí: configs/experiments/synth_charts_t0.yaml.

  python scripts/synth_charts.py make  --out DIR              vẽ hình + đáp án (máy nhóm, CPU); ghi file khóa
  python scripts/synth_charts.py run   --out DIR --set thu    GPU: 36 hình thử
  python scripts/synth_charts.py run   --out DIR --set chinh  GPU: 540 hình, một lần, sau khi đã commit
  python scripts/synth_charts.py score --out DIR --set chinh  chấm tự động (CPU)

DIR/<set>/ gồm images/*.png, dap_an.jsonl, tra_loi.jsonl, ket_qua.json, tung_o.csv. Model chỉ nhận ảnh và chú thích chung.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sciverx.chart_assist import CHART_PROMPT, extract_charts  # noqa: E402
from sciverx.config import load_config  # noqa: E402
from sciverx.verifier.run_vllm import preprocess_image  # noqa: E402

CONFIG = ROOT / "configs" / "experiments" / "synth_charts_t0.yaml"
NAMES = ["Alpha", "Beta", "Gamma", "Delta", "Sigma", "Kappa", "Omega", "Theta"]
REGIONS = ["North", "South", "East", "West"]
CAPTION = "Score of each method in each region."
GAPS = (2, 5, 10, 20)
COUNTS = (2, 4, 8)
VERSIONS = [("bar", n, on) for n in COUNTS for on in (False, True)] + [("line", n, False) for n in COUNTS]
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf"]
W, H, SS = 1200, 750, 2                       # cỡ hình; vẽ gấp SS lần rồi thu nhỏ cho mịn
LEFT, RIGHT, TOP, BOTTOM = 100, 1180, 90, 660
vname = lambda kind, n, on: f"{kind}_{n}_{'on' if on else 'off'}"  # noqa: E731


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---------- số liệu ----------

def make_set(seed: int, which: str, k: int) -> dict:
    """Một bộ số: 8 nhóm × 4 vùng; `pair` là hai nhóm cạnh nhau có ở mọi bản."""
    r = random.Random(f"{seed}:{which}:{k}")
    names = r.sample(NAMES, 8)
    p = r.randrange(7)
    pair = names[p:p + 2]
    ok = [v for v in range(25, 93) if v % 5]
    val: dict = {n: {} for n in names}
    gaps = dict(zip(REGIONS, r.sample(GAPS, 4)))
    for g, d in gaps.items():
        low = r.choice([v for v in ok if v + d in ok])
        two = [low, low + d]
        r.shuffle(two)
        val[pair[0]][g], val[pair[1]][g] = two
        used = list(two)                          # mọi điểm trong một vùng cách nhau ≥ 2, để không điểm nào che điểm nào
        for n in names:
            if n not in pair:
                val[n][g] = r.choice([v for v in ok if all(abs(v - u) >= 2 for u in used)])
                used.append(val[n][g])
    extra = r.sample([n for n in names if n not in pair], 6)
    show = {n: [x for x in names if x in pair or x in extra[:n - 2]] for n in COUNTS}
    return {"set": f"{which}{k:02d}", "names": names, "pair": pair, "gaps": gaps, "values": val,
            "shown": {str(n): s for n, s in show.items()}}


# ---------- vẽ ----------

def draw(s: dict, kind: str, n: int, printed: bool):
    from PIL import Image, ImageDraw, ImageFont
    q = lambda *a: tuple(round(v * SS) for v in a)  # noqa: E731
    im = Image.new("RGB", q(W, H), "white")
    d = ImageDraw.Draw(im)
    font = lambda size: ImageFont.load_default(size * SS)  # noqa: E731
    y = lambda v: BOTTOM - (BOTTOM - TOP) * v / 100  # noqa: E731
    text = lambda x, yy, t, size, anchor: d.text(q(x, yy), t, fill="black", font=font(size), anchor=anchor)  # noqa: E731
    shown, color = s["shown"][str(n)], dict(zip(s["names"], COLORS))
    d.line([q(LEFT, TOP), q(LEFT, BOTTOM), q(RIGHT, BOTTOM)], fill="black", width=2 * SS)
    for t in range(0, 101, 20):
        d.line([q(LEFT - 8, y(t)), q(LEFT, y(t))], fill="black", width=2 * SS)
        text(LEFT - 14, y(t), str(t), 22, "rm")
    text(LEFT, TOP - 22, "Score", 22, "mm")
    gw = (RIGHT - LEFT) / len(REGIONS)
    cx = [LEFT + gw * (i + .5) for i in range(len(REGIONS))]
    for x, g in zip(cx, REGIONS):
        d.line([q(x, BOTTOM), q(x, BOTTOM + 8)], fill="black", width=2 * SS)
        text(x, BOTTOM + 28, g, 24, "mm")
    text((LEFT + RIGHT) / 2, BOTTOM + 66, "Region", 24, "mm")
    step = 128
    x0 = (LEFT + RIGHT) / 2 - step * len(shown) / 2 + 10
    for j, name in enumerate(shown):
        x = x0 + j * step
        if kind == "bar":
            d.rectangle([q(x, 20), q(x + 22, 38)], fill=color[name])
        else:
            d.line([q(x - 6, 29), q(x + 26, 29)], fill=color[name], width=3 * SS)
            d.ellipse([q(x + 5, 24), q(x + 15, 34)], fill=color[name])
        text(x + 32, 29, name, 20, "lm")
    for j, name in enumerate(shown):
        pts = [(x, y(s["values"][name][g])) for x, g in zip(cx, REGIONS)]
        if kind == "bar":
            bw = gw * .85 / len(shown)
            for (x, top), g in zip(pts, REGIONS):
                a = x - gw * .425 + j * bw
                d.rectangle([q(a, top), q(a + bw - 1, BOTTOM - 1)], fill=color[name])
                if printed:
                    text(a + bw / 2, top - 11, str(s["values"][name][g]), 17, "mm")
        else:
            d.line([q(*p) for p in pts], fill=color[name], width=3 * SS)
            for x, yy in pts:
                d.ellipse([q(x - 5, yy - 5), q(x + 5, yy + 5)], fill=color[name])
    return im.resize((W, H), Image.LANCZOS)


def make(cfg: dict, out: Path) -> dict:
    c, digests = cfg["synth"], {}
    for which, n in (("thu", c["trial_sets"]), ("chinh", c["sets"])):
        img = out / which / "images"
        img.mkdir(parents=True, exist_ok=True)
        if (out / which / "tra_loi.jsonl").exists():
            raise SystemExit(f"{out / which} đã có câu trả lời của model: không vẽ lại đè lên")
        sets = [make_set(c["seed"], which, k) for k in range(n)]
        for s in sets:
            for v in VERSIONS:
                draw(s, *v).save(img / f"{s['set']}_{vname(*v)}.png")
        (out / which / "dap_an.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in sets),
                                                  encoding="utf-8", newline="\n")
        digests[which] = digest(out / which)
        print(f"{which}: {n} bộ số, {n * len(VERSIONS)} hình → {out / which}")
    lock = {"prompt_sha256": sha(CHART_PROMPT.format(caption=CAPTION).encode()), "versions": [vname(*v) for v in VERSIONS], **digests}
    (ROOT / c["lock"]).write_text(json.dumps(lock, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return lock


def digest(folder: Path) -> dict:
    pngs = sorted((folder / "images").glob("*.png"))
    return {"images": len(pngs), "answers_sha256": sha((folder / "dap_an.jsonl").read_bytes()),
            "images_sha256": sha("".join(f"{p.name} {sha(p.read_bytes())}\n" for p in pngs).encode())}


# ---------- chạy model ----------

class Recorder:
    """Giữ nguyên văn câu trả lời; request gửi đi không đổi."""

    def __init__(self, llm):
        self.llm, self.seen = llm, []

    def generate(self, reqs):
        self.seen = self.llm.generate(reqs)
        return self.seen


def committed(cfg: dict) -> str:
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)  # noqa: E731
    names = [str(CONFIG), str(ROOT / cfg["synth"]["lock"]), str(Path(__file__)), str(ROOT / "src/sciverx/chart_assist.py")]
    if git("ls-files", "--error-unmatch", *names).returncode or git("diff", "--quiet", "HEAD", "--", *names).returncode:
        raise SystemExit("tiêu chí, file khóa hoặc code chưa commit: commit trước khi chạy bộ chính")
    return git("rev-parse", "HEAD").stdout.strip()


def answers(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def run(cfg: dict, out: Path, which: str, commit: str, llm=None) -> None:
    c, folder = cfg["synth"], out / which
    lock = json.loads((ROOT / c["lock"]).read_text(encoding="utf-8"))
    if digest(folder) != lock[which] or sha(CHART_PROMPT.format(caption=CAPTION).encode()) != lock["prompt_sha256"]:
        raise SystemExit("hình, đáp án hoặc prompt khác bản đã khóa; không chạy")
    path = folder / "tra_loi.jsonl"
    done = {r["image"] for r in answers(path)}
    todo = [p for p in sorted((folder / "images").glob("*.png")) if p.name not in done]
    if not todo:
        raise SystemExit(f"{path} đã đủ câu trả lời: mỗi bộ chỉ chạy một lần")
    if llm is None:  # pragma: no cover - GPU
        from sciverx.verifier.run_vllm import VllmClient
        v = cfg["verifier"]
        llm = VllmClient(v["model"], v.get("max_model_len", 32768), v.get("limit_mm_per_prompt"), revision=v.get("revision"),
                         engine=v.get("engine"), patches=v.get("patches"))
    t = time.monotonic()
    for i in range(0, len(todo), c["chunk_size"]):
        part, rec = todo[i:i + c["chunk_size"]], Recorder(llm)
        got = extract_charts([(p.name, str(p), CAPTION) for p in part], rec, c, preprocess_image)
        with path.open("a", encoding="utf-8", newline="\n") as f:
            for ct, resp in zip(got, rec.seen):
                f.write(json.dumps({"image": ct.image_path, "status": ct.status, "table": ct.table, "raw_text": resp.text,
                                    "finish_reason": resp.finish_reason, "prompt_tokens": resp.prompt_tokens,
                                    "output_tokens": resp.output_tokens, "commit": commit}, ensure_ascii=False) + "\n")
        print(f"{min(i + len(part), len(todo))}/{len(todo)} hình, {time.monotonic() - t:.0f} giây", flush=True)
    (folder / "run.json").write_text(json.dumps({"commit": commit, "model": cfg["verifier"]["model"], "runtime": getattr(llm, "runtime", {}),
                                                 "seconds": round(time.monotonic() - t, 1)}, ensure_ascii=False, indent=1, default=str),
                                     encoding="utf-8")
    print("trạng thái:", dict(Counter(r["status"] for r in answers(path))))


# ---------- chấm ----------

_NUM = re.compile(r"[~≈]?\s*(-?\d+(?:\.\d+)?)\s*%?")


def number(cell: str) -> float | None:
    m = _NUM.fullmatch(cell.strip().strip("*"))
    return float(m.group(1)) if m else None


def find(names: list[str], cells: list[str]) -> str | None:
    """Tên duy nhất có mặt trong các ô chữ; nhiều tên thì coi như không rõ."""
    hit = {n for n in names for c in cells if re.search(rf"\b{n}\b", c, re.I)}
    return hit.pop() if len(hit) == 1 else None


def read_cells(table: str) -> dict[tuple[str, str], float]:
    """Bảng Markdown → {(nhóm, vùng): số}. Nhận bảng ngang, bảng xoay và bảng dài; ô ghi hai lần lấy lần đầu."""
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in table.splitlines() if ln.startswith("|")]
    out: dict[tuple[str, str], float] = {}
    if not rows:
        return out
    for row in rows[2:]:
        words = [c for c in row if number(c) is None]
        for head, cell in zip(rows[0], row):
            v = number(cell)
            name, region = find(NAMES, [head]) or find(NAMES, words), find(REGIONS, [head]) or find(REGIONS, words)
            if v is not None and name and region:
                out.setdefault((name, region), v)
    return out


def sign_flip(d: list[float], seed: int, n: int = 20000) -> float:
    r, obs = random.Random(seed), abs(sum(d))
    hit = sum(abs(sum(x if r.random() < .5 else -x for x in d)) >= obs - 1e-9 for _ in range(n))
    return (hit + 1) / (n + 1)


def boot(d: list[float], seed: int, n: int = 5000) -> list[float]:
    r = random.Random(seed)
    m = sorted(sum(r.choices(d, k=len(d))) / len(d) for _ in range(n))
    return [m[int(.025 * n)], m[int(.975 * n) - 1]]


def holm(ps: dict[str, float]) -> dict[str, float]:
    out, top = {}, 0.0
    for i, (k, p) in enumerate(sorted(ps.items(), key=lambda x: x[1])):
        top = max(top, min(1.0, p * (len(ps) - i)))
        out[k] = top
    return out


def score(cfg: dict, out: Path, which: str) -> dict:
    c, folder = cfg["synth"], out / which
    lock = json.loads((ROOT / c["lock"]).read_text(encoding="utf-8"))
    if digest(folder) != lock[which]:
        raise SystemExit("hình hoặc đáp án khác bản đã khóa")
    sets, ans = answers(folder / "dap_an.jsonl"), {r["image"]: r for r in answers(folder / "tra_loi.jsonl")}
    need = [f"{s['set']}_{vname(*v)}.png" for s in sets for v in VERSIONS]
    if set(need) != set(ans):
        raise SystemExit(f"chưa đủ câu trả lời: {len(set(need) & set(ans))}/{len(need)} hình")
    mean = lambda x: sum(x) / len(x) if x else 0.0  # noqa: E731
    acc: dict = {}                                   # (bộ, bản) → tỉ lệ đúng trên 8 ô của cặp
    wide: dict = {}
    order: dict = {}                                 # (bộ, bản, mức chênh) → dung | bang | nguoc | thieu
    cells = []
    for s in sets:
        for v in VERSIONS:
            name = vname(*v)
            got = read_cells(ans[f"{s['set']}_{name}.png"]["table"])
            hit, hit5 = [], []
            for n in s["shown"][str(v[1])]:
                for g in REGIONS:
                    true, read = s["values"][n][g], got.get((n, g))
                    good = read is not None and abs(read - true) <= c["tolerance"]
                    cells.append([s["set"], name, n, g, int(n in s["pair"]), true, "" if read is None else read, int(good)])
                    if n in s["pair"]:
                        hit.append(good)
                        hit5.append(read is not None and abs(read - true) <= c["tolerance_wide"])
            acc[s["set"], name], wide[s["set"], name] = mean(hit), mean(hit5)
            a, b = s["pair"]
            for g, gap in s["gaps"].items():
                x, y = got.get((a, g)), got.get((b, g))
                order[s["set"], name, gap] = ("thieu" if x is None or y is None else "bang" if x == y else
                                              "dung" if (x > y) == (s["values"][a][g] > s["values"][b][g]) else "nguoc")
    ids, seed = [s["set"] for s in sets], c["seed"]
    off = [vname("bar", n, False) for n in COUNTS]
    on = [vname("bar", n, True) for n in COUNTS]
    line = [vname("line", n, False) for n in COUNTS]
    avg = lambda table, i, vs: mean([table[i, v] for v in vs])  # noqa: E731
    right = lambda i, gap: mean([order[i, v, gap] == "dung" for v in off])  # noqa: E731

    def test(d: list[float]) -> dict:
        return {"chenh": mean(d), "p": sign_flip(d, seed), "ktc95": boot(d, seed)}

    printed = mean([avg(acc, i, on) for i in ids])
    main = test([avg(acc, i, on) - avg(acc, i, off) for i in ids])
    side = {"so_nhom": test([acc[i, off[0]] - acc[i, off[2]] for i in ids]),
            "muc_chenh": test([right(i, 20) - right(i, 2) for i in ids]),
            "cot_duong": test([avg(acc, i, off) - avg(acc, i, line) for i in ids])}
    for k, p in holm({k: t["p"] for k, t in side.items()}).items():
        side[k]["p_holm"] = p
    usable = printed >= c["min_printed"]
    passed = usable and main["chenh"] >= c["min_gain"] and main["p"] < .05 and main["ktc95"][0] > 0
    kinds = {"bar_on": on, "bar_off": off, "line_off": line}
    reads = {k: [float(r[6]) for r in cells if r[1] in vs and r[6] != ""] for k, vs in kinds.items()}
    res = {"bo_so": len(ids), "dung_duoc": usable, "o_dung_khi_co_in": printed, "chinh": main, "dat_chinh": passed, "phu": side,
           "o_dung": {vname(*v): mean([acc[i, vname(*v)] for i in ids]) for v in VERSIONS},
           "o_dung_dung_sai_5": {vname(*v): mean([wide[i, vname(*v)] for i in ids]) for v in VERSIONS},
           "thu_tu": {k: {str(gap): dict(Counter(order[i, v, gap] for i in ids for v in vs)) for gap in GAPS} for k, vs in kinds.items()},
           "ghi_tron": {k: {"chia_het_5": mean([x % 5 == 0 for x in v]), "chia_het_10": mean([x % 10 == 0 for x in v])}
                        for k, v in reads.items()},
           "trang_thai": dict(Counter(r["status"] for r in ans.values()))}
    (folder / "ket_qua.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    with (folder / "tung_o.csv").open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows([["bo", "ban", "nhom", "vung", "thuoc_cap", "so_that", "qwen_ghi", "dung"], *cells])
    report(res, which)
    return res


def report(r: dict, which: str) -> None:
    pc = lambda x: f"{100 * x:.1f}"  # noqa: E731
    if which != "chinh":
        print("BỘ THỬ: chỉ để xem code chạy, không phải kết quả")
    print(f"{r['bo_so']} bộ số | trạng thái {r['trang_thai']}")
    print("Ô đúng (%, 8 ô của cặp):", {k: pc(v) for k, v in r["o_dung"].items()})
    for k, t in [("CHÍNH có in − không in", r["chinh"]), *r["phu"].items()]:
        extra = f", Holm {t['p_holm']:.4f}" if "p_holm" in t else ""
        print(f"{k}: {pc(t['chenh'])} điểm, p = {t['p']:.4f}{extra}, KTC 95% [{pc(t['ktc95'][0])}; {pc(t['ktc95'][1])}]")
    print("Thứ tự cao thấp theo mức chênh:", json.dumps(r["thu_tu"], ensure_ascii=False))
    print("Số Qwen ghi chia hết cho 5 / 10:", {k: f"{pc(v['chia_het_5'])} / {pc(v['chia_het_10'])}" for k, v in r["ghi_tron"].items()})
    print("KẾT LUẬN:", "bản có in số dưới 90%: không dùng được" if not r["dung_duoc"] else "ĐẠT tiêu chí chính" if r["dat_chinh"]
          else "KHÔNG ĐẠT tiêu chí chính")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["make", "run", "score"])
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "synth_charts")
    ap.add_argument("--set", dest="which", choices=["thu", "chinh"], default="thu")
    a = ap.parse_args(argv)
    cfg = load_config(CONFIG)
    if a.cmd == "make":
        make(cfg, a.out)
    elif a.cmd == "run":
        run(cfg, a.out, a.which, committed(cfg) if a.which == "chinh" else "")
    else:
        score(cfg, a.out, a.which)


if __name__ == "__main__":
    main()
