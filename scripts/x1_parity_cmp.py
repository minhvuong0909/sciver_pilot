"""So parity X1 trên một máy: IMG của pipeline có lệch code gốc nhiều hơn code gốc tự lệch không.

Tiêu chí (docs/DEVIATIONS.md, "Tiêu chí parity X1"): với mỗi claim, ghi IMG có lệch B0 lượt 1
không và B0 lượt 2 có lệch B0 lượt 1 không (kết luận chặt v2, pred_new). Đạt khi McNemar chính
xác giữa hai cột đó cho p ≥ 0,05, không câu trả lời rỗng, không claim lỗi chạy.

    python scripts/x1_parity_cmp.py --claims configs/experiments/x1_khoa_t0_parity_ids.txt \
        --b0 outputs/b0_cloud/t0_run1/Qwen2.5-VL-7B-Instruct.json \
        --b0-rerun outputs/b0_cloud/t0_parity_rerun/Qwen2.5-VL-7B-Instruct.json \
        --img outputs/runs/<run_id parity>/IMG/verifier_outputs.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path

from sciverx.verifier.scoring import pred_new


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def _ids(path: str) -> list[str]:
    out = [ln.split("#", 1)[0].strip() for ln in Path(path).read_text(encoding="utf-8").splitlines()]
    return [i for i in out if i]


def _b0(path: str) -> dict[str, str]:
    return {q["claim_id"]: q.get("response") or "" for q in json.loads(Path(path).read_text(encoding="utf-8"))}


def _img(path: str, sample: str) -> dict[str, dict]:
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            o = json.loads(line)
            if o.get("sample_name") == sample:
                out[o["claim_id"]] = o
    return out


def compare(ids: list[str], b0: dict[str, str], rerun: dict[str, str], img: dict[str, dict]) -> dict:
    missing = {k: [i for i in ids if i not in d] for k, d in (("b0", b0), ("b0_rerun", rerun), ("img", img))}
    rows = []
    for i in ids:
        if any(i in m for m in missing.values()):
            continue
        p1, p2, pi = pred_new(b0[i]), pred_new(rerun[i]), img[i].get("pred_new")
        rows.append({"claim_id": i, "b0": p1, "b0_rerun": p2, "img": pi,
                     "img_dis": pi != p1, "rerun_dis": p2 != p1,
                     "empty": not b0[i].strip() or not rerun[i].strip() or not (img[i].get("response") or "").strip(),
                     "img_error": img[i].get("status") == "error"})
    only_img = sum(r["img_dis"] and not r["rerun_dis"] for r in rows)
    only_rerun = sum(r["rerun_dis"] and not r["img_dis"] for r in rows)
    p = mcnemar_exact(only_img, only_rerun)
    empty = [r["claim_id"] for r in rows if r["empty"]]
    errors = [r["claim_id"] for r in rows if r["img_error"]]
    ok = not any(missing.values()) and not empty and not errors and p >= 0.05
    return {"n": len(rows), "missing": missing, "img_agree_b0": sum(not r["img_dis"] for r in rows),
            "rerun_agree_b0": sum(not r["rerun_dis"] for r in rows),
            "img_agree_rerun": sum(r["img"] == r["b0_rerun"] for r in rows),
            "only_img_disagrees": only_img, "only_rerun_disagrees": only_rerun, "mcnemar_p": p,
            "empty": empty, "img_errors": errors, "pass": ok, "rows": rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--claims", required=True)
    ap.add_argument("--b0", required=True, help="kết quả code gốc lượt 1 (JSON như main.py)")
    ap.add_argument("--b0-rerun", required=True, help="kết quả code gốc lượt 2 trên cùng claim")
    ap.add_argument("--img", required=True, help="IMG/verifier_outputs.jsonl của lượt parity")
    ap.add_argument("--sample", default="t0")
    ap.add_argument("--out", default=None, help="ghi kết quả JSON (mặc định cạnh --img)")
    a = ap.parse_args(argv)
    res = compare(_ids(a.claims), _b0(a.b0), _b0(a.b0_rerun), _img(a.img, a.sample))
    out = Path(a.out) if a.out else Path(a.img).parent.parent / "eval" / "parity_cmp.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    n = res["n"]
    # chỉ ASCII: console Windows (cp1252) không in được tiếng Việt
    print(f"[parity] n={n} | IMG~B0 {res['img_agree_b0']}/{n} | B0 rerun~B0 {res['rerun_agree_b0']}/{n} | "
          f"IMG~rerun {res['img_agree_rerun']}/{n}")
    print(f"[parity] only IMG disagrees {res['only_img_disagrees']}, only rerun disagrees "
          f"{res['only_rerun_disagrees']}, McNemar p={res['mcnemar_p']:.3g}")
    print(f"[parity] missing={ {k: len(v) for k, v in res['missing'].items()} } empty={len(res['empty'])} "
          f"img_errors={len(res['img_errors'])} -> {'PASS' if res['pass'] else 'FAIL'} ({out})")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
