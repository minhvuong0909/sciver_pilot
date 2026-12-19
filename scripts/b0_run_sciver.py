"""Chạy code SciVer GỐC (B0) trên tập claim của nhóm, cho phép đặt temperature (vd 0).

main.py của SciVer không có tham số temperature (luôn dùng GENERATION_TEMPERATURE = 1.0), nên
script này gọi đúng hàm `generate_response` mà main.py gọi, với cùng prompt CoT, cùng
max_tokens (MAX_TOKENS = 10240), một lần cho cả tập như main.py. Chỉ khác:
  - `temperature` truyền vào (mặc định 0, như lượt Original T=0 của Khoa);
  - `--revision`: ghim bản model trên Hugging Face (code gốc không ghim; bản mới nhất hiện là
    cùng commit cc594898 nên kết quả như nhau, ghim để không đổi khi Qwen cập nhật);
  - `--claims`: chỉ chạy một phần (vd 20 claim parity).
Không sửa repo SciVer, không đổi tham số LLM(...) nào khác (không cpu_offload, không vá WSL).

Đầu vào: `<work>/b0/subset.json` do `python -m sciverx b0-subset --config ...` ghi (đường dẫn
tuyệt đối, có khóa claim_id). Đầu ra: JSON như main.py ghi (mỗi dòng của subset thêm `response`),
và `run_meta.json` cạnh đó (phiên bản, GPU, thời gian). Nhập vào lượt chạy bằng `b0-import`.

    python scripts/b0_run_sciver.py --sciver-dir third_party/SciVer \
        --subset data/processed/validation/b0/subset.json \
        --out outputs/b0_cloud/t0_run1/Qwen2.5-VL-7B-Instruct.json --temperature 0
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
SCIVER_COMMIT = "0a97282dec3f500e0b10d12ea4d3b3eaf19993e3"


def _claim_ids(path: str | None) -> set[str] | None:
    if not path:
        return None
    ids = [ln.split("#", 1)[0].strip() for ln in Path(path).read_text(encoding="utf-8").splitlines()]
    return {i for i in ids if i}


def _versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for p in ("vllm", "torch", "transformers"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    try:
        out["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                     "--format=csv,noheader"], capture_output=True, text=True,
                                    check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        out["gpu"] = None
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sciver-dir", default="third_party/SciVer")
    ap.add_argument("--subset", required=True)
    ap.add_argument("--out", required=True, help="file JSON kết quả (như main.py ghi)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--revision", default="cc594898137f460bfe9f0759e9844b3ce807cfb5",
                    help="'' để không ghim (đúng code gốc)")
    ap.add_argument("--claims", default=None, help="file danh sách claim_id; mặc định cả subset")
    a = ap.parse_args(argv)

    sciver = Path(a.sciver_dir).resolve()
    head = subprocess.run(["git", "-C", str(sciver), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != SCIVER_COMMIT:
        print(f"[b0-run] SciVer phải ở commit {SCIVER_COMMIT[:7]}, đang ở {head[:7] or '?'}", file=sys.stderr)
        return 2
    out = Path(a.out).resolve()
    if out.exists():
        print(f"[b0-run] đã có {out}, bỏ qua. Xóa file này nếu muốn chạy lại.")
        return 0
    subset = Path(a.subset).resolve()
    claims_abs = str(Path(a.claims).resolve()) if a.claims else None
    queries = json.loads(subset.read_text(encoding="utf-8"))
    want = _claim_ids(a.claims)
    if want is not None:
        missing = want - {q["claim_id"] for q in queries}
        if missing:
            print(f"[b0-run] claim không có trong subset: {sorted(missing)[:5]}", file=sys.stderr)
            return 2
        queries = [q for q in queries if q["claim_id"] in want]
    out.parent.mkdir(parents=True, exist_ok=True)

    if a.revision:  # ghim bản model: chỉ thêm `revision` vào LLM(...) của SciVer, không đổi gì khác
        import vllm
        _llm = vllm.LLM

        def llm_pinned(*args, **kw):
            kw.setdefault("revision", a.revision)
            return _llm(*args, **kw)
        vllm.LLM = llm_pinned
    os.chdir(sciver)  # code SciVer dùng đường dẫn tương đối (model_inference/vllm_model_list.json)
    sys.path.insert(0, str(sciver))
    import utils.vllm_input_preparation as vip  # noqa: E402
    if a.revision:
        vip.LLM = vllm.LLM  # module này đã 'from vllm import LLM' lúc import
    from model_inference.vllm_inference import generate_response  # noqa: E402
    from utils.constant import COT_PROMPT, MAX_TOKENS  # noqa: E402

    t0 = time.time()
    print(f"[b0-run] {len(queries)} claim, T={a.temperature}, max_tokens={MAX_TOKENS}, "
          f"revision={a.revision or 'không ghim'} -> {out}", flush=True)
    generate_response(model_name=MODEL, prompt=COT_PROMPT, queries=queries, output_path=str(out), n=1,
                      temperature=a.temperature)
    meta = {"script": "scripts/b0_run_sciver.py", "sciver_commit": SCIVER_COMMIT, "model": MODEL,
            "revision": a.revision or None, "n": len(queries), "subset": str(subset),
            "claims_file": claims_abs,
            "generation": {"temperature": a.temperature, "max_tokens": MAX_TOKENS, "prompt": "COT_PROMPT gốc",
                           "seed": "không đặt (như code gốc)", "calls": "1 lần generate_response cho cả tập"},
            "env": _versions(), "elapsed_sec": round(time.time() - t0, 1),
            "date_finished": datetime.now().isoformat(timespec="seconds")}
    (out.parent / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[b0-run] xong sau {meta['elapsed_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
