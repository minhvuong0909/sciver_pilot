"""Stage `parity-check`: kiểm đối xứng giữa IMG của pipeline và code SciVer GỐC (kế hoạch X1, 3a–3b).

Với mỗi claim, dựng đầu vào theo hai cách rồi so:
- prompt chữ: `build_oracle(..., "IMG")` của pipeline so với `prepare_qa_text_input` của SciVer
  (cùng COT_PROMPT, context, caption); báo vị trí ký tự lệch đầu tiên;
- ảnh: `preprocess_image` của pipeline so với `prepare_single_image_input` của SciVer, từng byte
  (cả hai: RGB, phóng cạnh < 224, nén JPEG). Code gốc giải mã ảnh bằng `fetch_image` của vLLM
  (vllm.multimodal.utils), hàm này KHÔNG đổi kích thước, nên cùng byte ⇒ cùng ảnh vào model.
- (tùy chọn, `parity.image_grid: true`, cần transformers) `image_grid_thw` và số token hình theo
  processor của model, để biết claim nào có ảnh lớn.

Không kiểm được ở đây: chuỗi token cuối sau chat template của vLLM (`llm.chat` so với
`llm.generate`). Phần đó kiểm ở mức model bằng lượt chạy thử T=0 (x1_khoa_t0_parity.yaml).

Chạy trên CPU, không cần vLLM: nếu chưa cài vLLM, module `vllm.multimodal.utils` được thay bằng
bản giả chỉ để import được code SciVer (hàm fetch_image không được gọi trong các phép so ở đây).
Ghi `<work>/parity/parity_IMG.jsonl`; mã thoát 0 nếu trùng 100%, 1 nếu có claim lệch.
"""

from __future__ import annotations

import base64
import importlib
import json
import sys
import types
from pathlib import Path

from sciverx.data.loader import load_paper, load_split
from sciverx.evaluation.gold_access import load_gold
from sciverx.m1_prepare import work_dir
from sciverx.schemas import ClaimInput, OracleEvidenceLocator
from sciverx.utils.io import read_jsonl, write_jsonl
from sciverx.verifier.b0 import PATH_KEYS, make_subset
from sciverx.verifier.build_inputs import build_oracle
from sciverx.verifier.run_vllm import preprocess_image


def _ensure_vllm_importable() -> bool:
    """True nếu đã thay bằng module giả."""
    try:
        importlib.import_module("vllm.multimodal.utils")
        return False
    except Exception:  # noqa: BLE001 - chưa cài vLLM (máy CPU)
        pass
    vllm = types.ModuleType("vllm")
    mm = types.ModuleType("vllm.multimodal")
    utils = types.ModuleType("vllm.multimodal.utils")

    def fetch_image(url):  # chỉ để import được; parity không gọi hàm này
        raise RuntimeError("fetch_image giả: không dùng trong parity-check")
    utils.fetch_image = fetch_image
    vllm.multimodal, mm.utils = mm, utils
    sys.modules.update({"vllm": vllm, "vllm.multimodal": mm, "vllm.multimodal.utils": utils})
    return True


def load_sciver(repo: str | Path):
    """Nạp utils.constant và utils.input_processing của repo SciVer gốc."""
    repo = Path(repo).resolve()
    if not (repo / "utils" / "input_processing.py").exists():
        raise FileNotFoundError(f"Không thấy repo SciVer ở {repo} (cần utils/input_processing.py)")
    _ensure_vllm_importable()
    for name in [m for m in sys.modules if m == "utils" or m.startswith("utils.")]:
        del sys.modules[name]                      # tránh nhầm với gói "utils" khác
    sys.path.insert(0, str(repo))
    try:
        const = importlib.import_module("utils.constant")
        ip = importlib.import_module("utils.input_processing")
    finally:
        sys.path.remove(str(repo))
    return const, ip


def first_diff(a: str, b: str) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def check_claims(cfg: dict, claim_ids: list[str], const, ip, model: str) -> list[dict]:
    root = cfg["paths"]["data_root"]
    golds = load_gold(work_dir(cfg) / "gold.jsonl")
    queries = make_subset(load_split(root, cfg["split"]), claim_ids, cfg["split"], root)
    by_paper = {c.claim_id: c for c in read_jsonl(work_dir(cfg) / "claims_input.jsonl", ClaimInput)}
    rows = []
    for q in queries:
        cid = q["claim_id"]
        claim = by_paper[cid]
        paper = load_paper(root, f"papers/{claim.paper_id}.json")
        ours = build_oracle(claim, OracleEvidenceLocator.from_gold(golds[cid]), paper, "IMG", {}, root)
        _, theirs_text = ip.prepare_qa_text_input(model, q, const.COT_PROMPT)
        pos = first_diff(ours.request.text, theirs_text)
        their_paths = [q[k] for k in PATH_KEYS[1:] if q.get(k)]
        img_equal, sizes = [], []
        for ours_p, their_p in zip(ours.images, their_paths):
            a = preprocess_image(ours_p)
            b = base64.b64decode(ip.prepare_single_image_input(model, their_p))
            img_equal.append(a == b)
            sizes.append(len(a))
        row = {"claim_id": cid, "text_equal": pos is None, "first_diff_at": pos,
               "n_images_ours": len(ours.images), "n_images_theirs": len(their_paths),
               "images_equal": all(img_equal) and len(ours.images) == len(their_paths),
               "image_bytes": sizes}
        if pos is not None:
            row["ours_around"] = ours.request.text[max(0, pos - 40):pos + 40]
            row["theirs_around"] = theirs_text[max(0, pos - 40):pos + 40]
        rows.append(row)
    return rows


def add_image_grid(rows: list[dict], cfg: dict, model: str, revision: str | None) -> None:  # pragma: no cover
    """Số token hình theo processor thật của model (cần transformers và tải processor)."""
    import io

    from PIL import Image
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(model, revision=revision)
    root = cfg["paths"]["data_root"]
    golds = load_gold(work_dir(cfg) / "gold.jsonl")
    for r in rows:
        grids = []
        for v in golds[r["claim_id"]].visual_items:
            img = Image.open(io.BytesIO(preprocess_image(Path(root) / v["image_path"])))
            g = proc.image_processor(images=[img], return_tensors="np")["image_grid_thw"][0].tolist()
            grids.append(g)
        r["image_grid_thw"] = grids
        r["visual_tokens"] = sum(t * h * w // 4 for t, h, w in grids)


def run(cfg: dict, args) -> int:
    from sciverx.verifier.stage import filter_claims
    pcfg = cfg.get("parity", {})
    model = cfg.get("verifier", {}).get("model", "Qwen/Qwen2.5-VL-7B-Instruct")
    const, ip = load_sciver(pcfg.get("sciver_repo", "third_party/SciVer"))
    claims = filter_claims(read_jsonl(work_dir(cfg) / "claims_input.jsonl", ClaimInput), cfg)
    rows = check_claims(cfg, [c.claim_id for c in claims], const, ip, model)
    if pcfg.get("image_grid"):  # pragma: no cover
        add_image_grid(rows, cfg, model, cfg.get("verifier", {}).get("revision"))
    out = work_dir(cfg) / "parity" / "parity_IMG.jsonl"
    write_jsonl(out, rows)
    n = len(rows)
    t_ok = sum(r["text_equal"] for r in rows)
    i_ok = sum(r["images_equal"] for r in rows)
    print(f"[parity-check] {n} claim: prompt chữ trùng {t_ok}/{n}, ảnh trùng từng byte {i_ok}/{n} → {out}")
    bad = [r["claim_id"] for r in rows if not (r["text_equal"] and r["images_equal"])]
    if bad:
        print(f"[parity-check] LỆCH ở {len(bad)} claim, vd: {bad[:5]} (xem ours_around / theirs_around)")
    summary = {"n": n, "text_equal": t_ok, "images_equal": i_ok, "mismatched": bad}
    (out.parent / "parity_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                                     encoding="utf-8")
    return 0 if not bad else 1
