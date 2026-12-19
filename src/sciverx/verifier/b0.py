"""B0: chạy code SciVer GỐC (third_party/SciVer, commit 0a97282) trên đúng tập claim của nhóm.

Hai stage CPU bao quanh bước chạy GPU bằng main.py của SciVer:
- `b0-subset`: lấy đúng các claim trong claims_input.jsonl (vd 291 claim bảng) từ
  valset.json, đổi đường dẫn bài/ảnh thành đường dẫn tuyệt đối (main.py chạy trong
  thư mục SciVer) và thêm khóa `claim_id`. Ghi `<work>/b0/subset.json` và
  `<work>/b0/paths.sh` (SUBSET, RAW_DIR, RAW_JSON cho script GPU).
- `b0-import`: đọc file kết quả main.py, chấm bằng pred_old (đúng như acc_evaluation.py)
  và pred_new, ghi `<run_dir>/B0/verifier_outputs.jsonl` để `report` so B0 với IMG, G1.

B0 không truyền seed (đúng code gốc) nên mỗi lần chạy có thể khác: ghi seed = -1.
main.py không lưu finish_reason nên ghi "unknown".
"""

from __future__ import annotations

import json
from pathlib import Path

from sciverx.data.loader import load_split, resolve
from sciverx.m1_prepare import work_dir
from sciverx.schemas import ClaimInput, VerifierOutput
from sciverx.utils.io import read_jsonl, write_jsonl
from sciverx.verifier.prompts import CLAIM_TYPE_TO_ID
from sciverx.verifier.scoring import pred_new, pred_old, verifier_status

PATH_KEYS = ("paper_path", "image_path", "item1_path", "item2_path")
B0_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"


def b0_dir(cfg: dict) -> Path:
    return work_dir(cfg) / "b0"


def raw_json_name(model: str = B0_MODEL, subset_name: str = "subset", prompt: str = "cot") -> str:
    """main.py ghi vào {output_dir}/{tên file dữ liệu}_{prompt}/{tên model}.json."""
    return f"{subset_name}_{prompt}/{model.split('/')[-1]}.json"


def make_subset(rows: list[dict], claim_ids: list[str], split: str, data_root: str | Path) -> list[dict]:
    """claim_id = "{split}-{vị trí}" (data/select.py) → lấy đúng dòng đó, giữ thứ tự claim_ids."""
    out = []
    for cid in claim_ids:
        sp, pos = cid.rsplit("-", 1)
        if sp != split:
            raise ValueError(f"claim {cid} không thuộc split {split}")
        q = dict(rows[int(pos)])
        for k in PATH_KEYS:
            if q.get(k):
                q[k] = resolve(data_root, q[k]).resolve().as_posix()
        q["claim_id"] = cid
        out.append(q)
    return out


def run_subset(cfg: dict, args) -> int:
    from sciverx.verifier.stage import filter_claims, filter_evidence_kinds
    claims = filter_evidence_kinds(filter_claims(read_jsonl(work_dir(cfg) / "claims_input.jsonl", ClaimInput), cfg), cfg)
    root = cfg["paths"]["data_root"]
    subset = make_subset(load_split(root, cfg["split"]), [c.claim_id for c in claims], cfg["split"], root)
    missing = [q["claim_id"] for q in subset
               for k in PATH_KEYS if q.get(k) and not Path(q[k]).exists()]
    d = b0_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    (d / "subset.json").write_text(json.dumps(subset, ensure_ascii=False, indent=1), encoding="utf-8")
    from sciverx.evaluation.report import run_dir_of
    from sciverx.utils.manifest import build_manifest, open_run_dir
    rd = run_dir_of(cfg)
    open_run_dir(rd.parent, build_manifest(rd.name, cfg, [c.claim_id for c in claims]))  # để verify/report dùng chung
    raw_dir = (rd / "B0" / "sciver_raw").resolve()
    model = cfg.get("verifier", {}).get("model", B0_MODEL)
    (d / "paths.sh").write_text(
        f'SUBSET="{(d / "subset.json").resolve().as_posix()}"\n'
        f'RAW_DIR="{raw_dir.as_posix()}"\n'
        f'RAW_JSON="{(raw_dir / raw_json_name(model)).as_posix()}"\n'
        f'B0_MODEL="{model}"\n', encoding="utf-8")
    print(f"[b0-subset] {len(subset)} claim → {d / 'subset.json'}; thiếu file: {len(set(missing))} claim")
    return 1 if missing else 0


def raw_claim_id(q: dict, split: str) -> str:
    """claim_id của một dòng kết quả SciVer: khóa `claim_id` (b0-subset ghi), hoặc `_idx` (vị
    trí trong file gốc, run_full.py của Khoa ghi) → "{split}-{_idx}", khớp data/select.py."""
    if q.get("claim_id"):
        return q["claim_id"]
    if q.get("_idx") is not None:
        return f"{split}-{int(q['_idx'])}"
    raise KeyError("dòng kết quả không có claim_id hay _idx")


def import_outputs(raw: list[dict], run_id: str, split: str = "validation", temperature: float = 1.0,
                   seed: int = -1, condition: str = "B0") -> list[VerifierOutput]:
    """Dòng có `run_error` (engine sập, Khoa ghi response=None) → status=error, không chấm."""
    outs = []
    for q in raw:
        resp = q.get("response") or ""
        err = q.get("run_error")
        outs.append(VerifierOutput(
            claim_id=raw_claim_id(q, split), run_id=run_id, system="B0", evidence_setting="S-oracle",
            table_condition="IMG", prompt_id=CLAIM_TYPE_TO_ID[q["claim_type"]], request_hash="",
            sample_name="b0", temperature=temperature, seed=seed, response=resp,
            finish_reason="error" if err else "unknown",
            n_images=sum(bool(q.get(k)) for k in PATH_KEYS[1:]),
            pred_old=None if err else pred_old(resp), pred_new=None if err else pred_new(resp),
            error=str(err)[:300] if err else None, status=verifier_status(resp, str(err) if err else None)))
    return outs


def run_import(cfg: dict, args) -> int:
    """Nhập kết quả code SciVer gốc làm điều kiện B0 của lượt chạy.
    - Mặc định: file main.py ghi ở <run_dir>/B0/sciver_raw (sau b0-subset + main.py).
    - Hoặc `b0.raw_json`: file kết quả có sẵn, vd E0 (T=1.0) hay Original (T=0) của Khoa
      (~/capstone-sciver/outputs/.../Qwen2.5-VL-7B-Instruct.json). Khi đó ghi `b0.temperature`
      đúng với lượt chạy đó. Chỉ giữ các claim của lượt chạy này (291 claim bảng, --claims…)."""
    from sciverx.evaluation.report import run_dir_of
    from sciverx.verifier.stage import filter_claims, filter_evidence_kinds
    rd = run_dir_of(cfg)
    bcfg = cfg.get("b0", {})
    model = cfg.get("verifier", {}).get("model", B0_MODEL)
    raw_path = Path(bcfg["raw_json"]).expanduser() if bcfg.get("raw_json") else         rd / "B0" / "sciver_raw" / raw_json_name(model)
    if not raw_path.exists():
        print(f"[b0-import] chưa có file kết quả: {raw_path}")
        return 2
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    claims = filter_evidence_kinds(filter_claims(read_jsonl(work_dir(cfg) / "claims_input.jsonl", ClaimInput), cfg), cfg)
    want = {c.claim_id for c in claims}
    by_id = {raw_claim_id(q, cfg["split"]): q for q in raw}
    wrong = [c.claim_id for c in claims if c.claim_id in by_id and by_id[c.claim_id].get("claim") != c.text]
    if wrong:   # ghép sai id (vd _idx là vị trí trong lô) cho điểm sai mà không có dấu hiệu nào khác
        print(f"[b0-import] {len(wrong)} claim có nội dung khác dataset, vd {wrong[:5]}: file ghép sai id, không nhập")
        return 2
    keep = [by_id[c.claim_id] for c in claims if c.claim_id in by_id]
    outs = import_outputs(keep, rd.name, cfg["split"], float(bcfg.get("temperature", 1.0)))
    from sciverx.utils.manifest import build_manifest, open_run_dir
    open_run_dir(rd.parent, build_manifest(rd.name, cfg, [c.claim_id for c in claims]))  # dùng chung với verify
    write_jsonl(rd / "B0" / "verifier_outputs.jsonl", outs)
    n_err = sum(o.status == "error" for o in outs)
    print(f"[b0-import] {raw_path.name}: {len(outs)}/{len(want)} claim (thiếu {len(want - set(by_id))}, "
          f"lỗi chạy {n_err}, T={bcfg.get('temperature', 1.0)}) → {rd / 'B0' / 'verifier_outputs.jsonl'}")
    return 0 if want <= set(by_id) else 1
