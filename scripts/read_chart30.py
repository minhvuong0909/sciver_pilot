"""Cho hai model đọc CÙNG 30 biểu đồ (outputs/chart30) để xem model nào đọc số đúng hơn. Đây là phép thử trước
hướng "đổi model đọc biểu đồ", không phải lượt chấm claim: script không đọc claim, không đọc nhãn.

Ba lệnh con (chạy qua scripts/run_chart30.sh trên Pod):
  prepare   kiểm bộ 30 ảnh và đổi sang JPEG như pipeline, MỘT lần, để hai model nhận cùng từng byte ảnh. Riêng ảnh
            trong suốt bị pipeline đổi thành nền đen được đặt lên nền trắng (cùng luật IMG_WHITE)
  read      một model đọc 30 ảnh (T=0, từng ảnh một, ảnh lớn nhất trước để thiếu bộ nhớ thì biết ngay)
  compare   kiểm hai lượt có so được với nhau không, rồi đếm số bảng đúng định dạng

Prompt, cách tách bảng và cách gọi vLLM lấy thẳng từ pipeline (chart_assist, VllmClient), không chép lại. Mọi thứ
ảnh hưởng tới kết quả được khóa trong LOCK và ghi vào manifest.json; khác một điểm thì script dừng, không chạy tiếp.
"Đúng định dạng" KHÔNG có nghĩa là số đúng: số đúng hay sai phải do người chấm.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sciverx.chart_assist import CHART_PROMPT, chart_prompt, extract_charts  # noqa: E402

DATA_SHA256 = "081b3e59c650ca8fb20c5a8d4eb2d8dea7c846c0de64ceb0435effb12a4ccb3e"      # outputs/chart30/data.jsonl
PROMPT_SHA256 = "e31ea3f1aa8565f5b1cadfed8ed06ac3d10c008d86d1f04fde2618fae40e5ca7"    # CHART_PROMPT của pipeline (chart_prompt version 1)
N_IMAGES = 30
MAX_MODEL_LEN = 20480          # ảnh lớn nhất ~12.900 token (Qwen2.5-VL) + prompt + 3.072 token trả lời
# Như c1v2_cloud_t0.yaml (PR #33). extract_charts tự đặt temperature 0, seed 0.
C1 = {"max_chart_tokens": 3072, "max_rows": 40}

MODELS = {
    "qwen25vl_7b": {      # model đang đọc biểu đồ trong pipeline: mốc so sánh
        "model": "Qwen/Qwen2.5-VL-7B-Instruct", "revision": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
        "vllm": "0.9.0.1", "gpu_memory_utilization": 0.9, "limit_mm_per_prompt": {"image": 1}, "engine": {}},
    "qwen3vl_32b": {      # ~35,5 GB trọng số: chừa bộ nhớ bằng cách chạy từng request, không dựng CUDA graph
        "model": "Qwen/Qwen3-VL-32B-Instruct-FP8", "revision": "4bf2c2f39c37c0fede78bede4056e1f18cdf8109",
        "vllm": "0.11.2", "gpu_memory_utilization": 0.95, "limit_mm_per_prompt": {"image": 1, "video": 0},
        "engine": {"max_num_seqs": 1, "enforce_eager": True}},
    "qwen3vl_8b": {       # dự phòng khi 32B không vừa GPU; chỉ chạy khi được chọn, không tự thay
        "model": "Qwen/Qwen3-VL-8B-Instruct", "revision": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
        "vllm": "0.11.2", "gpu_memory_utilization": 0.9, "limit_mm_per_prompt": {"image": 1, "video": 0},
        "engine": {}},
}
# Phần phải giống hệt nhau giữa hai lượt thì mới so được.
SHARED = ("data_sha256", "prompt_sha256", "inputs_sha256", "c1", "temperature", "seed", "max_model_len",
          "chart_code_sha256")


class Stop(SystemExit):
    """Dừng có lý do rõ ràng (mã thoát 2)."""

    def __init__(self, msg: str):
        print(f"DỪNG: {msg}", file=sys.stderr, flush=True)
        super().__init__(2)


def sha(data: bytes | str) -> str:
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


def load_rows(data: Path, expect_sha: str = DATA_SHA256, n: int = N_IMAGES) -> list[dict]:
    """Đọc và kiểm bộ ảnh; chỉ trả về các cột được phép dùng (không có claim_ids)."""
    f = data / "data.jsonl"
    if not f.is_file():
        raise Stop(f"không thấy {f}; giải nén chart30.zip vào outputs/")
    raw = f.read_bytes()
    if sha(raw) != expect_sha:
        raise Stop(f"{f} khác bản đã chốt (sha256 {sha(raw)[:16]}…); dùng lại đúng chart30.zip")
    rows = [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
    if [r["id"] for r in rows] != list(range(1, n + 1)):
        raise Stop(f"cần đúng {n} ảnh, số thứ tự 1..{n}")
    for r in rows:
        p = data / r["image"]
        if not p.is_file() or sha(p.read_bytes()) != r["sha256"]:
            raise Stop(f"ảnh {r['id']} thiếu hoặc bị đổi: {p}")
        if not r["caption"].strip():
            raise Stop(f"ảnh {r['id']} không có chú thích")
    return [{k: r[k] for k in ("id", "image", "caption", "group", "size")} for r in rows]


def prepare(data: Path, out: Path, expect_sha: str = DATA_SHA256, n: int = N_IMAGES) -> dict:
    """Tạo out/inputs/NN.jpg bằng hàm của pipeline. Đã có thì chỉ kiểm lại, không ghi đè."""
    from sciverx.verifier.run_vllm import preprocess_image_readable
    from sciverx.verifier.white_background import needs_white_background
    rows, d = load_rows(data, expect_sha, n), out / "inputs"
    if (d / "index.json").is_file():
        return check_inputs(out, rows)
    d.mkdir(parents=True, exist_ok=True)
    items = []
    for r in rows:
        jpg = preprocess_image_readable(data / r["image"])
        (d / f"{r['id']:02d}.jpg").write_bytes(jpg)
        items.append({**r, "jpg": f"{r['id']:02d}.jpg", "jpg_sha256": sha(jpg),
                      "white_background": needs_white_background(data / r["image"])})
    index = {"data_sha256": expect_sha, "background_rule": background_rule(), "pillow": md.version("pillow"), "items": items}
    tmp = d / "index.json.tmp"
    tmp.write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(d / "index.json")              # ghi sau cùng: có index.json tức là đã đủ ảnh
    return check_inputs(out, rows)


def background_rule() -> list[float]:
    from sciverx.verifier.white_background import WHITE_LUMA_DIFF, WHITE_MIN_CHANGED
    return [WHITE_LUMA_DIFF, WHITE_MIN_CHANGED]


def check_inputs(out: Path, rows: list[dict]) -> dict:
    d = out / "inputs"
    if not (d / "index.json").is_file():
        raise Stop(f"chưa có {d}; chạy bước prepare trước")
    index = json.loads((d / "index.json").read_text(encoding="utf-8"))
    if index.get("background_rule") != background_rule():
        raise Stop(f"{d} được tạo trước khi có nền trắng, hoặc với luật khác; đổi tên thư mục này rồi chạy lại prepare")
    if [{k: it[k] for k in r} for it, r in zip(index["items"], rows)] != rows or len(index["items"]) != len(rows):
        raise Stop(f"{d}/index.json không khớp bộ dữ liệu")
    for it in index["items"]:
        p = d / it["jpg"]
        if not p.is_file() or sha(p.read_bytes()) != it["jpg_sha256"]:
            raise Stop(f"ảnh đã chuẩn bị bị thiếu hoặc bị đổi: {p}")
    return index


def inputs_sha(index: dict) -> str:
    return sha(json.dumps([[it["id"], it["jpg_sha256"], sha(chart_prompt(it["caption"]))] for it in index["items"]]))


def lock_of(name: str, index: dict) -> dict:
    """Mọi thứ quyết định kết quả. So khi chạy tiếp và khi compare."""
    if sha(CHART_PROMPT) != PROMPT_SHA256:
        raise Stop("CHART_PROMPT trong repo khác bản đã chốt; dùng đúng commit của lượt thử này")
    src = (ROOT / "src/sciverx/chart_assist.py").read_text(encoding="utf-8")
    return {"name": name, **MODELS[name], "data_sha256": index["data_sha256"], "prompt_sha256": PROMPT_SHA256,
            "inputs_sha256": inputs_sha(index), "c1": C1, "temperature": 0.0, "seed": 0,
            "max_model_len": MAX_MODEL_LEN, "chart_code_sha256": sha(src)}


def read_done(path: Path) -> list[dict]:
    """Kết quả đã ghi. Dòng cuối dở dang (máy tắt giữa lúc ghi) được bỏ để ảnh đó chạy lại."""
    if not path.is_file():
        return []
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raw = raw[:raw.rfind(b"\n") + 1]
        path.write_bytes(raw)
        print("bỏ dòng cuối ghi dở, ảnh đó sẽ được đọc lại", flush=True)
    recs = [json.loads(x) for x in raw.decode("utf-8").splitlines()]
    if len({r["id"] for r in recs}) != len(recs):
        raise Stop(f"{path} có ảnh bị ghi hai lần")
    return recs


class Recorder:
    """Bọc client để giữ đúng request đã gửi và câu trả lời gốc (extract_charts chỉ giữ bảng đã tách)."""

    def __init__(self, llm):
        self.llm, self.reqs, self.resps = llm, [], []

    def generate(self, reqs):
        self.reqs, self.resps = list(reqs), self.llm.generate(reqs)
        return self.resps


def write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def read_all(name: str, index: dict, out: Path, make_client, env: dict) -> Path:
    """Đọc hết ảnh còn thiếu. Lỗi bất kỳ → dừng, không ghi ảnh đó; chạy lại đúng lệnh sẽ tiếp từ đó."""
    d, lock = out / name, lock_of(name, index)
    d.mkdir(parents=True, exist_ok=True)
    mf, rf = d / "manifest.json", d / "readings.jsonl"
    if mf.is_file():
        man = json.loads(mf.read_text(encoding="utf-8"))
        diff = [k for k in lock if man["lock"].get(k) != lock[k]]
        if diff or set(man["lock"]) != set(lock):
            raise Stop(f"{d} được tạo với thiết lập khác ({', '.join(diff) or 'khác khóa'}); không trộn hai lượt")
    else:
        if rf.exists():
            raise Stop(f"{rf} có sẵn nhưng thiếu manifest.json")
        man = {"lock": lock, "sessions": [], "complete": False}
    done = {r["id"] for r in read_done(rf)}
    todo = sorted((it for it in index["items"] if it["id"] not in done),
                  key=lambda it: (-it["size"][0] * it["size"][1], it["id"]))
    print(f"[{name}] đã có {len(done)}/{len(index['items'])} ảnh, còn {len(todo)}", flush=True)
    if todo:
        client = Recorder(make_client(MODELS[name]))
        man["sessions"].append({**env, "start": time.strftime("%F %T"), "todo": [it["id"] for it in todo],
                                "runtime": getattr(client.llm, "runtime", None)})
        write_json(mf, man)
        for k, it in enumerate(todo, 1):
            jpg = out / "inputs" / it["jpg"]
            t0 = time.time()
            ct = extract_charts([(it["image"], str(jpg), it["caption"])], client, C1, lambda p: Path(p).read_bytes())[0]
            req, resp = client.reqs[0], client.resps[0]
            if [sha(x) for x in req.images] != [it["jpg_sha256"]] or req.temperature != 0.0 or req.seed != 0 \
                    or req.max_tokens != C1["max_chart_tokens"] or req.prompt != chart_prompt(it["caption"]):
                raise Stop(f"ảnh {it['id']}: request gửi đi khác thiết lập đã khóa")
            if resp.finish_reason not in ("stop", "length"):
                raise Stop(f"ảnh {it['id']}: model kết thúc bất thường ({resp.finish_reason})")
            rec = {"id": it["id"], "image": it["image"], "group": it["group"], "status": ct.status,
                   "table": ct.table, "n_rows": ct.n_rows, "errors": ct.errors, "raw": resp.text,
                   "finish_reason": resp.finish_reason, "prompt_tokens": resp.prompt_tokens,
                   "output_tokens": resp.output_tokens, "seconds": round(time.time() - t0, 1),
                   "jpg_sha256": it["jpg_sha256"], "prompt_sha256": sha(req.prompt)}
            with rf.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            print(f"[{name}] {k}/{len(todo)} ảnh {it['id']}: {ct.status}, {resp.output_tokens} token, "
                  f"{rec['seconds']} giây", flush=True)
    man["complete"] = True
    man["readings_sha256"] = sha(rf.read_bytes())
    write_json(mf, man)
    return d


def load_run(d: Path, index: dict) -> tuple[dict, dict[int, dict]]:
    if not (d / "manifest.json").is_file():
        raise Stop(f"không thấy lượt chạy {d}")
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    raw = (d / "readings.jsonl").read_bytes() if (d / "readings.jsonl").is_file() else b""
    if not man.get("complete") or sha(raw) != man.get("readings_sha256"):
        raise Stop(f"{d} chưa chạy xong, hoặc kết quả bị sửa sau khi chạy")
    recs = {r["id"]: r for r in map(json.loads, raw.decode("utf-8").splitlines())}
    for it in index["items"]:
        r = recs.get(it["id"])
        if r is None or r["jpg_sha256"] != it["jpg_sha256"] or r["prompt_sha256"] != sha(chart_prompt(it["caption"])):
            raise Stop(f"{d}: ảnh {it['id']} thiếu hoặc không cùng đầu vào")
    if len(recs) != len(index["items"]):
        raise Stop(f"{d}: thừa ảnh ngoài bộ dữ liệu")
    return man, recs


def compare(out: Path, index: dict, a: str, b: str) -> dict:
    if a == b:
        raise Stop("cần hai model khác nhau")
    (ma, ra), (mb, rb) = load_run(out / a, index), load_run(out / b, index)
    diff = [k for k in SHARED if ma["lock"].get(k) != mb["lock"].get(k)]
    if diff or ma["lock"]["inputs_sha256"] != inputs_sha(index):
        raise Stop(f"hai lượt không cùng điều kiện: {', '.join(diff) or 'inputs_sha256'}")
    groups = {"tất cả": index["items"], **{g: [i for i in index["items"] if i["group"] == g] for g in ("gon", "day_dac")}}
    res = {"models": {a: ma["lock"]["model"], b: mb["lock"]["model"]}, "groups": {}, "per_image": [],
           "white_background": [i["id"] for i in index["items"] if i["white_background"]]}
    for g, items in groups.items():
        res["groups"][g] = {"n": len(items)}
        for m, r in ((a, ra), (b, rb)):
            st = [r[i["id"]]["status"] for i in items]
            res["groups"][g][m] = {s: st.count(s) for s in ("ok", "truncated", "no_number", "parse_error")}
    for i in index["items"]:
        res["per_image"].append({"id": i["id"], "group": i["group"], a: ra[i["id"]]["status"], b: rb[i["id"]]["status"]})
    write_json(out / f"compare_{a}_{b}.json", res)
    print("Hai lượt dùng cùng ảnh, prompt và thiết lập: so được.\n")
    print("Số ảnh cho ra bảng ĐÚNG ĐỊNH DẠNG (chưa kiểm số đúng hay sai):")
    for g, x in res["groups"].items():
        print(f"  {g:8} {a}: {x[a]['ok']}/{x['n']}   {b}: {x[b]['ok']}/{x['n']}")
    for m in (a, b):
        t = res["groups"]["tất cả"][m]
        print(f"  {m} không dùng được: {t['truncated']} bị cắt, {t['no_number']} không có số, {t['parse_error']} không ra bảng")
    if res["white_background"]:
        print(f"Ảnh được đặt lên nền trắng cho cả hai model: {res['white_background']}")
    print("Bước sau: người chấm từng bảng với ảnh gốc, không biết bảng nào của model nào.")
    return res


def _ver(p: str) -> str | None:
    try:
        return md.version(p)
    except md.PackageNotFoundError:
        return None


def _run(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True, cwd=ROOT).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def preflight(name: str) -> dict:  # pragma: no cover - cần GPU
    """Kiểm phiên bản, GPU trống và model đã tải đúng bản, TRƯỚC khi nạp model."""
    spec = MODELS[name]
    if _ver("vllm") != spec["vllm"]:
        raise Stop(f"{name} cần vllm {spec['vllm']}, môi trường này có {_ver('vllm')}; dùng đúng môi trường")
    gpus = [g.split(", ") for g in _run("nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used",
                                        "--format=csv,noheader,nounits").splitlines()]
    if len(gpus) != 1:
        raise Stop(f"cần đúng một GPU, thấy {len(gpus)}")
    if int(gpus[0][3]) > 500:
        raise Stop(f"GPU đang dùng {gpus[0][3]} MiB: có job khác đang chạy. Mỗi lúc chỉ một job GPU")
    if int(gpus[0][2]) < 45000:
        raise Stop(f"GPU chỉ có {gpus[0][2]} MiB, lượt thử này tính cho A40 48 GB")
    from huggingface_hub import snapshot_download
    try:
        snapshot_download(spec["model"], revision=spec["revision"], local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        raise Stop(f"chưa có {spec['model']} bản {spec['revision'][:8]} trong HF_HOME={os.environ.get('HF_HOME')} "
                   f"({type(exc).__name__}); chạy STEP=download") from exc
    return {"gpu": gpus[0][0], "driver": gpus[0][1], "memory_mib": int(gpus[0][2]), "python": sys.version.split()[0],
            **{p: _ver(p) for p in ("vllm", "torch", "transformers", "pillow")},
            "git_commit": _run("git", "rev-parse", "HEAD"), "git_dirty": bool(_run("git", "status", "--porcelain")),
            "script_sha256": sha(Path(__file__).read_bytes())}


def make_vllm(spec: dict):  # pragma: no cover - cần GPU
    from sciverx.verifier.run_vllm import VllmClient
    return VllmClient(spec["model"], max_model_len=MAX_MODEL_LEN, limit_mm_per_prompt=spec["limit_mm_per_prompt"],
                      gpu_memory_utilization=spec["gpu_memory_utilization"], revision=spec["revision"],
                      engine=spec["engine"])


def main(argv: list[str] | None = None) -> int:
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "outputs/chart30")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/chart30_runs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    for c in ("read", "download"):
        sub.add_parser(c).add_argument("--model", choices=sorted(MODELS), required=True)
    p = sub.add_parser("compare")
    p.add_argument("--a", choices=sorted(MODELS), default="qwen25vl_7b")
    p.add_argument("--b", choices=sorted(MODELS), default="qwen3vl_32b")
    a = ap.parse_args(argv)
    if a.cmd == "download":
        from huggingface_hub import snapshot_download
        print(snapshot_download(MODELS[a.model]["model"], revision=MODELS[a.model]["revision"]))
        return 0
    if a.cmd == "prepare":
        index = prepare(a.data, a.out)
        lock_of("qwen25vl_7b", index)
        print(f"Đủ {len(index['items'])} ảnh, đầu vào {inputs_sha(index)[:16]}…, "
              f"đặt lên nền trắng: {[i['id'] for i in index['items'] if i['white_background']]}")
        return 0
    index = check_inputs(a.out, load_rows(a.data))
    if a.cmd == "compare":
        compare(a.out, index, a.a, a.b)
        return 0
    env = preflight(a.model)
    print(json.dumps(env, ensure_ascii=False), flush=True)
    d = read_all(a.model, index, a.out, make_vllm, env)
    print(f"Xong. Kết quả ở {d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
