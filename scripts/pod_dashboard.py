"""Bảng theo dõi lượt chạy trên pod, trong terminal, từ log đã kéo về (scripts/pull_pod_logs.sh).

    python scripts/pod_dashboard.py [pod_logs] [--run pot_cloud_t0] [--every 5] [--once]

Chỉ đọc file trong <pod_logs>/latest, chỉ dùng thư viện chuẩn, không kết nối pod. Hiển thị:
  - lần kéo log gần nhất và trạng thái pod (GPU, RAM, ổ đĩa, tiến trình đang chạy);
  - tiến độ từng bước (verify IMG, pot code, pot POT, ...): số lô, đã xong/tổng, req/s, ETA, bị cắt, lỗi, token ra dài
    nhất, GPU MB, kèm CẢNH BÁO (lô chậm bất thường, RAM/GPU gần đầy, câu trả lời gần chạm max_tokens);
  - claim có vấn đề mới nhất (lỗi, bị cắt, không đọc được kết luận) và kết quả sandbox PoT (code lỗi, khớp lỏng);
  - các dòng cuối của log mới nhất.
Không hiển thị nhãn đúng/sai (log không chứa nhãn). Thoát: Ctrl+C.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

RED, YEL, GRN, DIM, BOLD, RST = "\033[31m", "\033[33m", "\033[32m", "\033[2m", "\033[1m", "\033[0m"


def _jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass                                    # dòng đang ghi dở
    return out


def latest_run(root: Path, pattern: str | None) -> Path | None:
    runs = [d for d in (root / "outputs" / "runs").glob("*") if d.is_dir() and (not pattern or pattern in d.name)]
    return max(runs, key=lambda d: max((f.stat().st_mtime for f in d.rglob("*") if f.is_file()), default=0),
               default=None)


def pod_status(root: Path) -> dict:
    p = root / "pod_status.txt"
    st = {"gpu": [], "proc": []}
    if p.exists():
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            key, _, val = line.partition(" ")
            if key in ("gpu", "proc"):
                st[key].append(val)
            else:
                st[key] = val
    return st


def _pct(used: str, total: str) -> float | None:
    try:
        return 100 * float(re.sub(r"[^\d.]", "", used)) / float(re.sub(r"[^\d.]", "", total))
    except (ValueError, ZeroDivisionError):
        return None


def step_rows(run: Path) -> list[dict]:
    rows = []
    for tpath in sorted(run.glob("*/timing.jsonl")):
        by = defaultdict(list)
        for r in _jsonl(tpath):
            by[r["label"]].append(r)
        for label, rs in by.items():
            last = rs[-1]
            secs = [r["seconds"] for r in rs]
            med = sorted(secs)[len(secs) // 2]
            warn = []
            if len(secs) >= 3 and secs[-1] > 3 * med:
                warn.append(f"lô cuối chậm {secs[-1]:.0f}s (trung vị {med:.0f}s)")
            if sum(r["truncated"] for r in rs):
                warn.append("có câu bị cắt")
            if sum(r["errors"] for r in rs):
                warn.append("có lỗi")
            rows.append({"step": label, "chunks": len(rs), "done": last["done"], "total": last["total"],
                         "req_s": last.get("req_per_s"), "eta": last.get("eta_s"),
                         "trunc": sum(r["truncated"] for r in rs), "err": sum(r["errors"] for r in rs),
                         "max_out": max(r["max_output_tokens"] for r in rs), "gpu": last.get("gpu_mem_mb"),
                         "last": last.get("time", ""), "warn": warn})
    return sorted(rows, key=lambda r: r["last"])


def problem_claims(run: Path, n: int) -> list[dict]:
    recs = []
    for p in run.glob("*/claims_log.jsonl"):
        recs += [r for r in _jsonl(p) if r.get("problems")]
    return sorted(recs, key=lambda r: r.get("time", ""))[-n:]


def sandbox_stats(run: Path) -> dict | None:
    trace = _jsonl(run / "POT" / "pot_trace.jsonl")
    if not trace:
        return None
    errs = Counter((t.get("error") or "").split(":")[0][:30] for t in trace if not t.get("exec_ok"))
    return {"n": len(trace), "code": sum(bool(t.get("code")) for t in trace),
            "ok": sum(bool(t.get("exec_ok")) for t in trace),
            "nonempty": sum(bool(t.get("exec_ok") and t.get("result")) for t in trace),
            "loose": sum(t.get("n_loose", 0) > 0 for t in trace), "errors": errs.most_common(5),
            "bad": [t for t in trace if not t.get("exec_ok") or t.get("n_loose", 0) > 0][-6:]}


def render(root: Path, pattern: str | None, width: int, n_claims: int, n_tail: int) -> str:
    L = []
    last_pull = (root / ".last_pull").read_text().strip() if (root / ".last_pull").exists() else None
    pulling = sorted(root.parent.glob(".pull_*.tgz"))
    if pulling:
        mb = pulling[-1].stat().st_size / 1e6
        L.append(f"{YEL}Đang tải lần kéo: {mb:.1f} MB đã nhận ({pulling[-1].name}){RST}")
    age = None
    if last_pull:
        age = (datetime.now() - datetime.strptime(last_pull, "%Y-%m-%d %H:%M:%S")).total_seconds()
    col = GRN if age is not None and age < 180 else RED
    L.append(f"{BOLD}Theo dõi pod{RST}  ·  {root}  ·  kéo gần nhất: {col}{last_pull or 'chưa có'}"
             f"{f' ({age:.0f}s trước)' if age is not None else ''}{RST}  ·  {datetime.now():%H:%M:%S}")
    err = root / ".pull_error"
    if err.exists():
        L.append(f"{RED}KÉO LOG LỖI: {' '.join(err.read_text(encoding='utf-8', errors='replace').split())[:180]}{RST}")
    if Path("/workspace").is_dir():
        L.append(f"{RED}Bảng này đang chạy TRÊN POD. Hãy chạy pod_watch.sh ở máy nhà (Git Bash).{RST}")
    st = pod_status(root)
    for g in st["gpu"]:
        parts = [x.strip() for x in g.split(",")]
        warn = ""
        if len(parts) == 4:
            p = _pct(parts[2], parts[3])
            warn = f" {RED}GPU gần đầy{RST}" if p and p > 95 else ""
            g = f"{parts[0]} · dùng {parts[1]} · bộ nhớ {parts[2]} / {parts[3]}"
        L.append(f"GPU   {g}{warn}")
    if "ram" in st:
        m = re.match(r"(\d+) MB / (\S+)", st["ram"])
        p = _pct(m.group(1), m.group(2)) if m and m.group(2) != "max" else None
        L.append(f"RAM   {st['ram']}" + (f" {RED}RAM gần đầy ({p:.0f}%){RST}" if p and p > 90 else ""))
    if "disk" in st:
        L.append(f"Disk  /workspace {st['disk']}")
    L.append("Tiến trình: " + (" | ".join(x.split(None, 2)[-1][:70] for x in st["proc"]) if st["proc"]
                               else f"{YEL}không thấy sciverx/vllm đang chạy{RST}"))
    run = latest_run(root, pattern)
    L.append("")
    if run is None:
        L.append(f"{YEL}Chưa có thư mục lượt chạy trong outputs/runs{RST}")
    else:
        L.append(f"{BOLD}Lượt chạy:{RST} {run.name}")
        L.append(f"{'bước':<16}{'lô':>4}{'xong':>11}{'req/s':>8}{'ETA':>8}{'cắt':>5}{'lỗi':>5}{'out max':>9}{'GPU MB':>8}  cảnh báo")
        for r in step_rows(run):
            done = f"{r['done']}/{r['total']}"
            eta = f"{r['eta'] // 60}m" if r["eta"] else ("xong" if r["done"] >= r["total"] else "-")
            warn = (RED + "; ".join(r["warn"]) + RST) if r["warn"] else ""
            L.append(f"{r['step']:<16}{r['chunks']:>4}{done:>11}{str(r['req_s']):>8}{eta:>8}{r['trunc']:>5}{r['err']:>5}"
                     f"{r['max_out']:>9}{str(r['gpu']):>8}  {warn}")
        sb = sandbox_stats(run)
        if sb:
            L += ["", f"{BOLD}Sandbox PoT:{RST} {sb['n']} claim · có code {sb['code']} · chạy được {sb['ok']} · "
                      f"kết quả không rỗng {sb['nonempty']} · khớp lỏng {sb['loose']}"
                      + (f" · lỗi: {', '.join(f'{k} {v}' for k, v in sb['errors'])}" if sb["errors"] else "")]
            for t in sb["bad"]:
                msg = (t.get("error") or "")[:width - 40] if not t.get("exec_ok") else f"{t['n_loose']} khớp lỏng"
                L.append(f"  {YEL}{t['claim_id']:<16}{RST} {msg}")
        probs = problem_claims(run, n_claims)
        L += ["", f"{BOLD}Claim có vấn đề (mới nhất):{RST} " + ("không có" if not probs else "")]
        for r in probs:
            L.append(f"  {RED}{r['claim_id']:<16}{RST} {r.get('step', ''):<12} {','.join(r['problems']):<24} "
                     f"out={r.get('output_tokens')} {(r.get('error') or r.get('response_tail') or '')[-(width - 70):]}")
    logs = sorted((root / "logs").glob("*.log"), key=lambda p: p.stat().st_mtime) if (root / "logs").exists() else []
    if logs:
        tail = logs[-1].read_text(encoding="utf-8", errors="replace").splitlines()[-n_tail:]
        L += ["", f"{BOLD}Log:{RST} {logs[-1].name}"] + [f"{DIM}  {x[:width - 2]}{RST}" for x in tail]
    L += ["", f"{DIM}Ctrl+C: thoát · trên pod: tmux attach -t pot · log đầy đủ: {root / 'logs'}{RST}"]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dest", nargs="?", default="pod_logs", help="thư mục của pull_pod_logs.sh")
    ap.add_argument("--run", default=None, help="chỉ xem lượt chạy có tên chứa chuỗi này (vd pot_cloud_t0)")
    ap.add_argument("--every", type=float, default=5, help="giây giữa hai lần vẽ lại")
    ap.add_argument("--claims", type=int, default=12, help="số claim có vấn đề hiển thị")
    ap.add_argument("--tail", type=int, default=8, help="số dòng cuối của log")
    ap.add_argument("--once", action="store_true", help="vẽ một lần rồi thoát")
    a = ap.parse_args(argv)
    root = Path(a.dest) / "latest"
    if os.name == "nt":
        os.system("")                               # bật mã màu ANSI trên Windows console
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    try:
        while True:
            width = max(80, min(os.get_terminal_size().columns if sys.stdout.isatty() else 140, 200))
            frame = render(root, a.run, width, a.claims, a.tail)
            if a.once:
                print(frame)
                return 0
            if os.name == "nt":
                os.system("cls")                    # cmd/PowerShell: xóa cả màn hình, không chồng khung
                sys.stdout.write(frame + "\n")
            else:
                sys.stdout.write("\033[H\033[2J\033[3J" + frame + "\n")
            sys.stdout.flush()
            time.sleep(a.every)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
