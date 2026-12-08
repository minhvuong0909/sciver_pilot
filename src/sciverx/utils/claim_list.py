"""Danh sách claim loại khỏi phân tích chính, chốt trước khi chạy (`eval.exclude_claims_file`).

Định dạng: mỗi dòng một claim, `validation-156` hoặc chỉ số `156`; phần sau `#` là lý do.
`verify` ghi sha256 của file vào manifest.json lúc mở lượt chạy; `verify` chạy tiếp và
`report` tính lại sha256 và dừng nếu khác, để danh sách không bị sửa sau khi có kết quả.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path


def load_claim_list(path: str | Path, split: str) -> list[str]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.split("#", 1)[0].strip()
        if s:
            out.append(f"{split}-{s}" if s.isdigit() else s)
    return out


def exclude_file_path(cfg: dict) -> Path | None:
    p = (cfg.get("eval") or {}).get("exclude_claims_file")
    return Path(p).expanduser() if p else None


def _git_committed(path: Path) -> bool | None:
    """True: file đã commit và không có thay đổi chưa commit; False: chưa; None: không kiểm được."""
    try:
        cwd = path.resolve().parent
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", path.name], cwd=cwd,
                                 capture_output=True, text=True)
        if tracked.returncode != 0:
            inside = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=cwd,
                                    capture_output=True, text=True)
            return False if inside.returncode == 0 else None
        clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", path.name], cwd=cwd)
        return clean.returncode == 0
    except OSError:
        return None


def exclude_file_info(cfg: dict) -> dict | None:
    """None nếu không cấu hình; FileNotFoundError nếu cấu hình mà thiếu file."""
    p = exclude_file_path(cfg)
    if p is None:
        return None
    if not p.exists():
        raise FileNotFoundError(f"không thấy eval.exclude_claims_file: {p}")
    return {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "n_claims": len(load_claim_list(p, cfg["split"])), "git_committed": _git_committed(p)}


def check_locked(manifest: dict, info: dict | None) -> str | None:
    """So danh sách hiện tại với bản đã khóa trong manifest. Trả thông báo lỗi, hoặc None nếu khớp."""
    locked = manifest.get("exclude_claims_file")
    if locked is None:
        return None if info is None else (
            "manifest của lượt chạy không có eval.exclude_claims_file (lượt chạy mở trước khi khai báo "
            "danh sách loại); không chứng minh được danh sách đã chốt trước khi chạy")
    if info is None:
        return "lượt chạy đã khóa eval.exclude_claims_file nhưng cấu hình hiện tại không khai báo"
    if info["sha256"] != locked["sha256"]:
        return (f"eval.exclude_claims_file đã đổi sau khi lượt chạy bắt đầu "
                f"(sha256 lúc chạy {locked['sha256'][:12]}…, hiện tại {info['sha256'][:12]}…)")
    return None
