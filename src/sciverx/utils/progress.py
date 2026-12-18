"""Log tiến độ theo lô cho các lượt gọi model: thời gian, tốc độ, token, bộ nhớ GPU.

Mỗi lô in một dòng (vào log của run_x1_cloud.sh) và ghi một dòng JSON vào `timing.jsonl` của điều kiện,
để sau khi chạy biết được điểm nghẽn: lô nào chậm, token vào/ra bao nhiêu, GPU có gần đầy không.
"""

from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

_GPU_OK: bool | None = None


def gpu_memory_mb() -> int | None:
    """Bộ nhớ GPU đang dùng (MB, GPU đầu tiên); None nếu không có nvidia-smi."""
    global _GPU_OK
    if _GPU_OK is False:
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5, check=True).stdout.split()
        _GPU_OK = True
        return int(out[0]) if out else None
    except (OSError, subprocess.SubprocessError, ValueError):
        _GPU_OK = False
        return None


class ChunkLogger:
    """Gọi sau mỗi lô với danh sách đầu ra của lô (VerifierOutput). `total` = số request dự kiến."""

    def __init__(self, label: str, total: int, timing_path: Path | None = None, then=None):
        self.label, self.total, self.timing_path, self.then = label, total, timing_path, then
        self.t0 = self.last = time.monotonic()
        self.done = 0
        self.k = 0

    def __call__(self, outs: list) -> None:
        if self.then is not None:
            self.then(outs)
        now = time.monotonic()
        dt, self.last = now - self.last, now
        self.done += len(outs)
        self.k += 1
        tin = sum(o.prompt_tokens or 0 for o in outs)
        tout = sum(o.output_tokens or 0 for o in outs)
        elapsed = now - self.t0
        eta = elapsed / self.done * (self.total - self.done) if self.done and self.total > self.done else 0.0
        rec = {"time": datetime.now().isoformat(timespec="seconds"), "label": self.label, "chunk": self.k,
               "n": len(outs), "seconds": round(dt, 2), "req_per_s": round(len(outs) / dt, 3) if dt else None,
               "prompt_tokens": tin, "output_tokens": tout,
               "out_tok_per_s": round(tout / dt, 1) if dt else None,
               "max_output_tokens": max((o.output_tokens or 0 for o in outs), default=0),
               "truncated": sum(o.finish_reason == "length" for o in outs),
               "errors": sum(o.status == "error" for o in outs), "done": self.done, "total": self.total,
               "eta_s": round(eta), "gpu_mem_mb": gpu_memory_mb()}
        if self.timing_path is not None:
            self.timing_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.timing_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        # chỉ ASCII: console Windows (cp1252) không in được tiếng Việt
        print(f"[{self.label}] chunk {self.k}: {len(outs)} req in {dt:.1f}s ({rec['req_per_s']} req/s, "
              f"out {rec['out_tok_per_s']} tok/s, max out {rec['max_output_tokens']}), trunc {rec['truncated']}, "
              f"err {rec['errors']}, {self.done}/{self.total}, ETA {rec['eta_s']}s, GPU {rec['gpu_mem_mb']} MB",
              flush=True)
