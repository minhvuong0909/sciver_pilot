"""CLI chung: `python -m sciverx <stage> --config <file.yaml>` (SPEC mục 13).

Mỗi stage trỏ tới một hàm `run(cfg, args)` ở module tương ứng. Module được
import khi stage chạy, để các stage nhẹ không phải cài vLLM, Docling hay torch.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Any, Callable

from sciverx.config import load_config

# stage -> "module:hàm"
STAGES: dict[str, str] = {
    "audit": "sciverx.data.audit:run",
    "select": "sciverx.data.select:run",
    "sources": "sciverx.m1_prepare.sources:run",
    "gold": "sciverx.m1_prepare.gold_tables:run",
    "extract": "sciverx.m1_prepare.extract_docling:run",
    "normalize": "sciverx.m1_prepare.table_stages:run_normalize",
    "quality": "sciverx.m1_prepare.table_stages:run_quality",
    "cellmap": "sciverx.m1_prepare.table_stages:run_cellmap",
    "units": "sciverx.m1_prepare.units:run",
    "index": "sciverx.m1_prepare.index:run",
    "retrieve": "sciverx.m3_retrieve.stage:run",
    "align": "sciverx.verifier.stage:run_verify",
    "numeric": "sciverx.verifier.stage:run_verify",
    "package": "sciverx.verifier.stage:run_verify",
    "verify": "sciverx.verifier.stage:run_verify",
    "pot": "sciverx.pot.stage:run",
    "pot-diagnose": "sciverx.pot.diagnose:run",
    "count-tokens": "sciverx.verifier.token_count:run",
    "b0-subset": "sciverx.verifier.b0:run_subset",
    "b0-import": "sciverx.verifier.b0:run_import",
    "parity-check": "sciverx.verifier.parity:run",
    "evaluate": "sciverx.evaluation.report:run_evaluate",
    "report": "sciverx.evaluation.report:run_report",
    "compare-log": "sciverx.evaluation.compare_log:run",
    "annotate-export": "sciverx.annotation.export_tasks:run",
    "annotate-import": "sciverx.annotation.import_labels:run",
}


class StageNotImplemented(RuntimeError):
    pass


def resolve_stage(name: str) -> Callable[[dict[str, Any], argparse.Namespace], Any]:
    target = STAGES[name]
    module_name, func_name = target.split(":")
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name and module_name.startswith(exc.name):
            raise StageNotImplemented(f"Stage '{name}' chưa được triển khai ({module_name})") from exc
        raise
    func = getattr(module, func_name, None)
    if func is None:
        raise StageNotImplemented(f"Stage '{name}' chưa có hàm {func_name} trong {module_name}")
    return func


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sciverx", description="Pipeline SciVer-TableVerify")
    parser.add_argument("stage", choices=sorted(STAGES))
    parser.add_argument("--config", required=True, help="File YAML cấu hình")
    parser.add_argument("--split", choices=["validation", "test"], default=None,
                        help="Ghi đè split trong cấu hình")
    parser.add_argument("--limit", type=int, default=None,
                        help="Smoke test: chỉ chạy N claim đầu (≤ 20, không dùng để báo cáo)")
    parser.add_argument("--claims", default=None,
                        help="File danh sách claim_id (mỗi dòng một id, # là chú thích): chỉ chạy các claim này. "
                             "Dùng cho chạy thử có chọn lọc (vd claim ảnh lớn); có run_id riêng")
    parser.add_argument("--conditions", default=None,
                        help="Chỉ chạy các điều kiện bảng này (vd G1 hoặc G1,IMG), vẫn cùng run_id với lượt chạy đầy đủ")
    # Hai tham số dưới KHÔNG đi vào cấu hình: thêm khóa cấu hình sẽ đổi run_id
    parser.add_argument("--run-dir", default=None,
                        help="Chỉ cho stage compare-log: thư mục lượt chạy (mặc định tìm theo cấu hình)")
    parser.add_argument("--white-run", default=None,
                        help="Chỉ cho stage compare-log: thư mục lượt img_white_t0, để so IMG với IMG_WHITE của lượt đó")
    parser.add_argument("--structure-only", action="store_true",
                        help="Chỉ cho stage audit: kiểm tên trường và kiểu dữ liệu, không in giá trị")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    if args.split:
        cfg["split"] = args.split
    if cfg.get("split") == "test" and args.stage != "audit":
        frozen = str(args.config).replace("\\", "/")
        if "configs/frozen/" not in frozen:
            print("Từ chối chạy test: chỉ dùng cấu hình trong configs/frozen/ (SPEC mục 5.4)",
                  file=sys.stderr)
            return 2
    if args.claims:
        ids = [ln.split("#", 1)[0].strip() for ln in Path(args.claims).read_text(encoding="utf-8").splitlines()]
        ids = [i for i in ids if i]
        if not ids:
            print(f"--claims {args.claims}: không có claim_id nào", file=sys.stderr)
            return 2
        cfg["claim_ids"] = ids
    if args.conditions:
        cfg["only_conditions"] = [c.strip() for c in args.conditions.split(",") if c.strip()]
    if args.limit is not None:
        if args.limit > 20:
            print("--limit chỉ dùng cho smoke test, tối đa 20 claim (SPEC mục 1.2)", file=sys.stderr)
            return 2
        cfg["limit"] = args.limit
    try:
        func = resolve_stage(args.stage)
    except StageNotImplemented as exc:
        print(str(exc), file=sys.stderr)
        return 3
    result = func(cfg, args)
    return int(result) if isinstance(result, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
