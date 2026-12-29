"""Stage `compare-log`: bộ so sánh từng claim và từng ảnh biểu đồ, dựng từ log của một lượt chạy (CPU, không gọi model).

    python -m sciverx compare-log --config <cfg> [--run-dir outputs/runs/<run_id>] [--white-run <lượt img_white_t0>]

Ghi vào <run_dir>/eval/compare/: claims.jsonl, claims.csv, numbers.csv, charts.jsonl, charts.csv, images/, index.html,
data/ (nội dung claim cho index.html), summary.md.

Chỉ ĐỌC log có sẵn, nên chạy được trên lượt đang dở, lượt chạy bằng code cũ, hay log kéo về máy nhà (không có
verifier_requests.jsonl). Phần nào thiếu thì để trống và ghi vào summary.md, không tự điền. Nhãn đúng chỉ được đọc ở đây.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

from sciverx.chart_assist import CHART_PROMPT_VERSION, NOTES_LABEL, _cells, _is_separator
from sciverx.chart_readings import FAKE, FIX, ROUND, ROUND_FAKE, ROUND_NOTES
from sciverx.data.loader import load_paper, prepare_context
from sciverx.evaluation import number_match as nm
from sciverx.evaluation.gold_access import load_gold
from sciverx.evaluation.retrieval_metrics import evidence_kind
from sciverx.evaluation.verdict_report import SEEDS
from sciverx.m1_prepare import tables_path, work_dir
from sciverx.oracle_assist import CELLS_LABEL, COMPUTED_LABEL
from sciverx.schemas import ClaimInput, GoldInfo, TableRecord, VerifierOutput
from sciverx.tables.linearize import linearize_table
from sciverx.utils.claim_list import check_locked, exclude_file_info, load_claim_list
from sciverx.utils.hashing import sha256_bytes
from sciverx.utils.io import read_json, read_jsonl, write_jsonl
from sciverx.verifier.build_inputs import _caption
from sciverx.verifier.run_vllm import image_size, preprocess_image, preprocess_image_white
from sciverx.verifier.white_background import needs_white_background

CONDS = ("B0", "IMG", "X5IC", FIX, ROUND, FAKE, ROUND_FAKE)
PAIRS = (("B0", "IMG"), ("IMG", "X5IC"), ("X5IC", FIX), (FIX, ROUND), ("B0", ROUND), (FAKE, "X5IC"), ("IMG", ROUND),
         (ROUND_FAKE, ROUND))
WHITE = ("IMG", "IMG_WHITE")
GAIN, LOSS, KEEP_OK, KEEP_BAD = "sai→đúng", "đúng→sai", "giữ đúng", "giữ sai"
DISCLAIMER = ("Bảng số chỉ cho biết một số của claim có XUẤT HIỆN ở nguồn hay không. Cùng một số có thể thuộc dòng, cột hay "
              "mô hình khác, và số nằm trong ảnh không so tự động được. Không suy ra claim đúng hay sai từ bảng này.")
NUMBER_SOURCES = ("caption", "context", "table_g1", "m4_cells", "computed", "chart_before", "chart_after")
NEW_CHART_FIELDS = ("raw_text", "finish_reason", "prompt_tokens", "output_tokens", "max_chart_tokens",
                    "image_sent_sha256", "image_sent_size", "background")


# ---------------------------------------------------------------- đọc log

def read_log(path: Path, missing: Counter) -> list[dict]:
    """Như read_jsonl nhưng bỏ qua dòng ghi dở (lượt đang chạy)."""
    out = []
    if not path.exists():
        return out
    # Chỉ tách ở "\n": splitlines() cắt cả ở U+2028, U+0085 nằm trong câu trả lời. File có thể đứt giữa một chữ UTF-8.
    for line in path.read_bytes().decode("utf-8", errors="replace").split("\n"):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            missing[f"{path.parent.name}/{path.name}: dòng hỏng hoặc ghi dở, bỏ qua"] += 1
    return out


def _json(path: Path, warnings: list[str]) -> dict | None:
    if not path.exists():
        return None
    try:
        return read_json(path)
    except ValueError:                   # JSON hoặc UTF-8 ghi dở
        warnings.append(f"{path.name} hỏng hoặc ghi dở, bỏ qua")
        return None


def load_outputs(run_dir: Path, missing: Counter) -> dict[str, dict[str, dict[str, VerifierOutput]]]:
    """điều kiện → lượt sinh → claim_id → đầu ra (bản ghi sau thắng)."""
    out: dict = {}
    for p in sorted(run_dir.glob("*/verifier_outputs.jsonl")):
        for r in read_log(p, missing):
            try:
                o = VerifierOutput.model_validate(r)
            except ValueError:
                missing[f"{p.parent.name}/{p.name}: bản ghi sai định dạng, bỏ qua"] += 1
                continue
            out.setdefault(p.parent.name, {}).setdefault(o.sample_name, {})[o.claim_id] = o
    return out


def main_sample(samples: dict) -> str:
    return next((s for s in ("t0", "b0", *SEEDS) if s in samples), next(iter(samples)))


def chart_log(run_dir: Path, cond: str, missing: Counter) -> dict[str, dict]:
    return {r["image_path"]: r for r in read_log(run_dir / cond / "chart_assist.jsonl", missing)
            if r.get("chart_prompt") == CHART_PROMPT_VERSION}


# ---------------------------------------------------------------- so kết luận

def is_correct(o: VerifierOutput | None, label: bool) -> bool | None:
    return None if o is None else o.pred_new is not None and o.pred_new == label


def transition(a: VerifierOutput | None, b: VerifierOutput | None, label: bool) -> str:
    x, y = is_correct(a, label), is_correct(b, label)
    if x is None or y is None:
        return ""
    return {(False, True): GAIN, (True, False): LOSS, (True, True): KEEP_OK, (False, False): KEEP_BAD}[x, y]


def same_request(a: VerifierOutput | None, b: VerifierOutput | None) -> bool | None:
    return a.request_hash == b.request_hash if a and b and a.request_hash and b.request_hash else None


def pair_rows(a: dict, b: dict, golds: dict[str, GoldInfo], ids: list[str], black: dict[str, bool | None],
              skip: set[str]) -> dict[str, dict]:
    """Đếm trên các claim có ở cả hai điều kiện, trừ `skip`. Cùng cách loại với verdict_report.compare."""
    ids = [c for c in ids if c in a and c in b and c not in skip]
    out = {}
    for name, keep in (("Tất cả", ids), ("Entailed", [c for c in ids if golds[c].label]),
                       ("Refuted", [c for c in ids if not golds[c].label]),
                       ("Có ảnh nền đen", [c for c in ids if black.get(c)])):
        t = Counter(transition(a[c], b[c], golds[c].label) for c in keep)
        out[name] = {"n": len(keep), "correct_a": t[KEEP_OK] + t[LOSS], "correct_b": t[KEEP_OK] + t[GAIN],
                     "gain": t[GAIN], "loss": t[LOSS], "net": t[GAIN] - t[LOSS],
                     "same_request": sum(same_request(a[c], b[c]) is True for c in keep),
                     "noise": sum(same_request(a[c], b[c]) is True and a[c].pred_new != b[c].pred_new for c in keep)}
    return out


def check_report(rep: dict | None, pair: tuple[str, str], samples: tuple[str, str], row: dict) -> str:
    """Đối chiếu số đúng và mẫu số với verdict_report.json: khớp | LỆCH … | không có dòng này."""
    if not rep:
        return "chưa có verdict_report.json"
    for (x, y), (cx, cy), (sx, sy) in ((pair, (row["correct_a"], row["correct_b"]), samples),
                                       (pair[::-1], (row["correct_b"], row["correct_a"]), samples[::-1])):
        r = rep.get("compare", {}).get(f"{y}_vs_{x}/pred_new", {}).get(sx if sx == sy else f"{sx}~{sy}")
        if r:
            want = (r["n"], round(r["acc_a"] * r["n"]), round(r["acc_b"] * r["n"]))
            return "khớp" if want == (row["n"], cx, cy) else f"LỆCH (báo cáo: n={want[0]}, đúng {want[1]} và {want[2]})"
    return "báo cáo không có cặp này"


# ---------------------------------------------------------------- biểu đồ

def parse_table(table: str) -> list[list[str]]:
    rows = [_cells(ln) for ln in (table or "").splitlines() if ln.startswith("|")]
    return [r for r in rows if not _is_separator(r)]


def _row_labels(a: list[list[str]], b: list[list[str]]) -> int | None:
    """Số cột đầu đủ để mỗi dòng có một nhãn riêng ở cả hai bảng (bảng nhiều phần: tên phần + trục x)."""
    for w in range(1, len(a[0])):
        if all(len({tuple(r[:w]) for r in t[1:]}) == len(t) - 1 for t in (a, b)):
            return w
    return None


def table_change(before: str, after: str) -> tuple[str, list[dict]]:
    """(kiểu, ô đổi). Chỉ ghép ô khi hai bảng cùng tiêu đề cột và cùng nhãn dòng; khác đi thì không đoán."""
    if before == after:
        return ("same" if before else "both_unusable"), []
    if not before or not after:
        return ("before_unusable" if after else "after_unusable"), []
    a, b = parse_table(before), parse_table(after)
    w = _row_labels(a, b) if a[0] == b[0] else None
    if w is None or [r[:w] for r in a[1:]] != [r[:w] for r in b[1:]]:
        return "structure_changed", []
    return "cells_changed", [{"row": " / ".join(x[:w]), "col": a[0][j], "before": x[j], "after": y[j],
                              "row_index": i, "col_index": j}
                             for i, (x, y) in enumerate(zip(a[1:], b[1:])) for j in range(w, len(a[0])) if x[j] != y[j]]


def _reading(rec: dict | None) -> dict | None:
    if rec is None:
        return None
    full = rec.get("raw_text")
    return {"status": rec.get("status"), "table": rec.get("table", ""), "n_rows": rec.get("n_rows", 0),
            "errors": rec.get("errors", []), "raw_text": full if full is not None else rec.get("raw_tail", ""),
            "raw_text_complete": full is not None,
            **{k: rec.get(k) for k in NEW_CHART_FIELDS if k != "raw_text"}}


def chart_row(path: str, before: dict | None, fixed: dict | None, fix_ran: bool, black: bool | None) -> dict:
    """before: bản ghi X5IC; fixed: bản ghi X5IC_FIX (chỉ có khi ảnh được đọc lại); fix_ran: lượt có chạy X5IC_FIX."""
    truncated = before is not None and before.get("status") == "truncated"
    after, source, note = fixed, "", ""
    if fixed is not None:
        source = ("reread_black" if black else "reread_truncated" if truncated else "")
        note = "" if source else "được đọc lại nhưng không rõ lý do"
    elif not fix_ran:
        note = "lượt này không có X5IC_FIX"
    elif before is None:
        note = "chưa có bản đọc X5IC"
    elif black or truncated:
        note = "ảnh phải đọc lại nhưng chưa có bản đọc X5IC_FIX"
    else:
        source, after = "copied", before
    kind, cells = (table_change(before.get("table", ""), after.get("table", ""))
                   if before is not None and after is not None else ("", []))
    return {"image_path": path, "black_background": black, "source": source, "was_truncated": truncated, "note": note,
            "before": _reading(before), "after": _reading(after),
            "same_table": None if not kind else kind in ("same", "both_unusable"), "table_change": kind,
            "changed_cells": cells, "human_check": ""}


def chart_entries(item: str, table: str) -> list[tuple[str, str]]:
    t = parse_table(table)
    return [(f"{item}, dòng {i} ({r[0]}), cột {t[0][j]}", r[j]) for i, r in enumerate(t[1:], 1)
            for j in range(len(r)) if r[j]] + [(f"{item}, tiêu đề cột {j + 1}", h) for j, h in enumerate(t[0] if t else []) if h]


# ---------------------------------------------------------------- ghi chú và số Python tính

def note_block(text: str | None, img_text: str | None) -> str | None:
    """Phần đứng trước prompt của IMG. None nếu thiếu request hoặc request không kết thúc bằng prompt của IMG."""
    if text is None or img_text is None or not text.endswith(img_text):
        return None
    return text[:len(text) - len(img_text)].rstrip("\n")


def old_note_parts(notes: str) -> tuple[list[dict], list[dict]]:
    """Log cũ không có `cells` / `checks`: lấy lại từ chữ của ghi chú. Không có mã ô, nên không tô được trên bảng."""
    head, _, tail = notes.partition(COMPUTED_LABEL)
    cells = [dict(zip(("table_id", "name", "text_norm"), m.groups()), from_notes=True)
             for m in re.finditer(r"^- Table (.+?): (.+) = (.+)$", head, re.M)] if CELLS_LABEL in head else []
    lines = [ln for ln in tail.strip().splitlines() if ln.startswith("- ")]
    return cells, [{"lines": [ln], "lines_round": [], "from_notes": True} for ln in lines]


def result_text(line: str) -> str:
    """Phần KẾT QUẢ của một dòng phép tính, không gồm số đầu vào hay khoảng do làm tròn."""
    line = re.sub(r" \([^()]* inputs are rounded\)$", "", line)
    if line.startswith('- Column "'):
        return line.split(" rows): ", 1)[-1]
    return line.rsplit(" = ", 1)[-1]


def _cell_entry(c: dict) -> tuple[str, str]:
    name = c.get("name") or " / ".join(x for x in (c.get("row_header"), c.get("col_header")) if x)
    value = c["text_norm"] if c.get("text_norm") is not None else c.get("text_raw") or ""
    return f"Bảng {c['table_id']} {c.get('cell_id') or ''} ({name})".replace("  ", " "), value


# ---------------------------------------------------------------- ảnh

class ImageStore:
    """Lưu mỗi ảnh một lần theo sha256 của bytes JPEG, đúng cách verifier tiền xử lý."""

    def __init__(self, root: Path, out: Path, missing: Counter):
        self.root, self.out, self.missing = root, out, missing
        self.done: dict[tuple[str, bool], dict | None] = {}

    def get(self, rel: str, white: bool = False) -> dict | None:
        if (rel, white) not in self.done:
            try:
                data = (preprocess_image_white if white else preprocess_image)(self.root / rel)
            except OSError:              # thiếu file hoặc không phải ảnh
                self.missing["ảnh bằng chứng không đọc được"] += 1
                self.done[rel, white] = None
            else:
                sha = sha256_bytes(data)
                self.out.mkdir(parents=True, exist_ok=True)
                f = self.out / f"{sha}.jpg"
                if not f.exists() or f.stat().st_size != len(data):
                    f.write_bytes(data)
                self.done[rel, white] = {"file": f"images/{sha}.jpg", "sha256": sha, "size": image_size(data)}
        return self.done[rel, white]

    def is_black(self, rel: str) -> bool | None:
        try:
            return needs_white_background(self.root / rel)
        except OSError:
            return None


# ---------------------------------------------------------------- dựng dữ liệu

def _view(o: VerifierOutput | None, label: bool) -> dict | None:
    return None if o is None else {"pred_new": o.pred_new, "correct": is_correct(o, label), "pred_old": o.pred_old,
                                   "status": o.status, "finish_reason": o.finish_reason, "reused_from": o.reused_from,
                                   "request_hash": o.request_hash or None, "response": o.response}


def build(cfg: dict, run_dir: Path, out_dir: Path, white_run: Path | None = None) -> dict:
    """Trả {claims, charts, numbers, pairs, white, missing, warnings, ...}; chỉ ghi ảnh vào out_dir/images."""
    root, missing, warnings = Path(cfg["paths"]["data_root"]), Counter(), []
    golds = load_gold(work_dir(cfg) / "gold.jsonl")
    claims = {c.claim_id: c for c in read_jsonl(work_dir(cfg) / "claims_input.jsonl", ClaimInput)}
    manifest = _json(run_dir / "manifest.json", warnings) or {}
    outputs = load_outputs(run_dir, missing)
    ids = manifest.get("claim_ids") or [c for c in claims if any(c in s for v in outputs.values() for s in v.values())]
    unknown = [c for c in ids if c not in claims or c not in golds]
    if unknown:
        warnings.append(f"{len(unknown)} claim của lượt chạy không có trong dữ liệu prep của config (sai --config?): {unknown[:3]}")
        ids = [c for c in ids if c in claims and c in golds]

    prereg: set[str] = set()
    try:
        info = exclude_file_info(cfg)
        if info:
            prereg = set(load_claim_list(info["path"], cfg["split"]))
        msg = check_locked(manifest, info) if manifest else None
        if msg:
            warnings.append(msg)
    except FileNotFoundError as exc:
        warnings.append(f"{exc}; không loại claim nào")

    main = {c: outputs[c][main_sample(outputs[c])] for c in outputs}
    sample = {c: main_sample(outputs[c]) for c in outputs}
    for c in CONDS:
        n = sum(i in main.get(c, {}) for i in ids)
        if n < len(ids):
            missing[f"{c}: claim chưa có câu trả lời"] = len(ids) - n
    others = sorted(set(outputs) - set(CONDS))
    if others:
        warnings.append(f"điều kiện có trong lượt chạy nhưng không đưa vào bộ so sánh: {', '.join(others)}")
    errors = {i for v in outputs.values() for s in v.values() for i, o in s.items() if o.status == "error"}

    requests = {c: {r["claim_id"]: r["text"] for r in read_log(run_dir / c / "verifier_requests.jsonl", missing)}
                for c in CONDS if c != "B0"}
    for c in requests:
        if c in outputs and not requests[c]:
            warnings.append(f"thiếu {c}/verifier_requests.jsonl: không dựng lại được khối ghi chú đã đưa verifier")
    assist = {r["claim_id"]: r for r in read_log(run_dir / "X5IC" / "x5_assist.jsonl", missing)}
    before, fixed = chart_log(run_dir, "X5IC", missing), chart_log(run_dir, FIX, missing)
    fix_ran = bool(fixed) or FIX in outputs or bool(requests[FIX])
    g1: dict[tuple[str, str], TableRecord] = {}
    if tables_path(cfg, "G1").exists():
        g1 = {(r.paper_id, r.table_id): r for r in read_jsonl(tables_path(cfg, "G1"), TableRecord)}
    else:
        warnings.append("thiếu bảng G1 trong dữ liệu prep")

    store = ImageStore(root, out_dir / "images", missing)
    charts: dict[str, dict] = {}
    for i in ids:
        for v in golds[i].visual_items:
            if v["item_type"] == "table":
                continue
            p = v["image_path"]
            if p not in charts:
                black = store.is_black(p)
                row = chart_row(p, before.get(p), fixed.get(p), fix_ran, black)
                paper = _paper(root, claims[i].paper_id, missing)
                charts[p] = {"image_path": p, "paper_id": claims[i].paper_id, "item_id": v["item_id"],
                             "caption": _safe_caption(paper, v), "claim_ids": [], **row,
                             "image_before": store.get(p), "image_after": store.get(p, white=True) if black else None}
                _check_sent(charts[p], missing)
            if i not in charts[p]["claim_ids"]:
                charts[p]["claim_ids"].append(i)
    for r in charts.values():
        for side in ("before", "after"):
            rec = r[side]
            if rec is None:
                missing[f"biểu đồ chưa có bản đọc {'trước (X5IC)' if side == 'before' else 'sau (X5IC_FIX)'}"] += 1
            elif side == "before" or r["source"] != "copied":
                for k in NEW_CHART_FIELDS:
                    if (not rec["raw_text_complete"]) if k == "raw_text" else rec[k] is None:
                        missing[f"bản đọc biểu đồ thiếu trường {k}"] += 1

    white = _load_white(white_run, missing, warnings) if white_run else None
    rows, numbers = [], []
    black_of: dict[str, bool | None] = {}
    for i in ids:
        row, nums = _claim(i, claims[i], golds[i], cfg, root, main, requests, assist.get(i), charts, g1, store, prereg,
                           white, missing)
        rows.append(row)
        numbers += nums
        black_of[i] = row["has_black_background"]

    rep = _json(run_dir / "eval" / "verdict_report.json", warnings)
    pairs = {}
    for a, b in PAIRS:
        if a in main and b in main:
            r = pair_rows(main[a], main[b], golds, ids, black_of, prereg | errors)
            pairs[a, b] = {"main": r, "all_claims": pair_rows(main[a], main[b], golds, ids, black_of, errors),
                           "report": check_report(rep, (a, b), (sample[a], sample[b]), r["Tất cả"])}
    white_rows = None
    if white:
        skip = {i for v in white.values() for i, o in v.items() if o.status == "error"}
        white_rows = pair_rows(white["IMG"], white["IMG_WHITE"], golds, ids, black_of, prereg | skip)
    return {"run_dir": str(run_dir), "claims": rows, "numbers": numbers, "charts": list(charts.values()), "pairs": pairs,
            "white": white_rows, "white_run": str(white_run) if white else None, "samples": sample, "missing": missing,
            "warnings": warnings, "n_excluded_prereg": len(prereg & set(ids)), "n_excluded_error": len((errors - prereg) & set(ids)),
            "g1": g1}


def _paper(root: Path, paper_id: str, missing: Counter) -> dict | None:
    try:
        return load_paper(root, f"papers/{paper_id}.json")
    except OSError:
        missing["bài thiếu file papers/*.json"] += 1
        return None


def _safe_caption(paper: dict | None, v: dict) -> str | None:
    try:
        return None if paper is None else _caption(paper, v["item_type"], v["item_id"])
    except KeyError:                     # bài không có bảng này
        return None


def _check_sent(row: dict, missing: Counter) -> None:
    """sha256 của ảnh dựng lại so với ảnh đã gửi lúc đọc biểu đồ. Lệch thường do khác bản Pillow giữa hai máy."""
    row["sha_check"] = {}
    for side in ("before", "after"):
        rec = row[side]
        if rec is None or not rec["image_sent_sha256"]:
            continue
        img = row["image_after" if rec["background"] == "white" else "image_before"]
        ok = img is not None and img["sha256"] == rec["image_sent_sha256"]
        row["sha_check"][side] = ok
        if not ok and (side == "before" or row["source"] != "copied"):
            missing["LỆCH sha256: ảnh dựng lại khác ảnh đã gửi lúc đọc biểu đồ"] += 1


def _load_white(run: Path, missing: Counter, warnings: list[str]) -> dict[str, dict] | None:
    outs = load_outputs(run, missing)
    if not set(WHITE) <= set(outs):
        warnings.append(f"--white-run {run}: thiếu IMG hoặc IMG_WHITE, bỏ qua")
        return None
    return {c: outs[c][main_sample(outs[c])] for c in WHITE}


def _claim(i: str, claim: ClaimInput, gold: GoldInfo, cfg: dict, root: Path, main: dict, requests: dict, rec: dict | None,
           charts: dict, g1: dict, store: ImageStore, prereg: set[str], white: dict | None,
           missing: Counter) -> tuple[dict, list[dict]]:
    outs = {c: main.get(c, {}).get(i) for c in CONDS}
    here = [c for c in CONDS if outs[c] is not None or i in requests.get(c, {})]
    noted = [c for c in here if c not in ("B0", "IMG")]
    paper = _paper(root, claim.paper_id, missing)
    img_text = requests["IMG"].get(i)
    blocks = {c: note_block(requests[c].get(i), img_text) for c in CONDS if c not in ("B0", "IMG")}
    items = list(enumerate(gold.visual_items, 1))
    sources: list[dict] = []
    entries: dict[str, list | None] = {k: [] for k in NUMBER_SOURCES}

    blacks = []
    for k, v in items:
        table = v["item_type"] == "table"
        blacks.append(store.is_black(v["image_path"]) if table else charts[v["image_path"]]["black_background"])
        white_image = store.get(v["image_path"], white=True) if blacks[-1] else None
        image = store.get(v["image_path"])
        cap = _safe_caption(paper, v)
        sources += [{"type": "table_image" if table else "chart_image", "item": k, "item_id": v["item_id"],
                     "image_path": v["image_path"], "image": image, "image_white": white_image, "seen_by": here},
                    {"type": "caption", "item": k, "item_id": v["item_id"], "text": cap, "seen_by": here}]
        if cap:
            entries["caption"].append((f"chú thích item {k}", cap))
    ctx = prepare_context(paper, gold.section_ids) if paper else None
    sources.append({"type": "context", "section_ids": gold.section_ids, "text": ctx, "seen_by": here})
    if ctx:
        entries["context"].append(("đoạn văn", ctx))
    if paper is None:
        entries["caption"] = entries["context"] = None

    for k, v in items:
        if v["item_type"] != "table":
            continue
        t = g1.get((claim.paper_id, v["item_id"]))
        sources.append({"type": "table_text_g1", "item": k, "item_id": v["item_id"], "status": t.status if t else None,
                        "text": linearize_table(t) if t else None, "seen_by": [],
                        "used_by": "chỉ bước M4 chọn ô; verifier không thấy cả bảng"})
        if t:
            entries["table_g1"] += [(f"Bảng {v['item_id']} {c.cell_id}", c.text_norm if c.text_norm is not None else c.text_raw)
                                    for c in t.cells]
            entries["table_g1"] += [(f"Bảng {v['item_id']} ghi chú [{m}]", x) for m, x in t.footnotes.items()]

    # Ghi chú bảng: ô M4 chọn và số Python tính
    if rec is None:
        cells, checks = [], []
        if any(v["item_type"] == "table" for _, v in items):
            entries["m4_cells"] = entries["computed"] = None
            missing["claim có bảng nhưng chưa có ghi chú M4/M5"] += 1
    elif "cells" in rec:
        cells, checks = rec["cells"], rec["checks"]
    else:
        cells, checks = old_note_parts(rec.get("notes", ""))
        missing["ghi chú M4/M5 thiếu cells, checks (log của code cũ): lấy lại từ chữ, không có mã ô"] += 1

    def saw_notes(c: str) -> bool:
        text = (rec or {}).get("notes_round" if c in ROUND_NOTES else "notes")
        if not text:
            return False
        if blocks[c] is not None:
            return text in blocks[c]
        return rec.get("align_status") == "matched"      # không có request: theo luật x5.only_matched
    note_seen = [c for c in noted if saw_notes(c)]
    if rec is not None and (cells or rec.get("align_status") not in (None, "no_text_table")):
        sources += [{"type": "m4_cells", "align_status": rec.get("align_status"), "cells": cells, "seen_by": note_seen},
                    {"type": "computed", "checks": checks, "seen_by": note_seen}]
    if entries["m4_cells"] is not None:
        entries["m4_cells"] = [_cell_entry(c) for c in cells]
        lines = dict.fromkeys(ln for key in ("lines", "lines_round") for c in checks for ln in c.get(key, []))
        entries["computed"] = [(ln.lstrip("- ").split(" = ", 1)[0], result_text(ln)) for ln in lines]

    # Số đọc từ biểu đồ
    for side, name, conds in (("before", "chart_before", ("X5IC",)), ("after", "chart_after", (FIX, ROUND))):
        for k, v in items:
            if v["item_type"] == "table":
                continue
            r = charts[v["image_path"]][side]
            table = r["table"] if r else None
            seen = [c for c in conds if c in noted and table
                    and (blocks[c] is None or f"Chart (item {k}):" in blocks[c].partition(NOTES_LABEL)[2])]
            sources.append({"type": name, "item": k, "item_id": v["item_id"], "status": r["status"] if r else None,
                            "table": table, "source": charts[v["image_path"]]["source"], "seen_by": seen})
            if r is None:
                entries[name] = None
            elif entries[name] is not None:
                entries[name] += chart_entries(f"item {k}", table)
    for c in (FAKE, ROUND_FAKE):
        if c not in noted or all(v["item_type"] == "table" for _, v in items):
            continue
        b = blocks[c]
        swapped = b[b.index(NOTES_LABEL):] if b and NOTES_LABEL in b else ("" if b is not None else None)
        sources.append({"type": "swapped_table", "condition": c, "text": swapped, "seen_by": [c] if swapped else []})

    nums, lost, gained = [], [], []
    for n in nm.claim_numbers(claim.text):
        r = {"claim_id": i, "number": n.text, "surrounding": n.context,
             **{s: nm.cell_text(n, entries[s]) for s in NUMBER_SOURCES},
             **{f"answer_{c}": nm.cell_text(n, [("câu trả lời", outs[c].response)] if outs[c] else None) for c in CONDS}}
        b, a = ({"": None}.get(r[s], nm.status_of(r[s]) in (nm.EXACT, nm.ROUNDED)) for s in ("chart_before", "chart_after"))
        r["chart_change"] = "" if b is None or a is None or a == b else "lost" if b else "gained"
        if r["chart_change"]:
            (lost if b else gained).append(n.text)
        nums.append(r)

    row = {"claim_id": i, "paper_id": claim.paper_id, "claim": claim.text, "claim_type": gold.claim_type,
           "evidence_kind": evidence_kind(gold), "label": "Entailed" if gold.label else "Refuted",
           "excluded": i in prereg,
           "has_black_background": True if any(blacks) else None if None in blacks else False,
           "images": [v["image_path"] for _, v in items],
           "conditions": {c: _view(outs[c], gold.label) for c in CONDS},
           "pairs": {f"{a}→{b}": {"change": transition(outs[a], outs[b], gold.label),
                                  "same_request": same_request(outs[a], outs[b])} for a, b in PAIRS},
           "chart_numbers_lost": lost, "chart_numbers_gained": gained,
           "table_notes_old": rec.get("notes") if rec else None, "table_notes_new": rec.get("notes_round") if rec else None,
           "note_blocks": blocks, "sources": sources}
    if white:
        w = {c: white[c].get(i) for c in WHITE}
        row["white_run"] = {**{c: _view(w[c], gold.label) for c in WHITE},
                            "change": transition(w["IMG"], w["IMG_WHITE"], gold.label)}
    return row, nums


# ---------------------------------------------------------------- ghi file

def _csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows({k: _flat(r.get(k)) for k in fields} for r in rows)


def _flat(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False)
    # Excel coi ô bắt đầu bằng = + - @ là công thức; số âm thì giữ nguyên
    if isinstance(v, str) and v[:1] in "=+-@" and v[:1] and not re.fullmatch(r"[-+]?[\d.,]+%?", v):
        return "'" + v
    return v


def claim_csv_rows(claims: list[dict]) -> tuple[list[dict], list[str]]:
    keys = ("pred_new", "correct", "pred_old", "status", "finish_reason", "reused_from")
    out = []
    for r in claims:
        d = {k: r[k] for k in ("claim_id", "paper_id", "claim", "claim_type", "evidence_kind", "label", "excluded",
                               "has_black_background")}
        d["images"] = "; ".join(r["images"])
        d.update({f"{c}_{k}": (r["conditions"][c] or {}).get(k) for c in CONDS for k in keys})
        for p, v in r["pairs"].items():
            d.update({p: v["change"], f"{p} same_request": v["same_request"]})
        d["chart_numbers_lost"], d["chart_numbers_gained"] = ("; ".join(r[k]) for k in ("chart_numbers_lost", "chart_numbers_gained"))
        if "white_run" in r:
            d.update({f"white_run_{c}_{k}": (r["white_run"][c] or {}).get(k) for c in WHITE for k in ("pred_new", "correct", "status")})
            d["white_run IMG→IMG_WHITE"] = r["white_run"]["change"]
        out.append(d)
    return out, list(out[0]) if out else ["claim_id"]


def chart_csv_rows(charts: list[dict]) -> tuple[list[dict], list[str]]:
    keys = ("status", "n_rows", "table", "prompt_tokens", "output_tokens", "finish_reason", "background", "image_sent_sha256")
    out = []
    for r in charts:
        d = {k: r[k] for k in ("image_path", "paper_id", "item_id", "caption", "black_background", "source", "was_truncated",
                               "note", "same_table", "table_change")}
        d["claim_ids"] = "; ".join(r["claim_ids"])
        d["changed_cells"] = "; ".join(f"{c['row']}, {c['col']}, {c['before']}, {c['after']}" for c in r["changed_cells"])
        d.update({f"{s}_{k}": (r[s] or {}).get(k) for s in ("before", "after") for k in keys})
        d["human_check"] = ""
        out.append(d)
    return out, list(out[0]) if out else ["image_path"]


def _pair_table(rows: dict[str, dict]) -> list[str]:
    L = ["| Nhóm | n | Đúng trước | Đúng sau | sai→đúng | đúng→sai | Ròng | Request giống hệt | Giống hệt mà đổi kết luận (nhiễu) |",
         "|---|---|---|---|---|---|---|---|---|"]
    return L + [f"| {g} | {r['n']} | {r['correct_a']} | {r['correct_b']} | {r['gain']} | {r['loss']} | {r['net']:+d} | "
                f"{r['same_request']} | {r['noise']} |" for g, r in rows.items()]


def summary_md(d: dict) -> str:
    L = ["# Tóm tắt bộ so sánh từng claim, từng biểu đồ\n", f"Lượt chạy: `{d['run_dir']}`\n", f"> {DISCLAIMER}\n",
         "Trang này chỉ ĐẾM theo `pred_new`. p-value và khoảng tin cậy: xem `eval/verdict_report.md`.\n",
         f"Dòng chính loại {d['n_excluded_prereg']} claim trong `eval.exclude_claims_file` và {d['n_excluded_error']} claim "
         "có lỗi chạy ở bất kỳ điều kiện nào, như báo cáo.\n"]
    if d["warnings"]:
        L += ["## Cảnh báo\n", *(f"- {w}" for w in d["warnings"]), ""]
    L.append("## Theo từng cặp\n")
    for a, b in PAIRS:
        p = d["pairs"].get((a, b))
        L.append(f"### {a} → {b}\n")
        if p is None:
            L.append(f"Không có: lượt chạy thiếu {', '.join(c for c in (a, b) if c not in d['samples'])}.\n")
            continue
        L += [*_pair_table(p["main"]), f"\nĐối chiếu số đúng và mẫu số với `verdict_report.json`: {p['report']}.\n",
              "Mọi claim, chỉ trừ claim lỗi chạy:\n", *_pair_table({"Tất cả": p["all_claims"]["Tất cả"]}), ""]
        if "B0" in (a, b):
            L.append("B0 không có `request_hash` nên hai cột cuối luôn bằng 0, không có nghĩa là không có nhiễu.\n")
    if d["white"]:
        L += ["### Lượt ảnh nền trắng: IMG → IMG_WHITE\n", f"Từ `{d['white_run']}`, chỉ so với IMG của CHÍNH lượt đó.\n",
              *_pair_table(d["white"]), ""]
    ch = d["charts"]
    L += ["## Biểu đồ\n", "| Nguồn bản sau | Số ảnh |", "|---|---|"]
    L += [f"| {k or 'chưa có'} | {n} |" for k, n in sorted(Counter(r["source"] for r in ch).items())]
    L += ["\n| So bảng trước với sau | Số ảnh |", "|---|---|"]
    L += [f"| {k or 'chưa so được'} | {n} |" for k, n in sorted(Counter(r["table_change"] for r in ch).items())]
    n_diff = sum(r["same_table"] is False for r in ch)
    L += [f"\nSố bảng đổi: {n_diff}/{len(ch)}. Log chỉ cho biết số nào ĐỔI, không cho biết số nào ĐÚNG; cột `human_check` để "
          "người kiểm ghi.\n",
          f"Claim có số thấy ở bản đọc trước nhưng mất ở bản sau: {sum(bool(r['chart_numbers_lost']) for r in d['claims'])}; "
          f"ngược lại: {sum(bool(r['chart_numbers_gained']) for r in d['claims'])}.\n", "## Phần thiếu\n"]
    L += [f"- {k}: {n}" for k, n in sorted(d["missing"].items())] or ["Không thiếu gì."]
    return "\n".join(L) + "\n"


def run(cfg: dict, args) -> int:
    from sciverx.evaluation.compare_html import write_html
    from sciverx.evaluation.report import run_dir_of
    given, white = getattr(args, "run_dir", None), getattr(args, "white_run", None)
    rd = Path(given) if given else run_dir_of(cfg)
    for p in filter(None, (rd, Path(white) if white else None)):
        if not list(p.glob("*/verifier_outputs.jsonl")):
            print(f"[compare-log] không có verifier_outputs.jsonl trong {p}")
            return 2
    for p in (work_dir(cfg) / "gold.jsonl", work_dir(cfg) / "claims_input.jsonl"):
        if not p.exists():
            print(f"[compare-log] thiếu dữ liệu prep: {p}")
            return 2
    out = rd / "eval" / "compare"
    out.mkdir(parents=True, exist_ok=True)
    d = build(cfg, rd, out, Path(white) if white else None)
    write_jsonl(out / "claims.jsonl", d["claims"])
    _csv(out / "claims.csv", *claim_csv_rows(d["claims"]))
    _csv(out / "numbers.csv", d["numbers"], ["claim_id", "number", "surrounding", *NUMBER_SOURCES, "chart_change",
                                             *(f"answer_{c}" for c in CONDS)])
    write_jsonl(out / "charts.jsonl", d["charts"])
    _csv(out / "charts.csv", *chart_csv_rows(d["charts"]))
    (out / "summary.md").write_text(summary_md(d), encoding="utf-8")
    write_html(d, out)
    print(f"[compare-log] {len(d['claims'])} claim, {len(d['charts'])} biểu đồ → {out / 'index.html'}")
    for w in d["warnings"]:
        print(f"[compare-log] CẢNH BÁO: {w}")
    if d["missing"]:
        print(f"[compare-log] {len(d['missing'])} loại dữ liệu bị thiếu, xem {out / 'summary.md'}")
    return 0
