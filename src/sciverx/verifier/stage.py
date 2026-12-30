"""Stage `verify` (và `align` / `numeric` / `package` cho S-align) trên máy GPU.

Cấu hình thí nghiệm chọn:
  verifier.setting: S-oracle | S-retr | S-align4 | S-align45
  verifier.table_conditions: [IMG, G0, G1, E0, E1] (S-oracle) hoặc [G1, E1]
  verifier.unified: true → dùng unified_v1 ở S-oracle (X1u)
  m3.methods: phương pháp truy xuất cho S-retr/S-align (mặc định hybrid)
  verifier.sample_names: lượt sinh cần chạy (mặc định cả 4)
Ghi vào outputs/runs/<run_id>/: verifier_requests.jsonl, verifier_outputs.jsonl,
packages.jsonl (S-align). GoldInfo chỉ được đọc để dựng OracleEvidenceLocator ở
S-oracle (bỏ label).
"""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from typing import Callable

from sciverx import chart_readings
from sciverx.chart_assist import CHART_PROMPT_VERSION, extract_charts, parse_markdown_table, render_chart_notes
from sciverx.data.loader import load_paper
from sciverx.evaluation.gold_access import load_gold
from sciverx.evaluation.retrieval_metrics import evidence_kind
from sciverx.m1_prepare import tables_path, units_path, work_dir
from sciverx.m3_retrieve.retrieve import PaperIndex
from sciverx.m4_align.align import ALIGN_PARSER_VERSION
from sciverx.oracle_assist import ROUND_PREFIX, oracle_assist_many
from sciverx.pipeline import run_claim
from sciverx.schemas import ClaimInput, EvidenceUnit, OracleEvidenceLocator, TableRecord, VerifierOutput
from sciverx.utils.claim_list import check_locked, exclude_file_info
from sciverx.utils.hashing import sha256_file
from sciverx.utils.io import read_json, read_jsonl, write_jsonl
from sciverx.utils.manifest import build_manifest, find_or_make_run_id, open_run_dir, update_manifest
from sciverx.utils.progress import ChunkLogger
from sciverx.verifier.build_inputs import BuiltInput, build_oracle
from sciverx.verifier.run_vllm import EngineFatal, preprocess_image, preprocess_image_white, run_samples
from sciverx.verifier.white_background import needs_white_background


def _tables_by_paper(cfg: dict, cond: str) -> dict[str, dict[str, TableRecord]]:
    out: dict[str, dict[str, TableRecord]] = {}
    for r in read_jsonl(tables_path(cfg, cond), TableRecord):
        out.setdefault(r.paper_id, {})[r.table_id] = r
    return out


def _stale_parse_error(rec: dict) -> bool:
    """parse_error do cách đọc JSON cũ của M4 (trước ALIGN_PARSER_VERSION hiện tại): chạy lại."""
    return rec.get("align_status") == "parse_error" and rec.get("align_parser", 1) < ALIGN_PARSER_VERSION


def note_for(rec: dict, x5: dict | None) -> str:
    """Khối ghi chú được dùng cho một claim. x5.only_matched (chốt trước khi chạy): chỉ dùng khi M4
    trả trạng thái "matched" (chọn được ô, không mơ hồ); trường hợp khác không chèn gì, nên request
    giống hệt điều kiện nền (G1 với X5, IMG với X5I)."""
    if not rec.get("notes"):
        return ""
    if (x5 or {}).get("only_matched", False) and rec.get("align_status") != "matched":
        return ""
    return rec["notes"]


def assist_cache_path(run_dir: Path, cond: str) -> Path:
    """X5 và X5I dùng chung một file kết quả M4/M5 (M4 chạy một lần cho cả hai); C1 lưu bảng đọc từ biểu đồ."""
    if cond == "C1":
        return run_dir / "C1" / "chart_assist.jsonl"
    if cond in chart_readings.X5IC_ALL:
        # M4/M5 ở x5_assist.jsonl (M4 chạy một lần cho mọi điều kiện X5IC*), biểu đồ ở chart_assist.jsonl
        return run_dir / "X5IC" / "x5_assist.jsonl"
    return run_dir / ("X5" if cond in ("X5", "X5I") else cond) / "x5_assist.jsonl"


def chart_images(root: Path, claims: list[ClaimInput], locs: dict) -> list[dict]:
    """Mỗi ẢNH biểu đồ bằng chứng một dòng (image_path, paper_id, item_id), theo thứ tự claim. Không chứa claim."""
    out: dict[str, dict] = {}
    for c in claims:
        for v in locs[c.claim_id].visual_items:
            if v["item_type"] != "table":
                out.setdefault(v["image_path"], {"image_path": v["image_path"], "paper_id": c.paper_id,
                                                 "item_id": v["item_id"]})
    return list(out.values())


def chart_caption(root: Path, item: dict) -> str:
    paper = load_paper(root, f"papers/{item['paper_id']}.json")
    return paper.get("image_paths", {}).get(item["item_id"], {}).get("caption", "")


def notes_from_tables(claims: list[ClaimInput], locs: dict, tables: dict[str, str], version: int) -> dict[str, str]:
    return {c.claim_id: render_chart_notes([(k, tables.get(v["image_path"], ""))
                                            for k, v in enumerate(locs[c.claim_id].visual_items, 1)
                                            if v["item_type"] != "table"], version) for c in claims}


def chart_notes_for_claims(cfg: dict, claims: list[ClaimInput], locs: dict, llm, cache: Path | None,
                           load_image: Callable, reread: Callable[[str], bool] = lambda key: False,
                           is_white: Callable[[str], bool] = lambda path: False) -> dict[str, str]:
    """C1: đọc mỗi ẢNH biểu đồ một lần (không thấy claim), lưu vào cache theo đường dẫn ảnh, rồi dựng
    khối ghi chú cho từng claim từ các biểu đồ của nó. Ảnh đã đọc (cùng CHART_PROMPT_VERSION) không đọc lại.
    reread(image_path): ảnh KHÔNG được lấy từ c1.reuse_cache (X5IC_FIX: ảnh đầu vào đã đổi nền).
    is_white(đường dẫn): `load_image` có đặt ảnh đó lên nền trắng không (chỉ để ghi log)."""
    c1 = cfg.get("c1") or {}
    root = Path(cfg["paths"]["data_root"])
    done: dict[str, dict] = {}
    if c1.get("reuse_cache"):
        # Bảng đọc ở lượt trước (cùng prompt đọc biểu đồ, T=0): dùng lại, trừ ảnh bị cắt vì hết token (đọc lại với
        # max_chart_tokens hiện tại). Chỉ đỡ tốn GPU; bước đọc biểu đồ không thấy claim nên không rò gì.
        old = Path(c1["reuse_cache"])
        if not old.exists():
            raise FileNotFoundError(f"c1.reuse_cache không có: {old}")
        done = {r["image_path"]: r for r in read_jsonl(old)
                if r.get("chart_prompt") == CHART_PROMPT_VERSION and r.get("status") != "truncated"
                and not reread(r["image_path"])}
    if cache is not None and cache.exists():
        done.update({r["image_path"]: r for r in read_jsonl(cache) if r.get("chart_prompt") == CHART_PROMPT_VERSION})
    todo = [(it["image_path"], str(root / it["image_path"]), chart_caption(root, it))
            for it in chart_images(root, claims, locs) if it["image_path"] not in done]
    if todo and llm is None:   # count-tokens: không có model, không có số liệu biểu đồ
        print(f"[c1] không có model: {len(todo)} ảnh biểu đồ chưa đọc, tính như IMG", flush=True)
        todo = []
    step = int(c1.get("chunk_size", 64))
    for i in range(0, len(todo), step):
        recs = [t.record() for t in extract_charts(todo[i:i + step], llm, c1, load_image, is_white)]
        if cache is not None:
            append_jsonl(cache, recs)
        done.update({r["image_path"]: r for r in recs})
        print(f"[c1] đọc biểu đồ {min(i + step, len(todo))}/{len(todo)} ảnh", flush=True)
    return notes_from_tables(claims, locs, {k: r.get("table", "") for k, r in done.items()},
                             int(c1.get("notes_version", 1)))


def filter_evidence_kinds(claims: list[ClaimInput], cfg: dict) -> list[ClaimInput]:
    """selection.evidence_kinds (vd [chart_only]): chỉ giữ claim thuộc các nhóm bằng chứng đã chọn.
    selection.black_background_only: true: chỉ giữ claim có ít nhất một ảnh bằng chứng bị nền đen.
    selection.human_tables_only: true: chỉ giữ claim mà MỌI bằng chứng là biểu đồ đã có bảng do người ghi (C1_HUMAN).
    Đọc vị trí bằng chứng (không label) từ gold.jsonl, như S-oracle."""
    sel = cfg.get("selection") or {}
    kinds, black_only = sel.get("evidence_kinds"), sel.get("black_background_only", False)
    human_only = sel.get("human_tables_only", False)
    if not kinds and not black_only and not human_only:
        return claims
    golds = load_gold(work_dir(cfg) / "gold.jsonl")
    keep = claims
    if kinds:
        keep = [c for c in keep if evidence_kind(golds[c.claim_id]) in set(kinds)]
        print(f"[verify] selection.evidence_kinds={list(kinds)}: {len(keep)}/{len(claims)} claim", flush=True)
    if black_only:
        root, n = Path(cfg["paths"]["data_root"]), len(keep)
        keep = [c for c in keep if any(needs_white_background(root / v["image_path"])
                                       for v in golds[c.claim_id].visual_items)]
        print(f"[verify] selection.black_background_only: {len(keep)}/{n} claim", flush=True)
    if human_only:
        have, n = human_tables(cfg), len(keep)
        keep = [c for c in keep if all(v["item_type"] != "table" and v["image_path"] in have
                                       for v in golds[c.claim_id].visual_items)]
        print(f"[verify] selection.human_tables_only: {len(keep)}/{n} claim", flush=True)
        least = int(cfg["c1_human"].get("min_claims", 0))
        if len(keep) < least:
            raise ValueError(f"chỉ có {len(keep)} claim có bảng do người ghi, cần ít nhất {least} (c1_human.min_claims)")
    return keep


def human_tables(cfg: dict) -> dict[str, str]:
    """image_path → bảng do người đọc biểu đồ (scripts/human_notes.py finish). Bảng phải còn nguyên sau
    parse_markdown_table, tức đúng định dạng và giới hạn dòng của bảng do model đọc ở C1."""
    path = Path(cfg["c1_human"]["tables_file"])
    if not path.exists():
        raise FileNotFoundError(f"c1_human.tables_file không có: {path}; chạy scripts/human_notes.py finish trước")
    out: dict[str, str] = {}
    for r in read_jsonl(path):
        table, _, err = parse_markdown_table(r["table"], int((cfg.get("c1") or {}).get("max_rows", 40)))
        if err or table != r["table"] or r["image_path"] in out:
            raise ValueError(f"{path}: bảng của {r['image_path']} hỏng hoặc lặp ({err or 'khác bản chuẩn hóa'})")
        out[r["image_path"]] = table
    print(f"[c1_human] {len(out)} bảng, sha256 {sha256_file(path)[:16]}", flush=True)
    return out


def human_chart_notes(cfg: dict, claims: list[ClaimInput], locs: dict) -> dict[str, str]:
    """C1_HUMAN: như C1 (cùng nhãn khối, cùng vị trí, cùng định dạng), chỉ khác người đọc biểu đồ thay cho model."""
    tables = human_tables(cfg)
    need = {it["image_path"] for it in chart_images(Path(cfg["paths"]["data_root"]), claims, locs)}
    if need - tables.keys():
        raise ValueError(f"{len(need - tables.keys())} biểu đồ chưa có bảng do người ghi; đặt selection.human_tables_only")
    return notes_from_tables(claims, locs, tables, int((cfg.get("c1") or {}).get("notes_version", 1)))


def fixed_chart_notes(cfg: dict, claims: list[ClaimInput], locs: dict, llm, x5ic_dir: Path | None,
                      load_image: Callable) -> dict[str, str]:
    """X5IC_FIX và X5IC_ROUND (chung cache, nên cùng bảng): verifier đọc biểu đồ với nền trắng và
    x5ic_fix.max_chart_tokens. Chỉ đọc lại ảnh bị nền đen và ảnh bị cắt ở X5IC; ảnh khác có cùng đầu vào nên chép bảng của X5IC (ở T=0 đọc lại chỉ thêm nhiễu). X5IC phải chạy trước."""
    c1, cache = {**(cfg.get("c1") or {}), "max_chart_tokens": cfg["x5ic_fix"]["max_chart_tokens"]}, None
    if x5ic_dir is not None:
        c1["reuse_cache"] = x5ic_dir / "chart_assist.jsonl"
        cache = x5ic_dir.parent / chart_readings.FIX / "chart_assist.jsonl"
    root = Path(cfg["paths"]["data_root"])
    return chart_notes_for_claims({**cfg, "c1": c1}, claims, locs, llm, cache, image_loader("IMG_WHITE", load_image),
                                  reread=lambda key: needs_white_background(root / key),
                                  is_white=needs_white_background)


def fake_chart_notes(cfg: dict, claims: list[ClaimInput], locs: dict, x5ic_dir: Path | None,
                     fixed: bool = False) -> dict[str, str]:
    """Tráo các bảng đã đọc trong cùng lượt; không gọi model. X5IC_FAKE tráo bảng của X5IC; X5IC_ROUND_FAKE
    (fixed=True) tráo bảng của X5IC_FIX, tức đúng các bảng X5IC_ROUND dùng. Điều kiện cho bảng phải chạy trước."""
    if x5ic_dir is None:         # count-tokens: chưa có bảng nào, tính như IMG
        return {}
    papers = {it["image_path"]: it["paper_id"] for it in chart_images(Path(cfg["paths"]["data_root"]), claims, locs)}
    recs = {r["image_path"]: r for r in read_jsonl(x5ic_dir / "chart_assist.jsonl")}
    source, missing = "X5IC", papers.keys() - recs.keys()
    if fixed and not missing:
        # file của X5IC_FIX chỉ có ảnh đọc lại; ảnh khác X5IC_FIX chép bảng của X5IC
        root, source = Path(cfg["paths"]["data_root"]), chart_readings.FIX
        path = x5ic_dir.parent / source / "chart_assist.jsonl"
        again = {r["image_path"]: r for r in read_jsonl(path)} if path.exists() else {}
        missing = {k for k in papers if k not in again
                   and (recs[k].get("status") == "truncated" or needs_white_background(root / k))}
        recs.update(again)
    if missing:
        raise chart_readings.ReadingsError(f"{source} chưa đọc {len(missing)} ảnh; chạy xong {source} trước")
    seed = int((cfg.get("x5ic_fake") or {}).get("seed", 2026))
    tables = chart_readings.fake_tables({k: recs[k] for k in papers}, papers, seed)
    return notes_from_tables(claims, locs, tables, int((cfg.get("c1") or {}).get("notes_version", 1)))


def image_loader(cond: str, load_image: Callable) -> Callable:
    """IMG_WHITE: ảnh bị nền đen đọc bằng preprocess_image_white; mọi ảnh và điều kiện khác giữ `load_image`."""
    if cond != "IMG_WHITE":
        return load_image
    return lambda p: preprocess_image_white(p) if needs_white_background(p) else load_image(p)


def build_all_inputs(cfg: dict, claims: list[ClaimInput], cond: str, llm, count: Callable[[str], int],
                     embedder=None, assist_cache: Path | None = None,
                     load_image: Callable = preprocess_image) -> tuple[list[BuiltInput], list]:
    """Trả (inputs, packages). S-oracle đọc vị trí bằng chứng (không label) từ gold.jsonl."""
    vcfg = cfg["verifier"]
    setting = vcfg["setting"]
    root = cfg["paths"]["data_root"]
    inputs, packages = [], []
    if setting == "S-oracle":
        locs = {cid: OracleEvidenceLocator.from_gold(g) for cid, g in load_gold(work_dir(cfg) / "gold.jsonl").items()}
        # X5 = bảng chữ G1 + khối ghi chú M4/M5 (sciverx.oracle_assist); X5I = ảnh bảng (như IMG) + cùng
        # khối ghi chú; IMG = ảnh bảng. M4 luôn chọn ô trên bảng chữ G1 (X5 và X5I dùng chung kết quả).
        # X5IC = ảnh như IMG + ghi chú bảng của X5I (claim có bảng) + số liệu biểu đồ của C1 (claim có biểu đồ)
        # X5IC_FIX, X5IC_ROUND, X5IC_FAKE, X5IC_ROUND_FAKE = X5IC, chỉ đổi nguồn khối số liệu biểu đồ
        # (sciverx.chart_readings); X5IC_ROUND và X5IC_ROUND_FAKE đổi thêm lời ghi chú
        both = cond in chart_readings.X5IC_ALL
        table_cond = "IMG" if both else {"X5": "G1", "X5I": "IMG", "C1": "IMG", "C1_HUMAN": "IMG",
                                                "IMG_WHITE": "IMG"}.get(cond, cond)
        tables = (_tables_by_paper(cfg, "G1" if cond in ("X5", "X5I") or both else cond)
                  if cond not in ("IMG", "C1", "C1_HUMAN", "IMG_WHITE") else {})
        x5 = (cfg.get("x5") or {}) if cond in ("X5", "X5I") or both else None
        if x5 is not None and vcfg.get("unified", False):
            raise ValueError("X5/X5I giữ prompt sciver_p*: không dùng cùng verifier.unified")
        notes_of: dict[str, dict] = {}
        if x5 is not None:
            # Kết quả M4/M5 được lưu lại: chạy lại sau khi engine sập dùng đúng khối ghi chú cũ,
            # nên request_hash không đổi và claim đã xong không bị chạy lại (M4 ở T=0 vẫn có thể dao động).
            if assist_cache is not None and assist_cache.exists():
                notes_of = {r["claim_id"]: r for r in read_jsonl(assist_cache)}
            # Claim M4 trả parse_error được chạy lại (vd sau khi sửa bug đọc JSON của M4); kết quả cũ
            # của claim khác giữ nguyên để request_hash không đổi. Bản ghi mới được nối vào cache, bản sau thắng.
            todo = [c for c in claims if c.claim_id not in notes_of or _stale_parse_error(notes_of[c.claim_id])]
            if llm is None and todo:   # count-tokens: không có model, khối ghi chú (vài trăm token) bị bỏ qua
                print(f"[x5] không có model: {len(todo)} claim chưa có ghi chú M4/M5, tính như G1", flush=True)
                todo = []
            step = int(x5.get("chunk_size", 64))
            for i in range(0, len(todo), step):
                part = todo[i:i + step]
                res = oracle_assist_many([(c, locs[c.claim_id], tables.get(c.paper_id, {})) for c in part],
                                         llm, x5, count)
                recs = [{"claim_id": c.claim_id, "condition": cond, **a.meta(),
                         "align_parser": ALIGN_PARSER_VERSION, "notes": a.notes, "notes_round": a.notes_round,
                         "cells": a.cells, "checks": a.checks}
                        for c, a in zip(part, res)]
                if assist_cache is not None:
                    append_jsonl(assist_cache, recs)
                notes_of.update({r["claim_id"]: r for r in recs})
                print(f"[x5] M4/M5 {min(i + step, len(todo))}/{len(todo)} claim", flush=True)
        chart_cache = (assist_cache.with_name("chart_assist.jsonl") if cond == "X5IC" and assist_cache is not None
                       else assist_cache)
        chart_notes = (chart_notes_for_claims(cfg, claims, locs, llm, chart_cache, load_image)
                       if cond in ("C1", "X5IC") else {})
        x5ic_dir = assist_cache.parent if assist_cache is not None else None
        if cond in (chart_readings.FIX, chart_readings.ROUND):
            chart_notes = fixed_chart_notes(cfg, claims, locs, llm, x5ic_dir, load_image)
        elif cond == "C1_HUMAN":
            chart_notes = human_chart_notes(cfg, claims, locs)
        elif cond in (chart_readings.FAKE, chart_readings.ROUND_FAKE):
            chart_notes = fake_chart_notes(cfg, claims, locs, x5ic_dir, fixed=cond == chart_readings.ROUND_FAKE)
        text_bold = bool(vcfg.get("text_bold", False))
        for c in claims:
            paper = load_paper(root, f"papers/{c.paper_id}.json")
            rec = notes_of.get(c.claim_id)
            if rec is not None and cond in chart_readings.ROUND_NOTES:
                rec = {**rec, "notes": rec["notes_round"]}
            parts = [note_for(rec, x5) if rec is not None else "", chart_notes.get(c.claim_id, "")]
            notes = "\n\n".join(p for p in parts if p)
            if notes and cond in chart_readings.ROUND_NOTES:
                notes = ROUND_PREFIX + "\n\n" + notes
            b = build_oracle(c, locs[c.claim_id], paper, table_cond, tables.get(c.paper_id, {}), root,
                             unified=vcfg.get("unified", False), notes=notes, text_bold=text_bold,
                             white_background=cond == "IMG_WHITE")
            if rec is not None:
                b.meta.append({**{k: v for k, v in rec.items()
                                  if k not in ("claim_id", "condition", "notes", "notes_round", "cells", "checks")},
                               "notes_used": bool(notes)})
            inputs.append(b)
        return inputs, packages
    method = vcfg.get("method", "hybrid")
    tables = _tables_by_paper(cfg, cond)
    units = read_jsonl(units_path(cfg, cond), EvidenceUnit)
    by_paper: dict[str, list[EvidenceUnit]] = {}
    for u in units:
        by_paper.setdefault(u.paper_id, []).append(u)
    qvecs = embedder.encode([c.text for c in claims]) if embedder is not None and method != "bm25" else None
    indexes: dict[str, PaperIndex] = {}
    for i, c in enumerate(claims):
        if c.paper_id not in indexes:
            indexes[c.paper_id] = PaperIndex.build(c.paper_id, cond, by_paper.get(c.paper_id, []),
                                                   embedder if method != "bm25" else None)
        paper = load_paper(root, f"papers/{c.paper_id}.json")
        sections = {str(s["section_id"]): s.get("text") or "" for s in paper["sections"]}
        r = run_claim(c, indexes[c.paper_id], tables.get(c.paper_id, {}), sections, setting, method, cfg,
                      count, llm, qvecs[i] if qvecs is not None else None, root)
        inputs.append(r.verifier_input)
        if r.package is not None:
            packages.append(r.package)
    return inputs, packages


def run_verify(cfg: dict, args, llm=None, count: Callable[[str], int] | None = None, embedder=None,
               load_image=preprocess_image) -> int:
    vcfg = cfg["verifier"]
    claims = filter_evidence_kinds(filter_claims(read_jsonl(work_dir(cfg) / "claims_input.jsonl", ClaimInput), cfg), cfg)
    # Danh sách loại chốt trước: kiểm TRƯỚC khi nạp model; sha256 khóa vào manifest khi mở lượt chạy
    try:
        excl_info = exclude_file_info(cfg)
    except FileNotFoundError as exc:
        print(f"[verify] {exc}; lập và commit danh sách loại trước khi chạy (xem config)")
        return 2
    if excl_info is not None and excl_info["git_committed"] is False:
        print(f"[verify] CẢNH BÁO: {excl_info['path']} chưa commit hoặc có thay đổi chưa commit; "
              "commit trước khi chạy để có mốc thời gian chốt danh sách")
    if llm is None:  # pragma: no cover - GPU
        from sciverx.verifier.run_vllm import VllmClient
        llm = VllmClient(vcfg["model"], vcfg.get("max_model_len", 32768), vcfg.get("limit_mm_per_prompt"),
                         revision=vcfg.get("revision"), engine=vcfg.get("engine"), patches=vcfg.get("patches"))
    if count is None:  # pragma: no cover
        from sciverx.m3_retrieve.stage import qwen_token_counter
        count = qwen_token_counter(vcfg["model"])
    if embedder is None and vcfg["setting"] != "S-oracle" and vcfg.get("method", "hybrid") != "bm25":  # pragma: no cover
        from sciverx.m3_retrieve.rankers import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder(cfg["m1"]["units"]["embed_model"])
    names = vcfg.get("sample_names")
    samples = [s for s in vcfg["samples"] if not names or s["name"] in names]
    exp = cfg.get("experiment", "verify")
    run_id = find_or_make_run_id(cfg["paths"]["outputs"], exp, cfg["split"], cfg)
    run_dir = Path(open_run_dir(cfg["paths"]["outputs"], build_manifest(run_id, cfg, [c.claim_id for c in claims])))
    msg = check_locked(read_json(run_dir / "manifest.json"), excl_info)
    if msg:
        print(f"[verify] {msg}; không chạy tiếp")
        return 2
    system = vcfg.get("system", "P0")
    started = time.monotonic()
    counts: Counter = Counter()
    conds = vcfg["table_conditions"]
    if cfg.get("only_conditions"):        # --conditions: chỉ chạy một phần, cùng run_id
        unknown = [c for c in cfg["only_conditions"] if c not in conds]
        if unknown:
            raise ValueError(f"--conditions {unknown} không có trong table_conditions {conds}")
        conds = [c for c in conds if c in cfg["only_conditions"]]
    for cond in conds:
        inputs, packages = build_all_inputs(cfg, claims, cond, llm, count, embedder,
                                            assist_cache=assist_cache_path(run_dir, cond), load_image=load_image)
        write_jsonl(run_dir / cond / "verifier_requests.jsonl", [b.request for b in inputs])
        if packages:
            write_jsonl(run_dir / cond / "packages.jsonl", packages)
        out_path = run_dir / cond / "verifier_outputs.jsonl"
        bases = (vcfg.get("reuse_identical") or {}).get(cond) or []
        for base in [bases] if isinstance(bases, str) else bases:   # nhiều nền: nền đứng trước được ưu tiên
            # Request giống hệt điều kiện nền (vd X5I không có ghi chú = IMG): chép câu trả lời của nền
            # thay vì sinh lại; ở T=0 sinh lại chỉ thêm nhiễu (khoảng 16% claim tự đổi kết luận).
            copies = reuse_identical_outputs(inputs, load_previous_outputs(run_dir / base / "verifier_outputs.jsonl"),
                                             samples, cond, base, load_previous_outputs(out_path))
            if copies:
                append_jsonl(out_path, copies)
                print(f"[verify] {cond}: chép {len(copies)} câu trả lời của {base} (request giống hệt)", flush=True)
        prev = load_previous_outputs(out_path)
        crash = CrashState.load(run_dir / cond / "crash_state.json")
        give_up = crash.give_up(vcfg.get("max_alone_crashes", 2))
        # Mẫu lỗi được chạy lại, TRỪ mẫu đã bỏ cuộc vì làm sập engine khi chạy riêng
        done = {k: o.request_hash for k, o in prev.items() if o.status != "error" or k in give_up}
        try:
            new = run_samples(llm, inputs, samples, vcfg.get("max_tokens", 10240), run_id=run_id, system=system,
                              setting=vcfg["setting"], table_condition=cond,
                              load_image=image_loader(cond, load_image),
                              max_retries=vcfg.get("max_retries", 1), done=done,
                              chunk_size=vcfg.get("chunk_size", 64),
                              on_chunk=ChunkLogger(f"verify {cond}", len(inputs) * len(samples) - len(done),
                                                   run_dir / cond / "timing.jsonl",
                                                   then=lambda chunk, p=out_path: append_jsonl(p, chunk),
                                                   log_claims=vcfg.get("log_claims", "problems"),
                                                   max_tokens=vcfg.get("max_tokens", 10240)),
                              isolate=crash.isolated(), give_up=give_up)
        except EngineFatal as exc:
            crash.record(exc.keys, str(exc))
            crash.save()
            print(f"[verify] ENGINE SẬP ở {cond} ({len(exc.keys)} request đang chạy): {exc}\n"
                  f"[verify] đã lưu crash_state; chạy lại đúng lệnh này để tiếp tục (mã thoát 3)")
            return EXIT_ENGINE_CRASH
        # Ghi lại bản gọn: mỗi (claim, lượt) một dòng, bản mới thắng bản cũ, theo thứ tự input × lượt
        merged = {**prev, **{(o.claim_id, o.sample_name): o for o in new}}
        order = [(b.request.claim_id, s["name"]) for s in samples for b in inputs]
        outs = [merged[k] for k in order if k in merged]
        write_jsonl(out_path, outs)
        counts.update(error_counts(outs))
        print(f"[verify] {vcfg['setting']}/{cond}: {len(inputs)} claim × {len(samples)} lượt "
              f"(mới {len(new)}, dùng lại {len(outs) - len(new)})")
    update_manifest(run_dir, model=vcfg["model"], model_revision=vcfg.get("revision"),
                    seeds=[s["seed"] for s in samples], duration_s=round(time.monotonic() - started, 1),
                    error_counts=dict(counts), runtime=getattr(llm, "runtime", {}))
    print(f"[verify] → {run_dir}  (đếm: {dict(counts)})")
    return 0


EXIT_ENGINE_CRASH = 3


def reuse_identical_outputs(inputs: list[BuiltInput], base_outs: dict, samples: list[dict], name: str,
                            base: str, prev: dict) -> list[VerifierOutput]:
    """Câu trả lời của điều kiện `base` cho các request GIỐNG HỆT (cùng request_hash = prompt_id + nội
    dung + ảnh), cùng lượt sinh (tên, temperature, seed), trạng thái ok, và chưa có ở `name`.
    Như pot.stage.reuse_img_outputs; bản chép ghi reused_from=base."""
    out = []
    for s in samples:
        for b in inputs:
            key = (b.request.claim_id, s["name"])
            o, have = base_outs.get(key), prev.get(key)
            if have is not None and have.request_hash == b.request.request_hash:
                continue
            if (o is None or o.status != "ok" or o.request_hash != b.request.request_hash
                    or o.temperature != s["temperature"] or o.seed != s["seed"]):
                continue
            out.append(o.model_copy(update={"table_condition": name, "reused_from": base}))
    return out


def filter_claims(claims: list[ClaimInput], cfg: dict) -> list[ClaimInput]:
    """Lọc theo danh sách claim_id (`claim_ids`, từ --claims) rồi theo --limit (N claim đầu).
    Thứ tự giữ như claims_input. Thiếu id nào trong danh sách thì báo lỗi ngay."""
    if cfg.get("claim_ids"):
        want = list(dict.fromkeys(cfg["claim_ids"]))
        have = {c.claim_id for c in claims}
        missing = [c for c in want if c not in have]
        if missing:
            raise ValueError(f"claim_id không có trong claims_input: {missing[:5]}{'…' if len(missing) > 5 else ''}")
        keep = set(want)
        claims = [c for c in claims if c.claim_id in keep]
    if cfg.get("limit"):
        claims = claims[: cfg["limit"]]
    return claims


class CrashState:
    """crash_state.json của một điều kiện: đếm số lần mỗi (claim, lượt) nằm trong lô làm sập
    engine ("in_batch") và số lần sập khi chạy RIÊNG ("alone"). Cách làm của run_full.py (Khoa):
    lô sập → lần sau chạy riêng từng claim; claim sập ≥ max_alone_crashes lần khi chạy riêng →
    ghi lỗi và bỏ qua."""

    def __init__(self, path: Path, data: dict | None = None):
        self.path = path
        self.data = data or {"in_batch": {}, "alone": {}, "events": []}

    @staticmethod
    def _k(key: tuple[str, str]) -> str:
        return f"{key[0]}|{key[1]}"

    @classmethod
    def load(cls, path: Path) -> "CrashState":
        import json
        return cls(path, json.loads(path.read_text(encoding="utf-8")) if path.exists() else None)

    def save(self) -> None:
        import json
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")

    def record(self, keys: list[tuple[str, str]], message: str) -> None:
        bucket = "alone" if len(keys) == 1 else "in_batch"
        for k in keys:
            self.data[bucket][self._k(k)] = self.data[bucket].get(self._k(k), 0) + 1
        self.data["events"].append({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_keys": len(keys),
                                    "keys": [self._k(k) for k in keys][:64], "error": message[:300]})

    def isolated(self) -> set[tuple[str, str]]:
        return {tuple(k.split("|", 1)) for k in (*self.data["in_batch"], *self.data["alone"])}

    def give_up(self, max_alone: int = 2) -> dict[tuple[str, str], str]:
        return {tuple(k.split("|", 1)): f"engine_crash_alone_x{n}"
                for k, n in self.data["alone"].items() if n >= max_alone}


def append_jsonl(path: Path, records: list) -> None:
    """Ghi nối ngay sau mỗi lô (flush + fsync) để GPU ngắt giữa chừng không mất lô đã xong."""
    import json
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write((json.dumps(r, ensure_ascii=False) if isinstance(r, dict) else r.model_dump_json()) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_previous_outputs(path: Path) -> dict[tuple[str, str], VerifierOutput]:
    """Đầu ra đã có từ lần chạy trước (cùng run_id): (claim_id, sample_name) → bản ghi
    cuối cùng. Dòng hỏng ở cuối file (ghi dở khi máy tắt) bị bỏ qua."""
    out: dict[tuple[str, str], VerifierOutput] = {}
    if not path.exists():
        return out
    import json
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            o = VerifierOutput.model_validate(json.loads(line))
        except Exception:  # noqa: BLE001 - dòng ghi dở
            continue
        out[(o.claim_id, o.sample_name)] = o
    return out


def error_counts(outs: list) -> dict[str, int]:
    """Số đầu ra theo status, số bị cắt (finish_reason = length) và tổng số lần retry."""
    c = Counter(o.status for o in outs)
    c["truncated"] = sum(o.finish_reason == "length" for o in outs)
    c["retries"] = sum(o.attempts - 1 for o in outs)
    c["total"] = len(outs)
    return dict(c)
