"""Stage `pot`: Program-of-Thought trên claim có bảng (S-oracle, T theo config).

Chạy SAU `verify` (IMG) của cùng config, ghi vào cùng thư mục lượt chạy:
  POT/code_outputs.jsonl     lượt 1: code do model viết (VerifierOutput, response = code)
  POT/pot_trace.jsonl        code, kết quả sandbox, lỗi, khối đã chèn, theo (claim, lượt)
  <tên biến thể>/verifier_outputs.jsonl, verifier_requests.jsonl   lượt 2 (báo cáo đọc như IMG)
Biến thể (`pot.variants`): mode "exec" = chèn kết quả chạy code (PoT); mode "noexec" = chèn code
nhưng không chạy (đối chứng: tách phần đóng góp của việc chạy code). Claim không có bảng dùng
được, code lỗi hoặc kết quả rỗng: prompt lượt 2 giống hệt IMG (cùng request_hash).
Chạy lại đúng lệnh thì tiếp tục từ chỗ dừng (cả hai lượt ghi theo lô).
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

from sciverx.data.loader import load_paper
from sciverx.evaluation.gold_access import load_gold
from sciverx.m1_prepare import work_dir
from sciverx.pot.prompts import (CODE_PROMPT_ID, DECIDE_PROMPT_ID, REPAIR_PROMPT_ID, code_prompt, evidence_block,
                                 insert_block, repair_prompt)
from sciverx.pot.sandbox import extract_code, run_code, trim_unparsable
from sciverx.pot.table_frame import describe, frame_ok, table_frame
from sciverx.schemas import ClaimInput, OracleEvidenceLocator, VerifierOutput
from sciverx.utils.claim_list import check_locked, exclude_file_info
from sciverx.utils.io import read_json, read_jsonl, write_jsonl
from sciverx.utils.manifest import build_manifest, find_or_make_run_id, open_run_dir
from sciverx.utils.progress import ChunkLogger
from sciverx.verifier.build_inputs import BuiltInput, _caption
from sciverx.verifier.run_vllm import EngineFatal, preprocess_image, run_samples
from sciverx.verifier.request_hash import make_request
from sciverx.verifier.stage import (EXIT_ENGINE_CRASH, _tables_by_paper, append_jsonl, build_all_inputs,
                                    filter_claims, load_previous_outputs)

DEFAULTS = {"variants": [{"name": "POT", "mode": "exec"}], "code_max_tokens": 1024, "timeout_s": 5.0,
            "reuse_img": True, "repair": True}


def pot_cfg(cfg: dict) -> dict:
    return {**DEFAULTS, **(cfg.get("pot") or {})}


def frames_for(loc: OracleEvidenceLocator, tables: dict) -> list[dict]:
    """Khung của các bảng bằng chứng, theo thứ tự trong claim: T1, T2. Bảng không dùng được bị bỏ."""
    out = []
    for v in loc.visual_items:
        if v["item_type"] != "table":
            continue
        rec = tables.get(str(v["item_id"]))
        f = table_frame(rec, f"T{len(out) + 1}") if rec is not None else None
        if frame_ok(f):
            out.append(f)
    return out


def _done(path: Path) -> dict[tuple[str, str], str]:
    return {k: o.request_hash for k, o in load_previous_outputs(path).items() if o.status != "error"}


def _compact(path: Path, order: list[tuple[str, str]]) -> list[VerifierOutput]:
    merged = load_previous_outputs(path)
    outs = [merged[k] for k in order if k in merged]
    write_jsonl(path, outs)
    return outs


def run(cfg: dict, args, llm=None, load_image=preprocess_image) -> int:
    vcfg, pcfg = cfg["verifier"], pot_cfg(cfg)
    if vcfg.get("setting", "S-oracle") != "S-oracle":
        print("[pot] chỉ hỗ trợ verifier.setting S-oracle")
        return 2
    try:
        excl_info = exclude_file_info(cfg)
    except FileNotFoundError as exc:
        print(f"[pot] {exc}")
        return 2
    golds = load_gold(work_dir(cfg) / "gold.jsonl")
    locs = {cid: OracleEvidenceLocator.from_gold(g) for cid, g in golds.items()}
    claims = [c for c in filter_claims(read_jsonl(work_dir(cfg) / "claims_input.jsonl", ClaimInput), cfg)
              if any(v["item_type"] == "table" for v in locs[c.claim_id].visual_items)]
    names = vcfg.get("sample_names")
    samples = [s for s in vcfg["samples"] if not names or s["name"] in names]
    run_id = find_or_make_run_id(cfg["paths"]["outputs"], cfg.get("experiment", "verify"), cfg["split"], cfg)
    run_dir = Path(open_run_dir(cfg["paths"]["outputs"], build_manifest(run_id, cfg, [c.claim_id for c in claims])))
    msg = check_locked(read_json(run_dir / "manifest.json"), excl_info)
    if msg:
        print(f"[pot] {msg}; không chạy tiếp")
        return 2
    if llm is None:  # pragma: no cover - GPU
        from sciverx.verifier.run_vllm import VllmClient
        llm = VllmClient(vcfg["model"], vcfg.get("max_model_len", 32768), vcfg.get("limit_mm_per_prompt"),
                         revision=vcfg.get("revision"), engine=vcfg.get("engine"), patches=vcfg.get("patches"),
                         chat_template_kwargs=vcfg.get("chat_template_kwargs"))
    started = time.monotonic()
    root = cfg["paths"]["data_root"]
    img_inputs, _ = build_all_inputs(cfg, claims, "IMG", llm, lambda s: 0)
    tables = _tables_by_paper(cfg, "G1")
    frames = {c.claim_id: frames_for(locs[c.claim_id], tables.get(c.paper_id, {})) for c in claims}

    # ---- lượt 1: model viết code (chỉ claim có bảng dùng được)
    code_inputs = []
    for c, b in zip(claims, img_inputs):
        fr = frames[c.claim_id]
        if not fr:
            continue
        paper = load_paper(root, f"papers/{c.paper_id}.json")
        items = locs[c.claim_id].visual_items
        text = code_prompt(c.text, [_caption(paper, v["item_type"], v["item_id"]) for v in items],
                           "\n".join(describe(f) for f in fr), any(v["item_type"] != "table" for v in items))
        code_inputs.append(BuiltInput(make_request(c.claim_id, CODE_PROMPT_ID, text, b.images), b.images))
    pdir = run_dir / "POT"
    common = dict(run_id=run_id, system=vcfg.get("system", "P0"), setting="S-oracle", load_image=load_image,
                  max_retries=vcfg.get("max_retries", 1), chunk_size=vcfg.get("chunk_size", 64))
    code_path = pdir / "code_outputs.jsonl"
    log_claims = vcfg.get("log_claims", "problems")
    timing: dict[str, float] = {}
    t_pass = time.monotonic()
    try:
        done_code = _done(code_path)
        todo = sum(done_code.get((b.request.claim_id, s["name"])) != b.request.request_hash
                   for s in samples for b in code_inputs)
        run_samples(llm, code_inputs, samples, pcfg["code_max_tokens"], table_condition="IMG", done=done_code,
                    on_chunk=ChunkLogger("pot code", todo,
                                         pdir / "timing.jsonl", then=lambda ch: append_jsonl(code_path, ch),
                                         log_claims=log_claims, max_tokens=pcfg["code_max_tokens"],
                                         expect_verdict=False),
                    **common)
    except EngineFatal as exc:
        print(f"[pot] ENGINE SẬP ở lượt viết code: {exc}; chạy lại đúng lệnh để tiếp tục")
        return EXIT_ENGINE_CRASH
    codes = {(o.claim_id, o.sample_name): o for o in
             _compact(code_path, [(b.request.claim_id, s["name"]) for s in samples for b in code_inputs])}

    timing["code_pass_s"] = round(time.monotonic() - t_pass, 1)
    t_pass = time.monotonic()
    # ---- chạy code trong sandbox (lần 1)
    trace_path = pdir / "pot_trace.jsonl"
    old = {(t["claim_id"], t["sample_name"]): t for t in
           (json.loads(x) for x in trace_path.read_text(encoding="utf-8").splitlines() if x.strip())} \
        if trace_path.exists() else {}
    first: dict[tuple[str, str], dict] = {}
    for (cid, sname), o in codes.items():
        prev = old.get((cid, sname))
        if prev and prev.get("code_request_hash") == o.request_hash and "attempt1" in prev:
            first[(cid, sname)] = prev["attempt1"]
            continue
        code = extract_code(o.response) if o.status != "error" else None
        first[(cid, sname)] = _attempt(code, frames[cid], pcfg["timeout_s"],
                                       None if code else ("no code block" if o.status != "error"
                                                          else f"model error: {o.error}"),
                                       truncated=o.finish_reason == "length")
    timing["sandbox_s"] = round(time.monotonic() - t_pass, 1)

    # ---- tự sửa một lần: code lỗi, không có code, hoặc kết quả rỗng → gửi lại kèm code cũ và lỗi
    second: dict[tuple[str, str], dict] = {}
    if pcfg["repair"]:
        t_pass = time.monotonic()
        by_claim = {b.request.claim_id: b for b in code_inputs}
        repair_path = pdir / "repair_outputs.jsonl"
        for s in samples:
            failed = [cid for (cid, sname), a in first.items()
                      if sname == s["name"] and not (a["exec_ok"] and a["result"])]
            rin = [BuiltInput(make_request(cid, REPAIR_PROMPT_ID, repair_prompt(by_claim[cid].request.text,
                                                                                first[(cid, s["name"])]),
                                           by_claim[cid].images), by_claim[cid].images) for cid in failed]
            done_rep = _done(repair_path)
            todo = sum(done_rep.get((b.request.claim_id, s["name"])) != b.request.request_hash for b in rin)
            try:
                run_samples(llm, rin, [s], pcfg["code_max_tokens"], table_condition="IMG", done=done_rep,
                            on_chunk=ChunkLogger("pot repair", todo, pdir / "timing.jsonl",
                                                 then=lambda ch: append_jsonl(repair_path, ch), log_claims=log_claims,
                                                 max_tokens=pcfg["code_max_tokens"], expect_verdict=False), **common)
            except EngineFatal as exc:
                print(f"[pot] ENGINE SẬP ở lượt tự sửa: {exc}; chạy lại đúng lệnh để tiếp tục")
                return EXIT_ENGINE_CRASH
            reps = load_previous_outputs(repair_path)
            for b in rin:
                o = reps.get((b.request.claim_id, s["name"]))
                if o is None or o.request_hash != b.request.request_hash:
                    continue
                code = extract_code(o.response) if o.status != "error" else None
                second[(b.request.claim_id, s["name"])] = _attempt(
                    code, frames[b.request.claim_id], pcfg["timeout_s"],
                    None if code else ("no code block" if o.status != "error" else f"model error: {o.error}"),
                    truncated=o.finish_reason == "length")
        timing["repair_s"] = round(time.monotonic() - t_pass, 1)

    trace = {}
    for key, a1 in first.items():
        a2 = second.get(key)
        use = a2 if a2 and a2["exec_ok"] and a2["result"] else a1
        trace[key] = {"claim_id": key[0], "sample_name": key[1], "code_request_hash": codes[key].request_hash,
                      **use, "repaired": use is a2, "attempt1": a1, **({"attempt2": a2} if a2 else {})}
    write_jsonl(trace_path, [trace[k] for k in sorted(trace)])
    log_sandbox([trace[k] for k in sorted(trace)], log_claims)

    # ---- lượt 2: từng biến thể, prompt IMG + khối bằng chứng
    img_outs = load_previous_outputs(run_dir / "IMG" / "verifier_outputs.jsonl") if pcfg["reuse_img"] else {}
    reused: Counter = Counter()
    for var in pcfg["variants"]:
        name, mode = var["name"], var.get("mode", "exec")
        t_pass = time.monotonic()
        for s in samples:
            inputs = []
            for c, b in zip(claims, img_inputs):
                t = trace.get((c.claim_id, s["name"]), {})
                ok = t.get("exec_ok")
                block = evidence_block(mode, result=t.get("result") if ok else None, code=t.get("code"),
                                       lookups=t.get("lookups") if ok else None)   # noexec: cùng tập claim với POT
                if block is None:
                    inputs.append(b)           # giống hệt IMG
                else:
                    inputs.append(BuiltInput(make_request(c.claim_id, DECIDE_PROMPT_ID[mode],
                                                          insert_block(b.request.text, block), b.images), b.images))
            out_path = run_dir / name / "verifier_outputs.jsonl"
            append_jsonl(run_dir / name / "verifier_requests.jsonl", [i.request for i in inputs])
            copies = reuse_img_outputs(inputs, img_outs, s, name, _done(out_path))
            if copies:
                append_jsonl(out_path, copies)
                ids = [o.claim_id for o in copies]
                # chỉ ASCII: console Windows (cp1252) không in được tiếng Việt
                print(f"[pot {name}] reused IMG answers (identical request) for {len(ids)} claims"
                      + (f": {' '.join(ids)}" if log_claims == "all" else ""), flush=True)
            reused[name] += sum(o.reused_from == "IMG" and o.sample_name == s["name"]
                                for o in load_previous_outputs(out_path).values())
            try:
                done_dec = _done(out_path)
                todo = sum(done_dec.get((b.request.claim_id, s["name"])) != b.request.request_hash for b in inputs)
                run_samples(llm, inputs, [s], vcfg.get("max_tokens", 10240), table_condition=name, done=done_dec,
                            on_chunk=ChunkLogger(f"pot {name}", todo,
                                                 run_dir / name / "timing.jsonl",
                                                 then=lambda ch, p=out_path: append_jsonl(p, ch),
                                                 log_claims=log_claims, max_tokens=vcfg.get("max_tokens", 10240)),
                            **common)
            except EngineFatal as exc:
                print(f"[pot] ENGINE SẬP ở {name}: {exc}; chạy lại đúng lệnh để tiếp tục")
                return EXIT_ENGINE_CRASH
        order = [(c.claim_id, s["name"]) for s in samples for c in claims]
        _compact(out_path, order)
        timing[f"{name}_pass_s"] = round(time.monotonic() - t_pass, 1)
        _dedupe_requests(run_dir / name / "verifier_requests.jsonl")
    summary = summarize(claims, frames, trace, samples)
    summary["reuse_img"] = pcfg["reuse_img"]
    summary["n_reused_from_img"] = dict(reused)
    summary["runtime"] = getattr(llm, "runtime", {})
    img_rt = (read_json(run_dir / "manifest.json") or {}).get("runtime") or {}
    summary["same_runtime_as_img_manifest"] = (None if not img_rt or not summary["runtime"]
                                               else _rt_key(img_rt) == _rt_key(summary["runtime"]))
    summary["timing_s"] = timing
    summary["duration_s"] = round(time.monotonic() - started, 1)
    (pdir / "pot_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    # chỉ ASCII: console Windows (cp1252) không in được tiếng Việt
    print(f"[pot] {summary['n_claims']} table claims, {summary['n_with_frames']} with usable tables, "
          f"code {summary['n_code']}, exec ok {summary['n_exec_ok']}, non-empty {summary['n_nonempty']} -> {run_dir}")
    return 0


def _attempt(code: str | None, frames: list[dict], timeout_s: float, no_code_reason: str | None,
             truncated: bool = False) -> dict:
    """Chạy code; code bị cắt (truncated) thì bỏ các dòng cuối dở trước (`trim_unparsable`)."""
    n_cut = 0
    if code and truncated:
        code, n_cut = trim_unparsable(code)
    res = run_code(code, frames, timeout_s) if code else None
    lookups = res.lookups if res else []
    return {"code": code, "exec_ok": bool(res and res.ok), "result": res.result if res else {},
            "lookups": lookups, "n_loose": sum(lk["match"] == "loose" for lk in lookups),
            "error": res.error if res else no_code_reason, **({"n_cut_lines": n_cut} if n_cut else {})}


def sandbox_line(t: dict) -> str:
    """Một dòng cho một claim sau sandbox: code có chạy không, lỗi, số ô tra, khớp lỏng, số khóa kết quả."""
    if not t.get("code"):
        status = f"NO CODE ({t.get('error') or '-'})"
    elif not t.get("exec_ok"):
        status = f"exec=FAIL {t.get('error') or ''}"
    else:
        status = f"exec=ok result {len(t.get('result') or {})} keys"
    loose = [lk for lk in t.get("lookups") or [] if lk["match"] == "loose"]
    lk = f" | lookups {len(t.get('lookups') or [])}"
    if loose:
        lk += f" ({len(loose)} loose: " + ", ".join(f"{x['asked_row']!r}/{x['asked_col']!r} -> {x['row']!r}/{x['col']!r}"
                                                     for x in loose[:3]) + ")"
    fix = " (repaired)" if t.get("repaired") else (" (repair failed)" if "attempt2" in t else "")
    if t.get("n_cut_lines"):
        fix += f" (cut {t['n_cut_lines']} truncated lines)"
    line = f"[pot sandbox] {t['claim_id']:<16} {status[:160]}{fix}{lk}"
    return line.encode("ascii", "backslashreplace").decode("ascii")


def log_sandbox(traces: list[dict], log_claims: str) -> None:
    """In kết quả sandbox của các claim vừa chạy: "all" mọi claim; "problems" claim không có code, code lỗi,
    kết quả rỗng hoặc có khớp lỏng; "none" không in. Không có nhãn."""
    if log_claims == "none":
        return
    for t in traces:
        bad = not t.get("exec_ok") or not t.get("result") or t.get("n_loose", 0) > 0
        if log_claims == "all" or bad:
            print(sandbox_line(t), flush=True)


def _rt_key(rt: dict) -> tuple:
    """Phần môi trường phải trùng giữa IMG và PoT để được dùng lại câu trả lời."""
    return tuple(str(rt.get(k)) for k in ("max_model_len", "gpu_memory_utilization", "revision", "patches",
                                          "vllm", "torch", "gpu"))


def reuse_img_outputs(inputs: list[BuiltInput], img_outs: dict, s: dict, name: str,
                      done: dict) -> list[VerifierOutput]:
    """Request GIỐNG HỆT IMG (cùng request_hash = prompt_id + nội dung + ảnh) ở cùng lượt sinh (tên,
    temperature, seed) và câu trả lời IMG ok → chép câu trả lời IMG thay vì sinh lại: ở T=0 sinh lại
    chỉ thêm nhiễu (khoảng 16% claim tự đổi kết luận). Bản chép ghi reused_from="IMG"."""
    out = []
    for b in inputs:
        key = (b.request.claim_id, s["name"])
        o = img_outs.get(key)
        if (o is None or done.get(key) == b.request.request_hash or o.status != "ok"
                or o.request_hash != b.request.request_hash
                or o.temperature != s["temperature"] or o.seed != s["seed"]):
            continue
        out.append(o.model_copy(update={"table_condition": name, "reused_from": "IMG"}))
    return out


def _dedupe_requests(path: Path) -> None:
    from sciverx.schemas import VerifierRequest
    if path.exists():
        seen = {}
        for r in read_jsonl(path, VerifierRequest):
            seen[(r.claim_id, r.request_hash)] = r
        write_jsonl(path, list(seen.values()))


def summarize(claims: list[ClaimInput], frames: dict, trace: dict, samples: list[dict]) -> dict:
    errs: Counter = Counter()
    for t in trace.values():
        if not t["exec_ok"] and t["error"]:
            errs[t["error"].split(":")[0][:60]] += 1
    n = len(samples)
    return {"n_claims": len(claims), "n_with_frames": sum(bool(frames[c.claim_id]) for c in claims),
            "n_samples": n, "n_code": sum(t["code"] is not None for t in trace.values()),
            "n_exec_ok": sum(t["exec_ok"] for t in trace.values()),
            "n_nonempty": sum(t["exec_ok"] and bool(t["result"]) for t in trace.values()),
            "n_repair_tried": sum("attempt2" in t for t in trace.values()),
            "n_repaired": sum(bool(t.get("repaired")) for t in trace.values()),
            "n_with_loose_match": sum(t.get("n_loose", 0) > 0 for t in trace.values()),
            "n_loose_lookups": sum(t.get("n_loose", 0) for t in trace.values()),
            "errors": dict(errs.most_common(15))}
