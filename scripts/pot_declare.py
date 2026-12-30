"""PoT v2, bước 1: thử khai báo trên 50 claim. Tiêu chí và luật chấm: configs/experiments/pot_declare_50.yaml.

    python scripts/pot_declare.py lock                     # CPU: chọn 50 claim, khóa sha256 của prompt (rồi commit)
    python scripts/pot_declare.py run --set thu|50         # GPU: sinh khai báo → outputs/pot_declare/<set>/
    python scripts/pot_declare.py sheet --set 50           # CPU: phieu_cham.html, gửi hai người chấm độc lập
    python scripts/pot_declare.py score A.json B.json [C.json]   # có chỗ lệch: tạo phiếu cho người thứ ba, rồi ra kết quả

Phiếu không ghi nhãn đúng/sai của claim. Phiếu có hình của bài báo: chỉ gửi trong nhóm, không đưa lên repo công khai.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sciverx.config import load_config  # noqa: E402
from sciverx.data.loader import load_paper  # noqa: E402
from sciverx.evaluation.gold_access import load_gold  # noqa: E402
from sciverx.m1_prepare import work_dir  # noqa: E402
from sciverx.pot.declare import PROMPT_ID, declare_prompt, parse_declaration, resolve_cells  # noqa: E402
from sciverx.pot.stage import frames_for  # noqa: E402
from sciverx.schemas import ClaimInput, OracleEvidenceLocator  # noqa: E402
from sciverx.utils.claim_list import exclude_file_path, load_claim_list  # noqa: E402
from sciverx.utils.io import read_jsonl  # noqa: E402
from sciverx.verifier.build_inputs import BuiltInput, _caption  # noqa: E402
from sciverx.verifier.request_hash import make_request  # noqa: E402
from sciverx.verifier.run_vllm import preprocess_image, run_samples  # noqa: E402
from sciverx.verifier.stage import _tables_by_paper, append_jsonl, load_previous_outputs  # noqa: E402

CONFIG = ROOT / "configs" / "experiments" / "pot_declare_50.yaml"
CRITERIA = {"so": "Số và mức đúng như claim nói", "o": "Đúng ô, đúng thứ tự A rồi B", "loai": "Đúng loại so sánh",
            "du": "Đủ ý kiểm được, không thừa ý"}
KIND_VI = {"value": "A bằng số của claim", "difference": "A − B (hiệu tuyệt đối)", "percent_change": "% thay đổi từ B sang A",
           "ratio": "A gấp B bao nhiêu lần", "greater": "A lớn hơn B", "less": "A nhỏ hơn B", "equal": "A bằng B",
           "highest": "A cao nhất", "lowest": "A thấp nhất"}
BOUND_VI = {"exact": "đúng bằng", "about": "khoảng", "more_than": "hơn", "less_than": "dưới"}


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def at_root(p: str) -> Path:
    return p if (p := Path(p)).is_absolute() else ROOT / p


class Data:
    """Claim, vị trí bằng chứng và khung bảng. Nhãn chỉ được đọc ở `choose` và `score`."""

    def __init__(self, cfg: dict):
        self.cfg, self.root = cfg, cfg["paths"]["data_root"]
        self.gold = load_gold(work_dir(cfg) / "gold.jsonl")
        self.loc = {i: OracleEvidenceLocator.from_gold(g) for i, g in self.gold.items()}
        self.claims = {c.claim_id: c for c in read_jsonl(work_dir(cfg) / "claims_input.jsonl", ClaimInput)}
        self.tables = _tables_by_paper(cfg, "G1")

    def frames(self, cid: str) -> list[dict]:
        return frames_for(self.loc[cid], self.tables.get(self.claims[cid].paper_id, {}))

    def items(self, cid: str) -> list[dict]:
        return self.loc[cid].visual_items

    def prompt(self, cid: str) -> str:
        c = self.claims[cid]
        paper = load_paper(self.root, f"papers/{c.paper_id}.json")
        return declare_prompt(c.text, [_caption(paper, v["item_type"], v["item_id"]) for v in self.items(cid)], self.frames(cid))


def ids_of(cfg: dict, key: str) -> list[str]:
    return load_claim_list(at_root(cfg["declare"][key]), cfg["split"])


def usable(d: Data, cid: str) -> bool:
    """Claim chỉ có bảng và mọi bảng đều có bản máy đọc được."""
    return all(v["item_type"] == "table" for v in d.items(cid)) and len(d.frames(cid)) == len(d.items(cid))


def trial(d: Data) -> list[str]:
    """Claim để chỉnh prompt: các claim đã dùng trước đây, không bao giờ nằm trong 50 claim."""
    return [i for i in ids_of(d.cfg, "used_ids") if i in d.claims and usable(d, i)]


def choose(d: Data) -> tuple[list[str], int]:
    """Luật cố định: chỉ có bảng, mọi bảng máy đọc được, chưa dùng; 25 mỗi nhãn theo sha256(seed:claim_id)."""
    dc = d.cfg["declare"]
    bad = set(load_claim_list(exclude_file_path(d.cfg), d.cfg["split"])) | set(ids_of(d.cfg, "used_ids"))
    pool = [i for i in d.claims if i not in bad and usable(d, i)]
    pool.sort(key=lambda i: sha(f"{dc['seed']}:{i}"))
    out = []
    for label in (True, False):
        got = [i for i in pool if d.gold[i].label is label][:dc["per_label"]]
        if len(got) < dc["per_label"]:
            raise SystemExit("không đủ claim để chọn")
        out += got
    return sorted(out, key=lambda i: sha(f"{dc['seed']}:{i}")), len(pool)       # trộn nhãn


def lock(d: Data) -> dict:
    ids, pool = choose(d)
    rec = {"prompt_id": PROMPT_ID, "seed": d.cfg["declare"]["seed"], "pool": pool, "claim_ids": ids,
           "prompt_sha256": {i: sha(d.prompt(i)) for i in ids}}
    p = at_root(d.cfg["declare"]["lock"])
    old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    if old and old["claim_ids"] != ids:
        raise SystemExit("danh sách 50 claim khác bản đã khóa: không được đổi claim")
    p.write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(ids)} claim từ {pool} claim dùng được → {p}")
    return rec


def require_committed(cfg_path: Path, cfg: dict) -> str:
    files = [cfg_path, at_root(cfg["declare"]["lock"]), at_root(cfg["declare"]["used_ids"]), exclude_file_path(cfg),
             ROOT / "src/sciverx/pot/declare.py", ROOT / "src/sciverx/pot/table_frame.py", ROOT / "scripts/pot_declare.py"]
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)  # noqa: E731
    names = [str(at_root(str(f))) for f in files]
    if git("ls-files", "--error-unmatch", *names).returncode or git("diff", "--quiet", "HEAD", "--", *names).returncode:
        raise SystemExit("prompt, tiêu chí hoặc danh sách claim chưa commit: commit trước khi chạy 50 claim")
    return git("rev-parse", "HEAD").stdout.strip()


def grading_jpeg(path: str) -> bytes:
    """Ảnh cho người chấm: phần trong suốt đặt lên nền trắng (model nhận ảnh như IMG)."""
    from PIL import Image
    img = Image.open(path).convert("RGBA")
    white = Image.new("RGBA", img.size, "white")
    white.alpha_composite(img)
    white = white.convert("RGB")
    white.thumbnail((1800, 1800))
    buf = io.BytesIO()
    white.save(buf, "JPEG", quality=88)
    return buf.getvalue()


def run(d: Data, which: str, out: Path, commit: str, llm=None, load_image=preprocess_image) -> None:
    lk = json.loads(at_root(d.cfg["declare"]["lock"]).read_text(encoding="utf-8"))
    ids = lk["claim_ids"] if which == "50" else trial(d)
    inputs = []
    for i in ids:
        text, imgs = d.prompt(i), [str(Path(d.root) / v["image_path"]) for v in d.items(i)]
        if which == "50" and sha(text) != lk["prompt_sha256"][i]:
            raise SystemExit(f"{i}: prompt hoặc bảng khác bản đã khóa; không chạy")
        inputs.append(BuiltInput(make_request(i, PROMPT_ID, text, imgs), imgs))
    path = out / "outputs.jsonl"
    prev = load_previous_outputs(path)
    want = {b.request.claim_id: b.request.request_hash for b in inputs}
    if which == "50" and any(o.request_hash != want.get(o.claim_id) for o in prev.values()):
        raise SystemExit(f"{path} có kết quả của prompt khác: 50 claim chỉ được chạy một lần")
    (out / "images").mkdir(parents=True, exist_ok=True)
    for b in inputs:
        for n, p in enumerate(b.images, 1):
            (out / "images" / f"{b.request.claim_id}_{n}.jpg").write_bytes(grading_jpeg(p))
    v = d.cfg["verifier"]
    if llm is None:  # pragma: no cover - GPU
        from sciverx.verifier.run_vllm import VllmClient
        llm = VllmClient(v["model"], v.get("max_model_len", 32768), v.get("limit_mm_per_prompt"), revision=v.get("revision"),
                         engine=v.get("engine"), patches=v.get("patches"))
    t = time.monotonic()
    run_samples(llm, inputs, [{"name": "t0", "temperature": 0.0, "seed": 0}], d.cfg["declare"]["max_tokens"],
                run_id=f"pot_declare_{which}", system="P0", setting="S-oracle", table_condition="IMG", load_image=load_image,
                done={k: o.request_hash for k, o in prev.items() if o.status != "error"}, chunk_size=v.get("chunk_size", 64),
                on_chunk=lambda ch: append_jsonl(path, ch))
    (out / "run.json").write_text(json.dumps({"set": which, "commit": commit, "prompt_id": PROMPT_ID, "model": v["model"],
        "runtime": getattr(llm, "runtime", {}), "seconds": round(time.monotonic() - t, 1)}, ensure_ascii=False, indent=1,
        default=str), encoding="utf-8")
    recs = declared(d, out, ids)
    bad = Counter(r["error"].split(":")[0] if not r["error"].startswith("ý") else r["error"].split(": ", 1)[1].split(" / ")[0][:40]
                  for r in recs.values() if r["error"])
    print(f"{len(ids)} claim, đọc được và tra được mọi ô: {sum(not r['error'] for r in recs.values())} → {out}")
    for k, n in bad.most_common():
        print(f"  hỏng {n}: {k}")


def declared(d: Data, out: Path, ids: list[str]) -> dict[str, dict]:
    outs = {o.claim_id: o for o in load_previous_outputs(out / "outputs.jsonl").values()}
    if missing := [i for i in ids if i not in outs or outs[i].status == "error"]:
        raise SystemExit(f"thiếu câu trả lời của {len(missing)} claim, ví dụ {missing[0]}: chạy lại lệnh run")
    recs = {}
    for i in ids:
        o = outs[i]
        dec, err = (None, "câu trả lời bị cắt") if o.finish_reason == "length" else parse_declaration(o.response)
        if dec:
            err = resolve_cells(dec, d.frames(i))
        recs[i] = {"declaration": dec, "error": err, "response": o.response}
    return recs


PAGE = """<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title><style>
*{box-sizing:border-box}body{font:16px/1.5 system-ui,sans-serif;margin:0;color:#1c1c1c;background:#f6f6f4}main{max-width:1240px;margin:0 auto;padding:16px}h1{font-size:26px}h2{font-size:20px;margin:0 0 6px}
#bar{position:sticky;top:0;z-index:2;background:#fff;border-bottom:1px solid #ccc;padding:8px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}input,button{font:inherit;border:1px solid #888;border-radius:6px;padding:5px 10px;background:#fff}button{cursor:pointer}button.main{background:#1f4e8c;color:#fff;border-color:#1f4e8c}
section{background:#fff;border:1px solid #ddd;border-radius:8px;padding:16px;margin:16px 0;scroll-margin-top:70px}section.done{border-left:6px solid #2e7d4f}.claim{font-size:18px;overflow-wrap:anywhere}.cap{color:#444}.fig,.t{overflow:auto;max-height:520px;border:1px solid #ccc;margin:8px 0}.fig img{display:block;max-width:100%;margin:auto;cursor:zoom-in}.fig.big img{max-width:none;cursor:zoom-out}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:6px 8px;text-align:left;vertical-align:top}th{background:#eef2f7}.q{display:flex;gap:16px;flex-wrap:wrap;margin:6px 0}.q b{min-width:270px;font-weight:600}.note{width:100%;margin-top:6px}.diff{color:#a11}.err{color:#a11}</style>
<div id="bar"><label>Tên bạn <input id="who" autocomplete="off"></label><span id="n" role="status"></span><button id="next">Tới claim chưa chấm</button><button id="save" class="main">Tải file</button><span id="msg" class="err" role="alert"></span></div>
<main><h1>__TITLE__</h1><section><h2>Cách chấm</h2><ol><li>Bạn chấm <b>lời khai của Qwen</b>, không chấm claim đúng hay sai. Claim có thể sai: số trong claim khác số trong bảng <b>không phải lỗi</b>.</li>
<li><b>Số và mức:</b> con số và “khoảng, hơn, dưới” chép đúng như claim nói.</li><li><b>Ô:</b> mọi ô đúng là ô claim nói tới, A trước rồi B. “Cao nhất, thấp nhất” so đúng phạm vi.</li>
<li><b>Loại so sánh:</b> “tăng 3 điểm” là hiệu tuyệt đối, “tăng 3%” thường là phần trăm tương đối; đọc theo ý của claim.</li><li><b>Đủ ý:</b> không sót ý nào bảng kiểm được, không thêm ý claim không nói. Mục “Qwen nói không kiểm được” chỉ đúng khi bạn cũng thấy bảng không kiểm được.</li>
<li>Phân vân thì chọn “Sai” và ghi lý do. Không trao đổi với người chấm kia trước khi nộp.</li></ol><p>Tự lưu trong trình duyệt này. Xong bấm <b>Tải file</b> và gửi file đó lại.</p></section><div id="list"></div></main>
<script type="application/json" id="data">__DATA__</script><script>
const D=JSON.parse(document.getElementById("data").textContent),K="khai-"+D.sheet,$=s=>document.querySelector(s);let st={who:"",items:{}};try{st=Object.assign(st,JSON.parse(localStorage.getItem(K)||"{}"))}catch(e){}
const el=(t,p={},...c)=>{const e=Object.assign(document.createElement(t),p);e.append(...c);return e},done=i=>i.ask.every(q=>st.items[i.id][q]!==undefined);
function keep(){try{localStorage.setItem(K,JSON.stringify(st))}catch(e){$("#msg").textContent="Không tự lưu được: đừng đóng trang trước khi tải file."}$("#n").textContent="Xong "+D.items.filter(done).length+"/"+D.items.length;D.items.forEach(i=>$("#c"+i.id).classList.toggle("done",done(i)))}
D.items.forEach(i=>{const s=st.items[i.id]=st.items[i.id]||{},box=el("section",{id:"c"+i.id},el("h2",{textContent:"Claim "+i.id}),el("p",{className:"claim",textContent:i.claim}));
 i.images.forEach((m,n)=>{const f=el("div",{className:"fig",title:"Bấm để phóng to"},el("img",{alt:"Bảng T"+(n+1),src:"data:image/jpeg;base64,"+m.jpg}));f.onclick=()=>f.classList.toggle("big");box.append(el("p",{className:"cap",textContent:"T"+(n+1)+": "+m.caption}),f)});
 const tb=el("table",{},el("tr",{},...["Phần của claim","Loại so sánh","Số của claim","Ô đã khai (hàng / cột = số trong bảng)"].map(t=>el("th",{textContent:t}))));
 i.checks.forEach(c=>tb.append(el("tr",{},el("td",{textContent:c.part}),el("td",{textContent:c.kind}),el("td",{textContent:c.claimed}),el("td",{},...c.cells.map(x=>el("div",{},el("span",{textContent:x.text}),el("span",{className:"diff",textContent:x.diff})))))));
 if(i.checks.length)box.append(el("div",{className:"t"},tb));box.append(el("p",{},el("b",{textContent:"Qwen nói không kiểm được: "}),i.skipped.length?i.skipped.join("; "):"(không có)"));
 i.ask.forEach(q=>{const r=v=>{const x=el("input",{type:"radio",name:i.id+q,checked:s[q]===v});x.onchange=()=>{s[q]=v;keep()};return el("label",{},x,v?" Đúng":" Sai")};box.append(el("div",{className:"q",role:"group",ariaLabel:D.criteria[q]},el("b",{textContent:D.criteria[q]}),r(true),r(false)))});
 const nt=el("input",{className:"note",placeholder:"Ghi chú (không bắt buộc)",value:s.note||"",ariaLabel:"Ghi chú claim "+i.id});nt.oninput=()=>{s.note=nt.value;keep()};box.append(nt);$("#list").append(box)});
$("#who").value=st.who;$("#who").oninput=e=>{st.who=e.target.value;keep()};const go=()=>{const i=D.items.find(i=>!done(i));if(i)$("#c"+i.id).scrollIntoView();return i};
$("#next").onclick=()=>{$("#msg").textContent=go()?"":"Đã chấm hết."};
$("#save").onclick=()=>{const w=st.who.trim();if(!w){$("#msg").textContent="Ghi tên bạn trước.";$("#who").focus();return}const i=go();if(i){$("#msg").textContent="Claim "+i.id+" chưa chấm đủ.";return}
 const a=el("a",{href:URL.createObjectURL(new Blob([JSON.stringify({sheet:D.sheet,who:w,items:st.items},null,1)],{type:"application/json"}))});a.download=D.file+"_"+w.normalize("NFD").replace(/[\\u0300-\\u036f]/g,"").replace(/[đĐ]/g,"d").toLowerCase().replace(/[^a-z0-9]+/g,"-")+".json";a.click();$("#msg").textContent="Đã tải "+a.download};
keep();</script></html>"""


def show_cell(x: dict, tag: str) -> dict:
    f = x["found"]
    diff = ""
    if x["value"] is not None and str(x["value"]).rstrip("0").rstrip(".") not in f["value"].replace(",", ""):
        diff = f"  (Qwen đọc trên ảnh: {x['value']:g})"
    return {"text": f"{tag}: {x['table']}, {f['row']} / {f['col']} = {f['value']}", "diff": diff}


def sheet_id(ids: list[str], recs: dict, tie: bool) -> str:
    return sha(json.dumps([tie, [[i, recs[i]["response"]] for i in ids]], ensure_ascii=False))[:16]


def asked(rec: dict) -> list[str]:
    return list(CRITERIA) if rec["declaration"]["checks"] else ["du"]       # không khai ý nào: chỉ hỏi "đủ ý"


def sheet(d: Data, out: Path, ids: list[str], recs: dict, tie: bool = False) -> Path:
    items = []
    for i in ids:
        dec, c = recs[i]["declaration"], d.claims[i]
        paper = load_paper(d.root, f"papers/{c.paper_id}.json")
        items.append({"id": i.split("-")[1], "claim": c.text, "ask": asked(recs[i]), "skipped": dec["cannot_check"],
                      "images": [{"caption": _caption(paper, v["item_type"], v["item_id"]),
                                  "jpg": base64.b64encode((out / "images" / f"{i}_{n}.jpg").read_bytes()).decode()}
                                 for n, v in enumerate(d.items(i), 1)],
                      "checks": [{"part": k["part"], "kind": KIND_VI[k["kind"]] + (
                                      {"column": " trong cả cột", "row": " trong cả hàng"}[k["among"]] if k["among"] else
                                      " trong các ô liệt kê" if k["kind"] in ("highest", "lowest") else ""),
                                  "claimed": f"{BOUND_VI[k['bound']]} {k['claimed']:g}" if k["claimed"] is not None else "(không có)",
                                  "cells": [show_cell(x, "A" if n == 0 else "B" if len(k["cells"]) == 2 else f"ô {n + 1}")
                                            for n, x in enumerate(k["cells"])]} for k in dec["checks"]]})
    title = "Người thứ ba: các claim hai người chấm lệch" if tie else "Chấm lời khai của Qwen"
    data = json.dumps({"sheet": sheet_id(ids, recs, tie), "file": "phan_xu" if tie else "cham", "criteria": CRITERIA,
                       "items": items}, ensure_ascii=False).replace("<", "\\u003c")
    p = out / ("phieu_phan_xu.html" if tie else "phieu_cham.html")
    p.write_text(PAGE.replace("__TITLE__", html.escape(title)).replace("__DATA__", data), encoding="utf-8")
    print(f"{len(ids)} claim cần chấm → {p}")
    return p


def grades(path: Path, ids: list[str], recs: dict, tie: bool) -> tuple[str, dict]:
    g = json.loads(path.read_text(encoding="utf-8"))
    items = {f"validation-{k}": v for k, v in g["items"].items()}
    if g["sheet"] != sheet_id(ids, recs, tie) or set(items) != set(ids) or not str(g.get("who", "")).strip():
        raise SystemExit(f"{path}: không khớp phiếu hiện tại")
    for i in ids:
        if any(not isinstance(items[i].get(q), bool) for q in asked(recs[i])):
            raise SystemExit(f"{path}: {i} chưa chấm đủ")
    return g["who"].strip().casefold(), items


def score(d: Data, out: Path, ids: list[str], paths: list[Path]) -> dict | None:
    recs = declared(d, out, ids)
    need = [i for i in ids if not recs[i]["error"]]
    if len(paths) not in (2, 3):
        raise SystemExit("cần file của hai người chấm (và của người thứ ba nếu có chỗ lệch)")
    (wa, a), (wb, b) = (grades(p, need, recs, False) for p in paths[:2])
    ok = lambda g, i: all(g[i][q] for q in asked(recs[i]))  # noqa: E731
    split = [i for i in need if ok(a, i) != ok(b, i)]
    who, final = [wa, wb], {i: a[i] for i in need}
    if split:
        if len(paths) == 2:
            print(f"hai người lệch ở {len(split)}/{len(need)} claim: cần người thứ ba")
            sheet(d, out, split, recs, tie=True)
            return None
        wc, c = grades(paths[2], split, recs, True)
        who.append(wc)
        final.update({i: c[i] for i in split})
    if len(set(who)) != len(who):
        raise SystemExit("mỗi file phải của một người khác nhau")
    dc = d.cfg["declare"]
    right = [i for i in need if ok(final, i)]
    by = {name: (sum(d.gold[i].label is lab for i in right), sum(d.gold[i].label is lab for i in ids))
          for name, lab in (("Entailed", True), ("Refuted", False))}
    exact = sum(all(x["found"]["match"] == "exact" for k in recs[i]["declaration"]["checks"] for x in k["cells"]) for i in right)
    res = {"correct": len(right), "n": len(ids), "by_label": by, "auto_fail": {i: recs[i]["error"] for i in ids if recs[i]["error"]},
           "wrong_on": dict(Counter(q for i in need if i not in right for q in asked(recs[i]) if not final[i][q])),
           "graders_agree": [len(need) - len(split), len(need)], "correct_exact_labels": exact, "correct_ids": right,
           "passed": len(right) >= dc["min_correct"] and by["Entailed"][0] >= dc["min_correct_entailed"]}
    (out / "ket_qua.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"khai báo đúng {len(right)}/{len(ids)} (ngưỡng {dc['min_correct']}) | claim đúng {by['Entailed'][0]}/{by['Entailed'][1]} "
          f"(ngưỡng {dc['min_correct_entailed']}) | claim sai {by['Refuted'][0]}/{by['Refuted'][1]}\n"
          f"tự động tính sai {len(res['auto_fail'])} | người chấm bắt lỗi {res['wrong_on']} | hai người đồng ý "
          f"{len(need) - len(split)}/{len(need)} | khai đúng và nhãn ô khớp chính xác {exact}\n"
          f"KẾT LUẬN: {'ĐẠT' if res['passed'] else 'KHÔNG ĐẠT'}")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PoT v2 bước 1: thử khai báo trên 50 claim")
    ap.add_argument("cmd", choices=["lock", "run", "sheet", "score"])
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--set", dest="which", choices=["thu", "50"], default="50")
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--data-root", help="thay paths.data_root")
    ap.add_argument("--work", help="thay paths.work (vd data/processed_tables)")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "pot_declare")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    cfg["paths"].update({k: v for k, v in (("data_root", a.data_root), ("work", a.work)) if v})
    commit = require_committed(a.config, cfg) if a.cmd == "run" and a.which == "50" else ""
    d, out = Data(cfg), a.out / a.which
    if a.cmd == "lock":
        lock(d)
        return 0
    if a.cmd == "run":
        run(d, a.which, out, commit)
        return 0
    ids = json.loads(at_root(cfg["declare"]["lock"]).read_text(encoding="utf-8"))["claim_ids"] if a.which == "50" \
        else trial(d)
    if a.cmd == "sheet":
        recs = declared(d, out, ids)
        print(f"tự động tính sai: {sum(bool(r['error']) for r in recs.values())}")
        sheet(d, out, [i for i in ids if not recs[i]["error"]], recs)
    else:
        score(d, out, ids, a.files)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
