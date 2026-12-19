"""Trang HTML để kiểm tay H2: bảng dạng chữ (G1) có khớp ảnh bảng không.

Mỗi bảng bằng chứng của các claim trong `claims_input.jsonl` là một khối: ảnh bảng
(thứ model nhìn ở bản gốc), bảng chữ G1 đúng như model nhận ở điều kiện G1
(`linearize_table`), các claim dùng bảng đó, và kết quả kiểm tự động:

- `missing`, `status=...`, `empty`, `no_header`: như `text_table_issues`;
- so số: các con số trong `table_html` của dataset (nguồn của G0) với các con số
  trong bảng chữ G1. Số có ở `table_html` mà mất ở G1 thường là lỗi tách ô; số
  thừa ở G1 thường là do chuẩn hóa. Không thay được việc nhìn ảnh;
- gợi ý bảng nhiều phần: caption hoặc table_html có "(a)", "(b)" hoặc nhiều thẻ <table>.

Người kiểm chọn "Đạt" hoặc "Loại" cho từng bảng, kèm lý do. Nút "Tải danh sách loại"
xuất đúng định dạng `eval.exclude_claims_file`: một claim bị loại khi có ít nhất một
bảng bằng chứng bị chọn "Loại". Nút "Tải CSV" xuất toàn bộ kết quả kiểm để lưu lại.

Trang không chứa nhãn của claim: người kiểm chỉ xét bảng, không xét claim đúng hay sai.
"""

from __future__ import annotations

import argparse
import base64
import csv
import datetime as dt
import html
import json
import re
from collections import Counter
from pathlib import Path

from sciverx.config import load_config
from sciverx.data.loader import load_paper
from sciverx.evaluation.error_review import sanitize_table_html
from sciverx.evaluation.gold_access import load_gold
from sciverx.m1_prepare import tables_path, work_dir
from sciverx.schemas import ClaimInput, GoldInfo, TableRecord
from sciverx.tables.linearize import TEXT_LABEL, linearize_table
from sciverx.tables.numeric import numbers_in_text
from sciverx.utils.hashing import sha256_file
from sciverx.utils.io import read_jsonl
from sciverx.utils.manifest import git_commit

REASONS: dict[str, str] = {
    "bang_rong": "Bảng chữ rỗng hoặc thiếu",
    "sai_bang": "Bảng chữ là bảng khác",
    "bang_con": "Chỉ có một phần của bảng nhiều phần (a), (b)",
    "thieu_hang_cot": "Thiếu hàng hoặc cột",
    "so_sai": "Số sai so với ảnh (dấu, thập phân, ±)",
    "tieu_de_sai": "Tiêu đề sai chỗ, số bị gán nhầm cột",
    "mat_dinh_dang": "Mất in đậm/gạch chân mà claim cần",
    "khac": "Khác (ghi trong ghi chú)",
}
EMPTY_TEXT = "[EMPTY TABLE - extraction failed]"

_TAG = re.compile(r"<[^>]+>")
_CAPTION = re.compile(r"<figcaption\b.*?</figcaption\s*>", re.I | re.S)
_UNICODE_MINUS = re.compile(r"[−‒–—](?=\d)")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_MULTI_PART = re.compile(r"\((?:a|b|c|i|ii)\)", re.I)


def _canon_numbers(text: str) -> Counter:
    text = _THOUSANDS.sub("", _UNICODE_MINUS.sub("-", html.unescape(text)))
    return Counter(numbers_in_text(text))


def html_numbers(table_html: str) -> Counter:
    """Số trong phần thân bảng của table_html (bỏ caption)."""
    return _canon_numbers(_TAG.sub(" ", _CAPTION.sub(" ", table_html)))


def g1_text(rec: TableRecord | None, caption: str) -> str:
    """Bảng chữ đúng như build_oracle đưa cho model ở điều kiện G1."""
    if rec is None:
        return f"{caption}\n{EMPTY_TEXT}"
    if not rec.cells:
        return f"{rec.caption or caption}\n{EMPTY_TEXT}"
    return linearize_table(rec)


def number_diff(table_html: str, rec: TableRecord | None) -> dict:
    src = html_numbers(table_html)
    got = _canon_numbers(linearize_table(rec, with_caption=False)) if rec is not None and rec.cells else Counter()
    lost, extra = src - got, got - src
    return {"n_html": sum(src.values()), "n_g1": sum(got.values()),
            "lost": sorted(lost.elements(), key=_num_key), "extra": sorted(extra.elements(), key=_num_key)}


def _num_key(s: str) -> tuple:
    try:
        return (0, float(s), s)
    except ValueError:
        return (1, 0.0, s)


def auto_issues(rec: TableRecord | None, diff: dict, caption: str, table_html: str) -> list[str]:
    out = []
    if rec is None:
        return ["missing"]
    if rec.status != "ok":
        out.append(f"status={rec.status}")
    if not rec.cells:
        out.append("empty")
    elif rec.n_header_rows == 0:
        out.append("no_header")
    if diff["lost"]:
        out.append(f"lost_numbers={len(diff['lost'])}")
    if _MULTI_PART.search(caption) or table_html.lower().count("<table") > 1:
        out.append("multi_part?")
    return out


def _claim_ids_from_errors(path: str | Path | None, split: str) -> set[str]:
    if not path:
        return set()
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {f"{split}-{int(r['idx'])}" for r in csv.DictReader(f)}


def _image_src(path: Path, embed: bool) -> str:
    if not path.exists():
        return ""
    if embed:
        return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
    return path.resolve().as_uri()


def build_items(golds: dict[str, GoldInfo], claims: list[ClaimInput], records: list[TableRecord],
                data_root: str | Path, condition: str = "G1", priority_claims: set[str] | None = None,
                embed_images: bool = True) -> list[dict]:
    """Một mục cho mỗi bảng bằng chứng (paper_id, table_id), gom các claim dùng bảng đó."""
    priority_claims = priority_claims or set()
    by_key = {(r.paper_id, r.table_id): r for r in records}
    claim_of = {c.claim_id: c for c in claims}
    items: dict[tuple[str, str], dict] = {}
    for cid in sorted(golds, key=_claim_sort_key):
        if cid not in claim_of:
            continue
        c = claim_of[cid]
        for v in golds[cid].visual_items:
            if v["item_type"] != "table":
                continue
            key = (c.paper_id, str(v["item_id"]))
            if key not in items:
                paper = load_paper(data_root, f"papers/{c.paper_id}.json")
                t = paper.get("tables", {}).get(key[1], {})
                caption, raw_html = t.get("capture", ""), t.get("table_html", "")
                rec = by_key.get(key)
                diff = number_diff(raw_html, rec)
                img = Path(data_root) / v["image_path"]
                items[key] = {
                    "key": f"{key[0]}::{key[1]}", "paper_id": key[0], "table_id": key[1],
                    "caption": caption, "condition": condition,
                    "text": g1_text(rec, caption), "table_html": sanitize_table_html(raw_html),
                    "image_src": _image_src(img, embed_images), "image_path": str(img),
                    "issues": auto_issues(rec, diff, caption, raw_html), "diff": diff, "claims": []}
            items[key]["claims"].append({"claim_id": cid, "text": c.text,
                                         "priority": cid in priority_claims})
    out = list(items.values())
    for it in out:
        it["priority"] = any(c["priority"] for c in it["claims"])
        it["certain_exclude"] = any(i in ("missing", "empty") for i in it["issues"])
    return sorted(out, key=lambda it: (not it["certain_exclude"], not it["issues"], not it["priority"],
                                       it["paper_id"], _num_key(it["table_id"])))


def _claim_sort_key(cid: str) -> tuple:
    head, _, tail = cid.rpartition("-")
    return (head, int(tail)) if tail.isdigit() else (cid, 0)


_NUM_HL = re.compile(r"(?<![\w.])[-+]?\d+(?:[.,]\d+)*%?")


def _highlight(text: str, numbers: set[str]) -> str:
    """Escape rồi tô các số có trong `numbers` (số của claim) để dễ dò."""
    def rep(m: re.Match) -> str:
        s = m.group(0)
        canon = numbers_in_text(s.replace(",", ""))
        return f"<mark>{s}</mark>" if canon and canon[0] in numbers else s
    return _NUM_HL.sub(rep, html.escape(text))


def _card(it: dict) -> str:
    esc = html.escape
    claim_nums = {n for c in it["claims"] for n in _canon_numbers(c["text"])}
    img = (f'<img src="{esc(it["image_src"])}" alt="ảnh bảng {esc(it["table_id"])}" loading="lazy">'
           if it["image_src"] else f'<p class="warn">Không tìm thấy ảnh: {esc(it["image_path"])}</p>')
    issues = " ".join(f'<span class="tag{" bad" if i in ("missing", "empty") else ""}">{esc(i)}</span>'
                      for i in it["issues"]) or '<span class="tag ok">không có cảnh báo</span>'
    d = it["diff"]
    diff = (f'<p class="meta">Số trong table_html: {d["n_html"]} · trong G1: {d["n_g1"]}'
            + (f' · <b class="warn">mất ở G1:</b> {esc(", ".join(d["lost"][:40]))}' if d["lost"] else "")
            + (f' · thừa ở G1: {esc(", ".join(d["extra"][:40]))}' if d["extra"] else "") + "</p>")
    claims = "".join(f'<li{" class=prio" if c["priority"] else ""}><code>{esc(c["claim_id"])}</code> '
                     f'{_highlight(c["text"], claim_nums)}</li>' for c in it["claims"])
    reasons = "".join(f'<option value="{k}">{esc(v)}</option>' for k, v in REASONS.items())
    claim_ids = " ".join(c["claim_id"] for c in it["claims"])
    flags = (' <span class="tag prio">bản gốc làm sai</span>' if it["priority"] else "")
    return f"""
<section class="card" data-key="{esc(it['key'])}" data-claims="{esc(claim_ids)}"
  data-default="{'exclude' if it['certain_exclude'] else ''}"
  data-default-reason="{'bang_rong' if it['certain_exclude'] else ''}"
  data-auto="{esc('; '.join(it['issues']))}">
  <h3>{esc(it['paper_id'])} · bảng {esc(it['table_id'])} · {len(it['claims'])} claim{flags}</h3>
  <p>{issues}</p>{diff}
  <p class="cap">{esc(it['caption'])}</p>
  <div class="pair">
    <div class="col"><h4>Ảnh bảng (bản gốc nhìn thấy)</h4>{img}</div>
    <div class="col"><h4>Bảng chữ {esc(it['condition'])} (model nhận ở điều kiện {esc(it['condition'])})</h4>
      <pre class="g1">{_highlight(it['text'], claim_nums)}</pre></div>
  </div>
  <details><summary>table_html của dataset (nguồn của bảng chữ)</summary><div class="gold">{it['table_html']}</div></details>
  <details><summary>Claim dùng bảng này (số của claim được tô vàng trong bảng chữ)</summary><ul>{claims}</ul></details>
  <div class="form">
    <label>Kết luận <select name="verdict"><option value=""></option><option value="ok">Đạt</option>
      <option value="exclude">Loại</option><option value="unsure">Chưa chắc</option></select></label>
    <label>Lý do <select name="reason"><option value=""></option>{reasons}</select></label>
    <label class="wide">Ghi chú <input name="note" type="text"></label>
  </div>
</section>"""


_STYLE = """
body{font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1400px;padding:16px;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:8px 0;z-index:1;
  display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.card{border:1px solid #ccc;border-radius:8px;padding:12px 16px;margin:16px 0}
.card.done{border-color:#2a7;background:#f6fffa}.card.excl{border-color:#c33;background:#fff6f6}
.card.unsure{border-color:#d90;background:#fffbea}
.hide-done .card.done,.hide-done .card.excl{display:none}
.meta,.cap{color:#555;font-size:13px}
.pair{display:flex;flex-wrap:wrap;gap:12px}.col{flex:1 1 560px;min-width:0}
.col img{max-width:100%;border:1px solid #ddd}
pre.g1{white-space:pre-wrap;font-size:13px;background:#fafafa;padding:8px;border-radius:6px;margin:0;
  max-height:640px;overflow:auto}
.gold{overflow-x:auto;font-size:13px}.gold table{border-collapse:collapse}
.gold td,.gold th{border:1px solid #ccc;padding:2px 6px}
.tag{display:inline-block;border:1px solid #c80;color:#a60;border-radius:10px;padding:0 8px;font-size:12px;margin-right:4px}
.tag.bad{border-color:#c33;color:#c33}.tag.ok{border-color:#2a7;color:#2a7}.tag.prio{border-color:#36c;color:#36c}
li.prio code{color:#36c}
mark{background:#ffe58a}.warn{color:#c00}
.form{display:flex;flex-wrap:wrap;gap:12px;margin-top:8px}.form .wide{flex:1 1 100%}.form input{width:100%}
"""

_SCRIPT = """
const KEY='table_review:'+document.title;
const cards=[...document.querySelectorAll('.card')];
let store=null;try{localStorage.getItem(KEY);store=localStorage;}catch(e){}
const saved=JSON.parse((store&&store.getItem(KEY))||'{}');
const F=['verdict','reason','note'];
function rowOf(c){const g=n=>c.querySelector('[name='+n+']').value;return {verdict:g('verdict'),reason:g('reason'),note:g('note')};}
function refresh(){let n=0,x=0;for(const c of cards){const r=rowOf(c);
  c.classList.toggle('done',r.verdict==='ok');c.classList.toggle('excl',r.verdict==='exclude');
  c.classList.toggle('unsure',r.verdict==='unsure');if(r.verdict&&r.verdict!=='unsure')n++;if(r.verdict==='exclude')x++;}
  document.getElementById('progress').textContent=n+'/'+cards.length+' bảng đã kết luận · '+x+' bảng loại · '+
    excluded().size+' claim loại'+(store?'':' (trình duyệt không cho tự lưu: nhớ tải file trước khi đóng trang)');}
for(const c of cards){const s=saved[c.dataset.key]||{verdict:c.dataset.default,reason:c.dataset.defaultReason,note:''};
  for(const k of F){const el=c.querySelector('[name='+k+']');if(s[k])el.value=s[k];
    el.addEventListener('change',()=>{saved[c.dataset.key]=rowOf(c);if(store)store.setItem(KEY,JSON.stringify(saved));refresh();});}}
function excluded(){const m=new Map();for(const c of cards){const r=rowOf(c);if(r.verdict!=='exclude')continue;
  const why='H2: '+c.dataset.key+': '+(r.reason||'?')+(r.note?' ('+r.note.replace(/[\\r\\n#]+/g,' ')+')':'');
  for(const cid of c.dataset.claims.split(' ')){if(!m.has(cid))m.set(cid,[]);m.get(cid).push(why);}}return m;}
refresh();
function save(name,text,type){const blob=new Blob([text],{type});const a=document.createElement('a');
  a.href=URL.createObjectURL(blob);a.download=name;a.click();}
document.getElementById('hide').onchange=e=>document.body.classList.toggle('hide-done',e.target.checked);
document.getElementById('export-list').onclick=()=>{
  const left=cards.filter(c=>{const v=rowOf(c).verdict;return !v||v==='unsure';}).length;
  if(left&&!confirm('Còn '+left+' bảng chưa kết luận. Vẫn tải danh sách loại?'))return;
  const m=excluded();const ids=[...m.keys()].sort((a,b)=>{const p=s=>[s.replace(/-\\d+$/,''),+s.split('-').pop()];
    const x=p(a),y=p(b);return x[0]<y[0]?-1:x[0]>y[0]?1:x[1]-y[1];});
  const lines=['# Claim loại khỏi phân tích chính ('+document.body.dataset.cond+'), kiểm tay H2: '+ids.length+'/'+
    document.body.dataset.nclaims+' claim; '+cards.length+' bảng bằng chứng, '+left+' bảng chưa kết luận.',
    '# Mỗi claim: bảng bị loại và lý do. Sinh từ trang kiểm tay H2; sửa tay thì ghi lý do sau dấu #.']
    .concat(ids.map(id=>id+'  # '+m.get(id).join('; ')));
  save(document.body.dataset.out,lines.join('\\n')+'\\n','text/plain');};
function q(v){return '"'+String(v).replace(/"/g,'""')+'"';}
document.getElementById('export-csv').onclick=()=>{
  const head=['paper_id','table_id','claims','auto_issues','verdict','reason','note'];
  const lines=[head.join(',')].concat(cards.map(c=>{const r=rowOf(c);const [p,t]=c.dataset.key.split('::');
    return [p,t,c.dataset.claims,c.dataset.auto,r.verdict,r.reason,r.note].map(q).join(',');}));
  save('h2_table_review.csv','\\ufeff'+lines.join('\\n'),'text/csv');};
"""


def render_html(items: list[dict], title: str, condition: str, n_claims: int, out_name: str) -> str:
    esc = html.escape
    n_auto = sum(bool(it["issues"]) for it in items)
    n_prio = sum(it["priority"] for it in items)
    legend = "".join(f"<li><b>{k}</b>: {esc(v)}</li>" for k, v in REASONS.items())
    return (f"<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'><title>{esc(title)}</title>"
            f"<style>{_STYLE}</style></head>"
            f"<body data-cond='{esc(condition)}' data-nclaims='{n_claims}' data-out='{esc(out_name)}'>"
            f"<header><b>{esc(title)}</b> · <span id='progress'></span>"
            f"<label><input type='checkbox' id='hide'> Ẩn bảng đã kết luận</label>"
            f"<button id='export-list'>Tải danh sách loại (.txt)</button>"
            f"<button id='export-csv'>Tải CSV kết quả kiểm</button></header>"
            f"<p>{len(items)} bảng bằng chứng của {n_claims} claim. Thứ tự: bảng chắc chắn loại (rỗng, thiếu), "
            f"bảng có cảnh báo tự động ({n_auto}), bảng của claim bản gốc làm sai ({n_prio}), rồi các bảng còn lại.</p>"
            f"<details><summary>Cách kiểm</summary><ol>"
            f"<li>So bảng chữ bên phải với ảnh bên trái: đúng bảng, đủ hàng và cột, số khớp, tiêu đề đúng chỗ.</li>"
            f"<li>Cảnh báo <code>lost_numbers</code>: số có trong table_html mà mất ở bảng chữ; xem kỹ.</li>"
            f"<li>Cảnh báo <code>multi_part?</code>: bảng có thể gồm nhiều phần; kiểm bảng chữ có đủ các phần không.</li>"
            f"<li>Chỉ xét bảng chữ có dùng được không. Không xét claim đúng hay sai.</li>"
            f"<li>Bảng rỗng hoặc thiếu đã được chọn sẵn \"Loại\".</li>"
            f"<li>Kết quả tự lưu trong trình duyệt. Xong thì bấm \"Tải danh sách loại\" và \"Tải CSV\".</li>"
            f"</ol><p>Lý do:</p><ul>{legend}</ul></details>"
            f"{''.join(_card(it) for it in items)}<script>{_SCRIPT}</script></body></html>")


def _md(s: str) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def render_log(items: list[dict], meta: dict) -> str:
    """Log Markdown lúc tạo trang: nguồn dữ liệu (để đối chiếu với lượt prep), thống kê
    cảnh báo, và từng bảng với kết quả so số table_html ↔ bảng chữ."""
    kinds: Counter = Counter()
    for it in items:
        kinds.update(i.split("=")[0] for i in it["issues"])
    n_claims_flagged = len({c["claim_id"] for it in items if it["issues"] for c in it["claims"]})
    lines = [f"# Log tạo trang kiểm tay H2 ({meta['condition']})", "",
             "## Nguồn", "", "| Mục | Giá trị |", "| --- | --- |"]
    lines += [f"| {k} | `{_md(v)}` |" for k, v in meta["sources"].items()]
    lines += ["", "## Tổng", "", "| Mục | Số |", "| --- | --- |",
              f"| Claim (gold.jsonl) | {meta['n_claims']} |",
              f"| Bảng bằng chứng | {len(items)} |",
              f"| Bảng có cảnh báo tự động | {sum(bool(it['issues']) for it in items)} |",
              f"| Claim dùng ít nhất một bảng có cảnh báo | {n_claims_flagged} |",
              f"| Bảng chọn sẵn \"Loại\" (missing, empty) | {sum(it['certain_exclude'] for it in items)} |",
              f"| Bảng của claim bản gốc làm sai | {sum(it['priority'] for it in items)} |",
              f"| Bảng không tìm thấy ảnh | {sum(not it['image_src'] for it in items)} |",
              f"| Số trong table_html / trong bảng chữ (tổng) | {sum(it['diff']['n_html'] for it in items)} / "
              f"{sum(it['diff']['n_g1'] for it in items)} |"]
    lines += [f"| Cảnh báo `{k}` | {v} |" for k, v in sorted(kinds.items())]
    lines += ["", "## Từng bảng", "",
              "Theo thứ tự trên trang. `mất`: số có trong table_html mà không có trong bảng chữ; "
              "`thừa`: ngược lại (số trong chú thích hoặc do bước chuẩn hóa thêm vào).", "",
              "| # | Bảng | Claim | Cảnh báo | Số html / chữ | Mất | Thừa |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for k, it in enumerate(items, 1):
        d = it["diff"]
        claims = ", ".join(c["claim_id"] + ("*" if c["priority"] else "") for c in it["claims"])
        lines.append(f"| {k} | `{_md(it['key'])}` | {_md(claims)} | {_md('; '.join(it['issues'])) or '-'} | "
                     f"{d['n_html']} / {d['n_g1']} | {_md(', '.join(d['lost'])) or '-'} | "
                     f"{_md(', '.join(d['extra'])) or '-'} |")
    lines += ["", "`*`: claim bản gốc T=0 làm sai.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tạo trang HTML để kiểm tay H2 bảng dạng chữ so với ảnh bảng.")
    ap.add_argument("--config", required=True, help="config của lượt chạy, vd configs/experiments/x1_khoa_g1_t0.yaml")
    ap.add_argument("--condition", default="G1")
    ap.add_argument("--priority-errors", default="docs/error_review/original_t0_errors.csv",
                    help="CSV các claim bản gốc làm sai (cột idx); bảng của chúng xếp trước. '' để bỏ")
    ap.add_argument("--exclude-name", default=None,
                    help="tên file danh sách loại khi tải về (mặc định theo eval.exclude_claims_file)")
    ap.add_argument("--out", default="outputs/h2_review/h2_table_review.html")
    ap.add_argument("--title", default="Kiểm tay H2: bảng chữ so với ảnh bảng")
    ap.add_argument("--no-embed-images", action="store_true", help="trỏ ảnh bằng file:// thay vì nhúng")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    golds = load_gold(work_dir(cfg) / "gold.jsonl")
    claims = read_jsonl(work_dir(cfg) / "claims_input.jsonl", ClaimInput)
    records = read_jsonl(tables_path(cfg, a.condition), TableRecord)
    prio_path = a.priority_errors if a.priority_errors and Path(a.priority_errors).exists() else None
    items = build_items(golds, claims, records, cfg["paths"]["data_root"], a.condition,
                        _claim_ids_from_errors(prio_path, cfg["split"]), embed_images=not a.no_embed_images)
    exclude_name = a.exclude_name or Path(cfg.get("eval", {}).get("exclude_claims_file") or
                                          "exclude_claims.txt").name
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(items, a.title, a.condition, len(golds), exclude_name), encoding="utf-8")
    (out.with_suffix(".json")).write_text(json.dumps(
        [{k: it[k] for k in ("key", "issues", "diff", "priority")} | {"claims": [c["claim_id"] for c in it["claims"]]}
         for it in items], ensure_ascii=False, indent=1), encoding="utf-8")
    wd = work_dir(cfg)
    sources = {"thời điểm": dt.datetime.now().isoformat(timespec="seconds"),
               "commit repo": git_commit() or "không xác định",
               "config": a.config, "điều kiện": a.condition,
               "data_root": cfg["paths"]["data_root"], "thư mục prep": str(wd)}
    for name, p in (("gold.jsonl", wd / "gold.jsonl"), ("claims_input.jsonl", wd / "claims_input.jsonl"),
                    (f"tables/{a.condition}.jsonl", tables_path(cfg, a.condition))):
        sources[f"sha256 {name}"] = sha256_file(p)
    sources["danh sách ưu tiên"] = prio_path or "không dùng"
    log_path = out.with_name(out.stem + "_log.md")
    log_path.write_text(render_log(items, {"condition": a.condition, "n_claims": len(golds), "sources": sources}),
                        encoding="utf-8")
    missing = sum(not it["image_src"] for it in items)
    flagged = sum(bool(it["issues"]) for it in items)
    # chỉ ASCII: console Windows (cp1252) không in được tiếng Việt
    print(f"[h2-review] {len(items)} tables of {len(golds)} claims, {flagged} auto-flagged -> {out}"
          + (f" ({missing} images missing)" if missing else ""))
    print(f"[h2-review] log -> {log_path}")
    if not prio_path and a.priority_errors:
        print(f"[h2-review] priority file not found, skipped: {a.priority_errors}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
