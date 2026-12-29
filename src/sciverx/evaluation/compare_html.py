"""index.html của stage compare-log: xem bằng mắt từng biểu đồ và từng claim, mở thẳng từ ổ đĩa, không cần mạng.

Nội dung mỗi claim nằm trong data/claims_NNN.js và chỉ nạp khi bấm mở. Dùng thẻ <script> vì trình duyệt chặn fetch với
file://. Mọi chữ của dataset và model được escape ở đây, trước khi ghi ra file.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

from sciverx.chart_readings import FIX, ROUND
from sciverx.evaluation import number_match as nm
from sciverx.evaluation.compare_log import (CONDS, DISCLAIMER, GAIN, KEEP_BAD, KEEP_OK, LOSS, NUMBER_SOURCES, PAIRS, WHITE,
                                            parse_table)
from sciverx.evaluation.error_review import _STYLE as BASE_STYLE
from sciverx.schemas import TableRecord
from sciverx.tables.grid import build_grid

PER_FILE = 20
SOURCE_NAMES = dict(zip(NUMBER_SOURCES, ("Chú thích", "Đoạn văn", "Bảng G1 (verifier không thấy)", "Ô M4 chọn", "Python tính",
                                         "Biểu đồ, bản trước", "Biểu đồ, bản sau")))


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def _verdict(v: dict | None) -> str:
    if v is None:
        return '<span class="none">không có</span>'
    said = {True: "yes", False: "no", None: v["status"]}[v["pred_new"]]
    return f'<span class="{"ok" if v["correct"] else "bad"}">{esc(said)} · {"đúng" if v["correct"] else "sai"}</span>'


def _img(image: dict | None, alt: str) -> str:
    return (f'<a href="{esc(image["file"])}" target="_blank"><img loading="lazy" src="{esc(image["file"])}" alt="{esc(alt)}"></a>'
            if image else f'<p class="warn">Không có ảnh: {esc(alt)}</p>')


def md_table(table: str | None, marked: set[tuple[int, int]] = frozenset()) -> str:
    """marked: (chỉ số dòng số liệu, chỉ số cột) của ô cần tô."""
    rows = parse_table(table or "")
    if not rows:
        return '<p class="none">không có bảng dùng được</p>'
    body = "".join("<tr>" + "".join(f'<td{" class=hit" if (i, j) in marked else ""}>{esc(c)}</td>' for j, c in enumerate(r))
                   + "</tr>" for i, r in enumerate(rows[1:]))
    return f'<div class="gold"><table><tr>{"".join(f"<th>{esc(c)}</th>" for c in rows[0])}</tr>{body}</table></div>'


def record_table(t: TableRecord, picked: set[str]) -> str:
    """Bảng G1 dựng từ ô gốc (giữ ô gộp), tô các ô M4 chọn."""
    grid, out = build_grid(t.cells), []
    for r in range(grid.n_rows):
        tds = []
        for c in sorted((c for c in t.cells if c.row == r), key=lambda c: c.col):
            tag = "th" if c.is_header else "td"
            span = f' rowspan="{c.rowspan}" colspan="{c.colspan}"'
            tds.append(f'<{tag}{span}{" class=hit" if c.cell_id in picked else ""} title="{esc(c.cell_id)}">'
                       f'{esc(c.text_norm if c.text_norm is not None else c.text_raw)}</{tag}>')
        out.append(f"<tr>{''.join(tds)}</tr>")
    return f'<div class="gold"><table>{"".join(out)}</table></div>'


def mark_numbers(text: str | None, numbers: list[nm.ClaimNumber]) -> str:
    """Escape rồi tô những số có trong claim (đúng hệt hoặc bằng khi làm tròn)."""
    if text is None:
        return '<span class="none">thiếu dữ liệu</span>'
    out, at = [], 0
    for h in sorted((h for n in numbers for h in nm.find(n, [("", text)], None)), key=lambda h: (h.start, -h.end)):
        if h.start >= at:
            out += [esc(text[at:h.start]), f"<mark>{esc(text[h.start:h.end])}</mark>"]
            at = h.end
    return "".join(out) + esc(text[at:])


def note_columns(blocks: dict[str, str | None], views: dict) -> str:
    """Ba khối ghi chú cạnh nhau. Tô dòng không có ở khối đứng trước (X5IC thì so với X5IC_FIX)."""
    cols = []
    for c, other in (("X5IC", FIX), (FIX, "X5IC"), (ROUND, FIX)):
        b, o = blocks.get(c), blocks.get(other)
        if b is None:
            body = '<p class="none">không có log request</p>'
        elif not b:
            body = '<p class="none">không có ghi chú (request giống hệt IMG)</p>'
        else:
            seen = set(o.splitlines()) if o is not None else None
            body = "<div class=resp>" + "\n".join(
                f"<mark>{esc(ln)}</mark>" if seen is not None and ln and ln not in seen else esc(ln)
                for ln in b.splitlines()) + "</div>"
        cols.append(f"<div class=col><h4>{esc(c)} {_verdict(views.get(c))}</h4>{body}</div>")
    return f'<div class="cols">{"".join(cols)}</div>'


def _of(sources: list[dict], kind: str, item: int | None = None) -> dict | None:
    return next((s for s in sources if s["type"] == kind and (item is None or s["item"] == item)), None)


def _seen(s: dict | None) -> str:
    return f'<p class="cap">Ai thấy: {esc(", ".join(s["seen_by"]) or "không điều kiện nào")}</p>' if s else ""


def claim_html(r: dict, numbers: list[dict], charts: dict[str, dict], g1: dict) -> str:
    src, views, L = r["sources"], r["conditions"], []
    claim_nums = nm.claim_numbers(r["claim"])
    head = "".join(f"<th>{esc(c)}</th>" for c in CONDS)
    L.append(f'<h3>1. Kết luận</h3><p class="claim">{mark_numbers(r["claim"], claim_nums)}</p><p>Nhãn đúng: <b>{esc(r["label"])}</b></p>'
             f'<table class="grid"><tr>{head}</tr><tr>{"".join(f"<td>{_verdict(views[c])}</td>" for c in CONDS)}</tr></table>')
    if "white_run" in r:
        w = r["white_run"]
        L.append("<p>Lượt ảnh nền trắng riêng: " + " · ".join(f"{esc(c)} {_verdict(w[c])}" for c in WHITE) + "</p>")

    L.append("<h3>2. Ảnh, bảng và số đọc từ ảnh</h3>")
    m4 = _of(src, "m4_cells")
    for s in (s for s in src if s["type"] in ("table_image", "chart_image")):
        k = s["item"]
        left = f'<div class=col><h4>item {k}: ảnh verifier thấy</h4>{_img(s["image"], s["image_path"])}</div>'
        if s["image_white"]:
            left += (f'<div class=col><h4>Ảnh nền trắng (verifier không thấy ở các điều kiện này)</h4>'
                     f'{_img(s["image_white"], s["image_path"])}</div>')
        if s["type"] == "table_image":
            t = g1.get((r["paper_id"], s["item_id"]))
            picked = {c["cell_id"] for c in (m4 or {}).get("cells", []) if c.get("table_id") == s["item_id"] and c.get("cell_id")}
            body = record_table(t, picked) if t else '<p class="none">không có bảng G1</p>'
            status = f' · M4: {esc(m4["align_status"])}, ô được tô là ô M4 chọn' if m4 else ""
            L.append(f'<div class="cols">{left}<div class=col><h4>Bảng chữ G1{status}</h4>{_seen(_of(src, "table_text_g1", k))}{body}</div></div>')
        else:
            ch = charts[s["image_path"]]
            hit = {(c["row_index"], c["col_index"]) for c in ch["changed_cells"]}
            cols = "".join(f'<div class=col><h4>Số đọc từ biểu đồ, {name}</h4>{_seen(_of(src, kind, k))}'
                           f'{md_table((ch[side] or {}).get("table"), hit)}</div>'
                           for side, kind, name in (("before", "chart_before", "bản trước"), ("after", "chart_after", "bản sau")))
            L.append(f'<div class="cols">{left}{cols}</div>')

    L.append("<h3>3. Chú thích và đoạn văn</h3><p class=cap>Tô các số có trong claim.</p>")
    for s in (s for s in src if s["type"] == "caption"):
        L.append(f'<p><b>item {s["item"]}:</b> {mark_numbers(s["text"], claim_nums)}</p>')
    L.append(f'<div class="resp ctx">{mark_numbers(_of(src, "context")["text"], claim_nums)}</div>')

    L.append("<h3>4. Ghi chú đã đưa verifier</h3><p class=cap>Tô các dòng khác với cột bên trái (cột đầu: khác với cột thứ hai).</p>"
             + note_columns(r["note_blocks"], views))
    for sw in (s for s in src if s["type"] == "swapped_table" and s["text"]):
        L.append(f'<details><summary>Bảng tráo của {esc(sw["condition"])}</summary><div class=resp>{esc(sw["text"])}</div></details>')

    L.append(f"<h3>5. Số trong claim có ở nguồn nào</h3><p class=cap>{esc(DISCLAIMER)}</p>")
    for name, key in (("Có ở bản đọc biểu đồ trước, mất ở bản sau", "chart_numbers_lost"),
                      ("Không có ở bản trước, có ở bản sau", "chart_numbers_gained")):
        if r[key]:
            L.append(f"<p><b>{name}:</b> {esc('; '.join(r[key]))}</p>")
    if numbers:
        cols = [*NUMBER_SOURCES, *(f"answer_{c}" for c in CONDS)]
        names = [*(SOURCE_NAMES[c] for c in NUMBER_SOURCES), *(f"Trả lời {c}" for c in CONDS)]
        L.append('<div class="gold"><table><tr><th>Số</th>' + "".join(f"<th>{esc(n)}</th>" for n in names) + "</tr>" + "".join(
            f'<tr><td title="{esc(n["surrounding"])}"><b>{esc(n["number"])}</b></td>'
            + "".join(f'<td class="n-{esc(nm.status_of(n[c]))}">{esc(n[c])}</td>' for c in cols) + "</tr>" for n in numbers) + "</table></div>")
    else:
        L.append('<p class="none">Claim không có số nào.</p>')

    L.append('<h3>6. Câu trả lời đầy đủ</h3><div class="cols">')
    answers = [(c, views[c]) for c in CONDS]
    if "white_run" in r:
        answers += [(f"{c} (lượt nền trắng)", r["white_run"][c]) for c in WHITE]
    for c, v in answers:
        extra = f' <span class="cap">chép từ {esc(v["reused_from"])}</span>' if v and v["reused_from"] else ""
        L.append(f'<div class=col><h4>{esc(c)} {_verdict(v)}{extra}</h4><div class=resp>{esc(v["response"]) if v else ""}</div></div>')
    return "".join(L) + "</div>"


def chart_html(ch: dict) -> str:
    hit = {(c["row_index"], c["col_index"]) for c in ch["changed_cells"]}
    cols = []
    for side, name in (("before", "Trước (X5IC)"), ("after", "Sau (X5IC_FIX)")):
        rec = ch[side]
        white = side == "after" and ch["image_after"] is not None
        info = (f'{esc(rec["status"])} · {rec["n_rows"]} dòng · token ra {esc(rec["output_tokens"]) or "?"}' if rec else "chưa có bản đọc")
        raw = (f'<details><summary>Chữ gốc của model{"" if rec["raw_text_complete"] else " (chỉ còn đoạn cuối)"}</summary>'
               f'<div class=resp>{esc(rec["raw_text"])}</div></details>' if rec else "")
        cols.append(f'<div class=col><h4>{name}</h4>{_img(ch["image_after" if white else "image_before"], ch["image_path"])}'
                    f'<p class=cap>{info}</p>{md_table(rec["table"] if rec else None, hit)}{raw}</div>')
    kind = " · ".join(filter(None, (ch["source"] or ch["note"], ch["table_change"], "nền đen" if ch["black_background"] else "")))
    return (f'<details class="card"><summary><b>{esc(ch["image_path"])}</b> · {esc(kind)}</summary><p>{esc(ch["caption"])}</p>'
            f'<p class=cap>Claim: {esc(", ".join(ch["claim_ids"]))}</p><div class="cols">{"".join(cols)}</div></details>')


_STYLE = BASE_STYLE + """
body{max-width:1700px}header{padding:8px}header select{margin-right:8px}
.cols{display:flex;gap:12px;overflow-x:auto;margin:8px 0}.col{flex:1 1 320px;min-width:280px}
.col img{max-width:100%;border:1px solid #ddd}.resp{overflow-wrap:anywhere}.ctx{max-height:420px;overflow:auto}
.hit{background:#ffd54a;font-weight:600}.ok{color:#186a3b}.bad{color:#b3261e}.none{color:#666}
.grid{border-collapse:collapse}.grid td,.grid th{border:1px solid #ccc;padding:4px 10px}
.n-exact{background:#d9f2e0}.n-rounded{background:#fff3c4}.n-not_found{color:#777}.n-no_source{color:#aaa}
summary{cursor:pointer}.notice{background:#fff3c4;padding:8px 12px;border-radius:6px}
.card[hidden]{display:none}h4{margin:4px 0}
"""

_SCRIPT = """
const store={},waiting={};
window.claimData=function(n,d){Object.assign(store,d);(waiting[n]||[]).forEach(f=>f());delete waiting[n];};
function fill(el){const b=el.querySelector('.body');if(b.dataset.done)return;
  const show=()=>{b.innerHTML=store[el.dataset.id];b.dataset.done=1;};
  if(el.dataset.id in store)return show();
  const n=el.dataset.file;if(waiting[n]){waiting[n].push(show);return;}
  waiting[n]=[show];b.textContent='Đang nạp…';
  const s=document.createElement('script');s.src='data/claims_'+n+'.js';
  s.onerror=()=>{b.textContent='Không nạp được '+s.src;delete waiting[n];s.remove();};document.head.appendChild(s);}
const cards=[...document.querySelectorAll('.claim-card')];
cards.forEach(c=>c.addEventListener('toggle',()=>{if(c.open)fill(c);}));
const f=id=>document.getElementById(id);
function apply(){const p=f('pair').value,k=f('kind').value,l=f('label').value,b=f('black').checked;let n=0;
  for(const c of cards){const t=c.dataset['p'+p];
    const ok=(!k||t===k)&&(!l||c.dataset.label===l)&&(!b||c.dataset.black==='1');
    c.hidden=!ok;c.querySelector('.change').textContent=t||'thiếu';if(ok)n++;}
  f('count').textContent=n+'/'+cards.length+' claim';}
['pair','kind','label','black'].forEach(i=>f(i).addEventListener('change',apply));apply();
"""


def write_html(d: dict, out: Path) -> None:
    charts, nums = {c["image_path"]: c for c in d["charts"]}, {}
    for n in d["numbers"]:
        nums.setdefault(n["claim_id"], []).append(n)
    (out / "data").mkdir(parents=True, exist_ok=True)
    cards = []
    for k in range(0, len(d["claims"]), PER_FILE):
        name, part = f"{k // PER_FILE:03d}", d["claims"][k:k + PER_FILE]
        body = {r["claim_id"]: claim_html(r, nums.get(r["claim_id"], []), charts, d["g1"]) for r in part}
        (out / "data" / f"claims_{name}.js").write_text(f"claimData({json.dumps(name)},{json.dumps(body)});\n", encoding="utf-8")
        for r in part:
            changes = " ".join(f'data-p{i}="{esc(r["pairs"][f"{a}→{b}"]["change"])}"' for i, (a, b) in enumerate(PAIRS))
            flags = " · ".join(filter(None, ("nền đen" if r["has_black_background"] else "", "trong danh sách loại" if r["excluded"] else "")))
            cards.append(f'<details class="card claim-card" data-id="{esc(r["claim_id"])}" data-file="{name}" data-label="{esc(r["label"])}" '
                         f'data-black="{int(bool(r["has_black_background"]))}" {changes}><summary><b>{esc(r["claim_id"])}</b> · '
                         f'{esc(r["label"])} · <b class="change"></b>{" · " + flags if flags else ""}<br>{esc(r["claim"])}</summary>'
                         f'<div class="body"></div></details>')
    order = {"reread_black": 0, "reread_truncated": 1}
    ranked = sorted(d["charts"], key=lambda c: (0 if c["black_background"] else order.get(c["source"], 1 if c["was_truncated"] else 2),
                                                c["same_table"] is not False, c["image_path"]))
    options = "".join(f'<option value="{i}">{esc(a)} → {esc(b)}</option>' for i, (a, b) in enumerate(PAIRS))
    kinds = "".join(f"<option>{esc(k)}</option>" for k in (GAIN, LOSS, KEEP_OK, KEEP_BAD))
    page = (f'<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>So sánh từng claim, từng biểu đồ</title>'
            f"<style>{_STYLE}</style></head><body><h1>So sánh từng claim, từng biểu đồ</h1><p>{esc(d['run_dir'])} · số tổng: "
            f'<a href="summary.md">summary.md</a></p><p class="notice">{esc(DISCLAIMER)}</p>'
            f'<h2>Biểu đồ ({len(ranked)})</h2><p class="cap">Ảnh nền đen và ảnh bị cắt đứng đầu. Ô được tô là ô đổi số. Log không cho '
            f'biết số nào đúng.</p><details><summary>Mở danh sách biểu đồ</summary>{"".join(map(chart_html, ranked))}</details>'
            f'<h2>Claim</h2><header><label>Cặp <select id="pair">{options}</select></label><label>Kiểu đổi <select id="kind">'
            f'<option value="">tất cả</option>{kinds}</select></label><label>Nhãn <select id="label"><option value="">tất cả</option>'
            f'<option>Entailed</option><option>Refuted</option></select></label><label><input type="checkbox" id="black"> có ảnh nền đen'
            f'</label> <span id="count"></span></header>{"".join(cards)}<script>{_SCRIPT}</script></body></html>')
    (out / "index.html").write_text(page, encoding="utf-8")
