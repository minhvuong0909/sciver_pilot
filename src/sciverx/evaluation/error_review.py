"""Trang HTML để người kiểm tay phân loại lỗi của verifier.

Đầu vào:
- `--errors`: CSV phân loại lỗi (cột idx, category, claim_type, label, pred, A_correct,
  E0_correct, paperid, claim), ví dụ docs/error_review/original_t0_errors.csv.
- `--responses`: CSV kết quả chạy theo claim (cột idx, response, ...), ví dụ
  val_original_t0.csv của Khoa. `idx` là vị trí claim trong valset.json.
- `--data-root`: thư mục dataset SciVer (valset.json, papers/, images/).

Đầu ra: một file HTML tự chứa (ảnh nhúng base64). Mỗi claim một khối: ảnh bảng,
bảng chuẩn (table_html của dataset), claim, toàn văn câu trả lời của model (tô
sáng số), nhóm lỗi đã gán và ô để người kiểm ghi kết quả. Nút "Tải CSV" xuất
kết quả kiểm; trình duyệt tự lưu tạm vào localStorage.

Trang có hiện `origin_statement` và `perturbed_explanation` của dataset (lộ
nhãn) trong một mục đóng sẵn. Chỉ dùng cho người kiểm, không bao giờ đưa vào
model.
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import re
from pathlib import Path

from sciverx.data.loader import evidence_items, load_paper, load_split, resolve

CATEGORIES: dict[str, str] = {
    "E1_qua_chat_suy_luan": "Entailed → no: số đúng nhưng bác vì phần diễn giải/nhân quả \"không nêu trực tiếp\"",
    "E2_qua_chat_xap_xi": "Entailed → no: số gần đúng (\"roughly\", \"about\") nhưng model đòi khớp chính xác",
    "E3_hieu_sai_claim": "Entailed → no: model hiểu sai nội dung claim",
    "E4_tinh_dem_sai": "Entailed → no: model tính hoặc đếm sai",
    "E5_doc_sai_bang": "Entailed → no: model đọc sai số trong bảng hoặc không tìm thấy ô",
    "R1_thay_lech_van_yes": "Refuted → yes: model thấy số lệch nhưng vẫn chấp nhận",
    "R2_tinh_so_sai": "Refuted → yes: model tính hoặc so sánh sai",
    "R3_dem_sai": "Refuted → yes: model đếm sai",
    "R4_nhan_dien_giai_sai": "Refuted → yes: model chấp nhận phần diễn giải/logic sai",
    "R5_lap_lai_so_cua_claim": "Refuted → yes: model lặp lại số của claim, chưa rõ sai ở đâu",
}
# Thứ tự kiểm: nhóm cần xem bảng nhất đứng trước.
PRIORITY = ["R5_lap_lai_so_cua_claim", "E5_doc_sai_bang"]

_NUM = re.compile(r"(?<![\w.])[-+−]?\d+(?:[.,]\d+)*%?")
_DANGEROUS = [re.compile(p, re.I | re.S) for p in (
    r"<script\b.*?</script\s*>", r"<style\b.*?</style\s*>", r"<iframe\b.*?</iframe\s*>",
    r"<(?:img|link|meta|object|embed|base)\b[^>]*>")]
_ON_ATTR = re.compile(r"""\s+on\w+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)""", re.I)
_JS_URL = re.compile(r"""(href|src)\s*=\s*(["']?)\s*javascript:[^"'\s>]*\2""", re.I)


def read_csv(path: str | Path) -> list[dict]:
    csv.field_size_limit(1 << 30)
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sanitize_table_html(s: str) -> str:
    """Bỏ script, thuộc tính on*, link javascript: và thẻ tải tài nguyên ngoài."""
    for p in _DANGEROUS:
        s = p.sub("", s)
    s = _ON_ATTR.sub("", s)
    return _JS_URL.sub(r'\1=""', s)


def highlight_numbers(text: str) -> str:
    """Escape HTML rồi bọc các con số trong <mark> để dễ dò với bảng."""
    return _NUM.sub(lambda m: f"<mark>{m.group(0)}</mark>", html.escape(text))


def _norm(s: str) -> str:
    return " ".join(str(s).split())


def build_items(errors: list[dict], responses: list[dict], queries: list[dict], data_root: str | Path,
                embed_images: bool = True) -> list[dict]:
    resp_by_idx = {int(r["idx"]): r for r in responses}
    items = []
    for e in errors:
        i = int(e["idx"])
        if i not in resp_by_idx:
            raise ValueError(f"idx {i} không có trong file responses")
        if not 0 <= i < len(queries):
            raise ValueError(f"idx {i} vượt quá số claim trong valset.json ({len(queries)})")
        q = queries[i]
        if e.get("claim") and _norm(e["claim"]) != _norm(q["claim"]):
            raise ValueError(f"idx {i}: claim trong file lỗi khác claim trong valset.json "
                             "(sai split hoặc sai thứ tự claim)")
        paper = load_paper(data_root, q["paper_path"])
        evidence = []
        for itype, iid, ipath in evidence_items(q):
            img = resolve(data_root, ipath)
            if itype == "table":
                t = paper.get("tables", {}).get(iid, {})
                caption, table_html = t.get("capture", ""), sanitize_table_html(t.get("table_html", ""))
            else:
                caption, table_html = paper.get("image_paths", {}).get(iid, {}).get("caption", ""), ""
            if img.exists() and embed_images:
                src = "data:image/png;base64," + base64.b64encode(img.read_bytes()).decode("ascii")
            elif img.exists():
                src = img.resolve().as_uri()
            else:
                src = ""
            evidence.append({"type": itype, "id": iid, "caption": caption, "table_html": table_html,
                             "image_src": src, "image_path": str(img)})
        items.append({**e, "idx": i, "response": resp_by_idx[i].get("response", ""),
                      "origin_statement": q.get("origin_statement", ""),
                      "perturbed_explanation": q.get("perturbed_explanation", ""), "evidence": evidence})
    order = {c: k for k, c in enumerate(PRIORITY)}
    return sorted(items, key=lambda it: (order.get(it["category"], len(PRIORITY)), it["category"], it["idx"]))


def _card(it: dict) -> str:
    esc = html.escape
    ev_html = []
    for ev in it["evidence"]:
        img = (f'<img src="{esc(ev["image_src"])}" alt="{esc(ev["type"])} {esc(ev["id"])}">' if ev["image_src"]
               else f'<p class="warn">Không tìm thấy ảnh: {esc(ev["image_path"])}</p>')
        table = (f'<details open><summary>Bảng chuẩn (table_html của dataset)</summary>'
                 f'<div class="gold">{ev["table_html"]}</div></details>' if ev["table_html"] else "")
        ev_html.append(f'<div class="ev"><h4>{esc(ev["type"])} {esc(ev["id"])}</h4>'
                       f'<p class="cap">{esc(ev["caption"])}</p>{img}{table}</div>')
    opts = "".join(f'<option value="{c}">{c}</option>' for c in CATEGORIES)
    ok = lambda v: "đúng" if str(v) == "1" else "sai"   # noqa: E731
    leak = ""
    if it["origin_statement"] or it["perturbed_explanation"]:
        leak = ('<details class="leak"><summary>Đáp án của dataset (chỉ mở sau khi tự kiểm)</summary>'
                f'<p><b>Câu gốc:</b> {esc(it["origin_statement"])}</p>'
                f'<p><b>Giải thích chỗ bị sửa:</b> {esc(it["perturbed_explanation"])}</p></details>')
    return f"""
<section class="card" data-idx="{it['idx']}" data-cat="{esc(it['category'])}">
  <h3>idx {it['idx']} · {esc(it.get('claim_type', ''))} · nhãn {esc(it.get('label', ''))} · model trả "{esc(it.get('pred', ''))}"</h3>
  <p class="meta">paper {esc(it.get('paperid', ''))} · A {ok(it.get('A_correct'))} · E0 {ok(it.get('E0_correct'))}</p>
  <p class="cat"><b>Nhóm đã gán:</b> {esc(it['category'])} — {esc(CATEGORIES.get(it['category'], ''))}</p>
  <p class="claim"><b>Claim:</b> {esc(it.get('claim', ''))}</p>
  <div class="evs">{''.join(ev_html)}</div>
  <details open><summary>Toàn văn câu trả lời của model</summary><div class="resp">{highlight_numbers(it['response'])}</div></details>
  {leak}
  <div class="form">
    <label>Kết luận <select name="verdict"><option value=""></option><option value="agree">Đồng ý nhóm đã gán</option>
      <option value="other_category">Sai nhóm</option><option value="label_issue">Nhãn dataset có vấn đề</option></select></label>
    <label>Nhóm đúng <select name="category_review"><option value=""></option>{opts}</select></label>
    <label class="wide">Vị trí lỗi / ghi chú <input name="note" type="text"></label>
  </div>
</section>"""


_STYLE = """
body{font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1100px;padding:16px;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:8px 0;z-index:1}
.card{border:1px solid #ccc;border-radius:8px;padding:12px 16px;margin:16px 0}
.card.done{border-color:#2a7;background:#f6fffa}
.meta,.cap{color:#555;font-size:13px}
.evs{display:flex;flex-wrap:wrap;gap:12px}.ev{flex:1 1 480px;min-width:0}
.ev img{max-width:100%;border:1px solid #ddd}
.gold{overflow-x:auto;font-size:13px}.gold table{border-collapse:collapse}
.gold td,.gold th{border:1px solid #ccc;padding:2px 6px}
.resp{white-space:pre-wrap;background:#fafafa;padding:8px;border-radius:6px}
mark{background:#ffe58a}.leak summary{color:#a40}.warn{color:#c00}
.form{display:flex;flex-wrap:wrap;gap:12px;margin-top:8px}.form .wide{flex:1 1 100%}
.form input{width:100%}
"""

_SCRIPT = """
const KEY='error_review:'+document.title;
const cards=[...document.querySelectorAll('.card')];
// một số trình duyệt chặn localStorage (trang data:, chế độ riêng tư): vẫn kiểm được, chỉ không tự lưu
let store=null;try{localStorage.getItem(KEY);store=localStorage;}catch(e){}
const saved=JSON.parse((store&&store.getItem(KEY))||'{}');
function rowOf(c){const g=n=>c.querySelector('[name='+n+']').value;
  return {verdict:g('verdict'),category_review:g('category_review'),note:g('note')};}
function refresh(){let n=0;for(const c of cards){const r=rowOf(c);const d=!!r.verdict;
  c.classList.toggle('done',d);if(d)n++;}
  document.getElementById('progress').textContent=n+'/'+cards.length+' claim đã kiểm'+
    (store?'':' (trình duyệt không cho tự lưu: nhớ bấm Tải CSV trước khi đóng trang)');}
for(const c of cards){const s=saved[c.dataset.idx]||{};
  for(const k of ['verdict','category_review','note']){const el=c.querySelector('[name='+k+']');
    if(s[k])el.value=s[k];
    el.addEventListener('change',()=>{saved[c.dataset.idx]=rowOf(c);
      if(store)store.setItem(KEY,JSON.stringify(saved));refresh();});}}
refresh();
function q(v){return '"'+String(v).replace(/"/g,'""')+'"';}
document.getElementById('export').onclick=()=>{
  const head=['idx','category','verdict','category_review','note'];
  const lines=[head.join(',')].concat(cards.map(c=>{const r=rowOf(c);
    return [c.dataset.idx,c.dataset.cat,r.verdict,r.category_review,r.note].map(q).join(',');}));
  const blob=new Blob(['\\ufeff'+lines.join('\\n')],{type:'text/csv'});
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);
  a.download='error_review_result.csv';a.click();};
"""


def render_html(items: list[dict], title: str) -> str:
    legend = "".join(f"<li><b>{c}</b> ({sum(it['category'] == c for it in items)}): {html.escape(d)}</li>"
                     for c, d in CATEGORIES.items())
    return (f"<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            f"<style>{_STYLE}</style></head><body>"
            f"<header><b>{html.escape(title)}</b> · <span id='progress'></span> · "
            f"<button id='export'>Tải CSV kết quả kiểm</button></header>"
            f"<details><summary>Các nhóm lỗi</summary><ul>{legend}</ul></details>"
            f"<p>Cách kiểm: xem ảnh và bảng chuẩn, đọc câu trả lời, rồi chọn kết luận. Với claim Refuted, "
            f"tự tìm chỗ sai trước rồi mới mở mục \"Đáp án của dataset\". Kết quả tự lưu trong trình duyệt; "
            f"xong thì bấm \"Tải CSV\".</p>"
            f"{''.join(_card(it) for it in items)}<script>{_SCRIPT}</script></body></html>")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tạo trang HTML để kiểm tay phân loại lỗi của verifier.")
    ap.add_argument("--errors", required=True, help="CSV phân loại lỗi (idx, category, ...)")
    ap.add_argument("--responses", required=True, help="CSV kết quả chạy theo claim (idx, response, ...)")
    ap.add_argument("--data-root", default="data/raw/SciVer", help="thư mục dataset SciVer")
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--out", default="outputs/error_review/error_review.html")
    ap.add_argument("--title", default="Kiểm tay lỗi verifier")
    ap.add_argument("--category", action="append", help="chỉ lấy nhóm này (lặp lại được)")
    ap.add_argument("--no-embed-images", action="store_true", help="trỏ ảnh bằng file:// thay vì nhúng")
    a = ap.parse_args(argv)
    errors = read_csv(a.errors)
    if a.category:
        unknown = set(a.category) - set(CATEGORIES)
        if unknown:
            ap.error(f"nhóm lạ: {sorted(unknown)}")
        errors = [e for e in errors if e["category"] in a.category]
    items = build_items(errors, read_csv(a.responses), load_split(a.data_root, a.split), a.data_root,
                        embed_images=not a.no_embed_images)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(items, a.title), encoding="utf-8")
    missing = sum(not ev["image_src"] for it in items for ev in it["evidence"])
    # chỉ ASCII: console Windows (cp1252) không in được tiếng Việt
    print(f"[error-review] {len(items)} claims -> {out}" + (f" ({missing} images missing)" if missing else ""))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
