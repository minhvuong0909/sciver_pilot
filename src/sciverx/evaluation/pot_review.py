"""Trang HTML để kiểm tay vì sao PoT sửa được hoặc làm hỏng một claim so với IMG.

Đầu vào:
- `--run`: thư mục một lượt PoT đã chạy xong, có `eval/pot_claims.csv` (từ `pot-diagnose`),
  `IMG/verifier_outputs.jsonl`, `POT/verifier_outputs.jsonl`, `POT/pot_trace.jsonl`.
- `--data-root`: thư mục dataset SciVer (valset.json, papers/, images/). Cần cho câu claim,
  ảnh bảng và bảng chuẩn `table_html`.

Mặc định lấy các claim có kết cục fixed hoặc broke so với IMG và không nằm trong danh sách loại,
xếp theo thứ tự: broke trên claim đúng, broke trên claim sai, fixed trên claim sai, fixed trên claim đúng.

Mỗi claim một khối: claim, nhãn, kết cục, bước PoT, ảnh và bảng chuẩn, code cuối cùng, các ô đã
tra (nhãn model viết → ô thật, giá trị, kiểu khớp), kết quả tính, câu trả lời IMG và POT đặt cạnh
nhau. Người kiểm chọn nguyên nhân theo danh mục cố định rồi tải CSV.

Trang có nhãn và phần giải thích của dataset (mục đóng sẵn). Chỉ dùng cho người kiểm, không bao
giờ đưa vào model.
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import json
from pathlib import Path

from sciverx.data.loader import evidence_items, load_paper, load_split, resolve
from sciverx.evaluation.error_review import highlight_numbers, sanitize_table_html

CAUSES: dict[str, str] = {
    "B1_tra_nham_o": "Hỏng: code tra nhầm ô (sai hàng, sai cột, sai bảng)",
    "B2_so_qua_chat": "Hỏng: so quá chặt (số làm tròn, \"khoảng\", so bằng tuyệt đối)",
    "B3_kiem_sai_dieu_claim_noi": "Hỏng: phép so không đúng điều claim nói (sai hướng, sai đối tượng, sai phép)",
    "B4_bang_chu_sai": "Hỏng: bảng máy đọc (G1) sai so với ảnh, code tra đúng nhãn nhưng ra số sai",
    "B5_tinh_dung_model_sai": "Hỏng: phép tính đúng (hoặc không liên quan) nhưng model vẫn kết luận sai",
    "F1_bat_dung_cho_sai": "Sửa được: phép tính bắt đúng chỗ claim sai hoặc xác nhận đúng ý chính",
    "F2_dung_nho_ly_do_khac": "Sửa được: phép tính không chạm ý chính, model đổi kết luận vì lý do khác",
    "F3_dung_do_may": "Sửa được: phép tính sai hoặc lạc đề nhưng kết luận lại đúng",
    "X_nhan_dataset": "Nhãn dataset có vấn đề hoặc claim mơ hồ",
}
ORDER = [("broke", "Entailed"), ("broke", "Refuted"), ("fixed", "Refuted"), ("fixed", "Entailed")]


def _read_jsonl(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                out[rec["claim_id"]] = rec
    return out


def _read_claims(path: Path) -> list[dict]:
    csv.field_size_limit(1 << 30)
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def select_claims(rows: list[dict], outcomes: tuple[str, ...] = ("fixed", "broke"),
                  include_excluded: bool = False) -> list[dict]:
    keep = [r for r in rows if r.get("outcome_vs_img") in outcomes
            and (include_excluded or r.get("excluded") != "True")]
    rank = {k: i for i, k in enumerate(ORDER)}
    num = lambda cid: int(cid.rsplit("-", 1)[-1]) if cid.rsplit("-", 1)[-1].isdigit() else 0  # noqa: E731
    return sorted(keep, key=lambda r: (rank.get((r["outcome_vs_img"], r["label"]), len(ORDER)), num(r["claim_id"])))


def _evidence(q: dict, data_root: Path, embed: bool) -> list[dict]:
    paper = load_paper(data_root, q["paper_path"])
    ev = []
    for itype, iid, ipath in evidence_items(q):
        img = resolve(data_root, ipath)
        if itype == "table":
            t = paper.get("tables", {}).get(iid, {})
            caption, table_html = t.get("capture", ""), sanitize_table_html(t.get("table_html", ""))
        else:
            caption, table_html = paper.get("image_paths", {}).get(iid, {}).get("caption", ""), ""
        if img.exists() and embed:
            src = "data:image/png;base64," + base64.b64encode(img.read_bytes()).decode("ascii")
        elif img.exists():
            src = img.resolve().as_uri()
        else:
            src = ""
        ev.append({"type": itype, "id": iid, "caption": caption, "table_html": table_html,
                   "image_src": src, "image_path": str(img)})
    return ev


def build_items(run: Path, data_root: Path, split: str = "validation", outcomes=("fixed", "broke"),
                include_excluded: bool = False, embed_images: bool = True) -> list[dict]:
    rows = select_claims(_read_claims(run / "eval" / "pot_claims.csv"), tuple(outcomes), include_excluded)
    img, pot = _read_jsonl(run / "IMG" / "verifier_outputs.jsonl"), _read_jsonl(run / "POT" / "verifier_outputs.jsonl")
    trace = _read_jsonl(run / "POT" / "pot_trace.jsonl")
    wrong = [r["claim_id"] for r in rows if r["claim_id"].rpartition("-")[0] != split]
    if wrong:
        raise ValueError(f"{wrong[0]}: không thuộc split {split}")
    queries = load_split(data_root, split)
    items = []
    for r in rows:
        cid = r["claim_id"]
        prefix, _, pos = cid.rpartition("-")
        if not pos.isdigit() or int(pos) >= len(queries):
            raise ValueError(f"{cid}: không khớp split {split} trong {data_root}")
        q = queries[int(pos)]
        t = trace.get(cid, {})
        items.append({**r, "claim": q["claim"], "origin_statement": q.get("origin_statement", ""),
                      "perturbed_explanation": q.get("perturbed_explanation", ""),
                      "evidence": _evidence(q, data_root, embed_images),
                      "code": t.get("code") or "", "lookups": t.get("lookups") or [],
                      "result": t.get("result") or {}, "repaired": bool(t.get("repaired")),
                      "img_response": img.get(cid, {}).get("response", ""),
                      "pot_response": pot.get(cid, {}).get("response", "")})
    return items


def _lookups_table(lookups: list[dict]) -> str:
    if not lookups:
        return "<p class='meta'>Code không tra ô nào.</p>"
    esc = html.escape
    rows = "".join(
        f"<tr class='{'loose' if lk.get('match') != 'exact' else ''}'><td>{esc(str(lk.get('table', '')))}</td>"
        f"<td>{esc(str(lk.get('asked_row', '')))} / {esc(str(lk.get('asked_col', '')))}</td>"
        f"<td>{esc(str(lk.get('row', '')))} / {esc(str(lk.get('col', '')))}</td>"
        f"<td>{esc(str(lk.get('value', '')))}</td><td>{esc(str(lk.get('match', '')))}</td></tr>"
        for lk in lookups)
    return ("<table class='lk'><tr><th>bảng</th><th>model hỏi (hàng / cột)</th><th>ô thật</th>"
            f"<th>giá trị</th><th>khớp</th></tr>{rows}</table>")


def _card(it: dict) -> str:
    esc = html.escape
    ev_html = []
    for ev in it["evidence"]:
        img = (f'<img src="{esc(ev["image_src"])}" alt="{esc(ev["type"])} {esc(ev["id"])}">' if ev["image_src"]
               else f'<p class="warn">Không tìm thấy ảnh: {esc(ev["image_path"])}</p>')
        table = (f'<details><summary>Bảng chuẩn (table_html của dataset, nguồn của bảng G1)</summary>'
                 f'<div class="gold">{ev["table_html"]}</div></details>' if ev["table_html"] else "")
        ev_html.append(f'<div class="ev"><h4>{esc(ev["type"])} {esc(ev["id"])}</h4>'
                       f'<p class="cap">{esc(ev["caption"])}</p>{img}{table}</div>')
    leak = ""
    if it["origin_statement"] or it["perturbed_explanation"]:
        leak = ('<details class="leak"><summary>Đáp án của dataset (chỉ mở sau khi tự kiểm)</summary>'
                f'<p><b>Câu gốc:</b> {esc(it["origin_statement"])}</p>'
                f'<p><b>Giải thích chỗ bị sửa:</b> {esc(it["perturbed_explanation"])}</p></details>')
    opts = "".join(f'<option value="{c}">{c}</option>' for c in CAUSES)
    outcome = it["outcome_vs_img"]
    result = json.dumps(it["result"], ensure_ascii=False, indent=1) if it["result"] else "{}"
    return f"""
<section class="card {esc(outcome)}" data-id="{esc(it['claim_id'])}" data-outcome="{esc(outcome)}" data-label="{esc(it['label'])}">
  <h3>{esc(it['claim_id'])} · <span class="oc">{esc(outcome)}</span> · nhãn {esc(it['label'])} · {esc(it['claim_type'])} · {esc(it['group'])}</h3>
  <p class="meta">IMG trả "{esc(it['img_pred'])}" · POT trả "{esc(it['pot_pred'])}" · phép tính nói "{esc(it.get('computed') or '-')}"
    (đúng nhãn: {esc(it.get('computed_correct') or '-')}) · model theo phép tính: {esc(it.get('model_followed_computed') or '-')}
    · số ô tra {esc(it['n_lookups'])}, khớp lỏng {esc(it['n_loose'])}{' · code đã tự sửa' if it['repaired'] else ''}</p>
  <p class="claim"><b>Claim:</b> {esc(it['claim'])}</p>
  <div class="evs">{''.join(ev_html)}</div>
  <details open><summary>Code cuối cùng</summary><pre class="code">{esc(it['code'])}</pre></details>
  <details open><summary>Các ô đã tra</summary>{_lookups_table(it['lookups'])}</details>
  <details open><summary>Kết quả tính (đã chèn vào prompt POT)</summary><pre class="code">{esc(result)}</pre></details>
  <div class="pair">
    <details><summary>Câu trả lời IMG</summary><div class="resp">{highlight_numbers(it['img_response'])}</div></details>
    <details open><summary>Câu trả lời POT</summary><div class="resp">{highlight_numbers(it['pot_response'])}</div></details>
  </div>
  {leak}
  <div class="form">
    <label>Nguyên nhân <select name="cause"><option value=""></option>{opts}</select></label>
    <label>Bảng G1 đúng với ảnh? <select name="g1_ok"><option value=""></option><option value="yes">đúng</option>
      <option value="no">sai</option><option value="unknown">không kiểm được</option></select></label>
    <label class="wide">Ghi chú (ô nào, phép so nào) <input name="note" type="text"></label>
  </div>
</section>"""


_STYLE = """
body{font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1150px;padding:16px;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:8px 0;z-index:1}
.card{border:1px solid #ccc;border-left:6px solid #999;border-radius:8px;padding:12px 16px;margin:16px 0}
.card.broke{border-left-color:#c33}.card.fixed{border-left-color:#2a7}.card.done{background:#f6fffa}
.broke .oc{color:#c33}.fixed .oc{color:#2a7}
.meta,.cap{color:#555;font-size:13px}
.evs{display:flex;flex-wrap:wrap;gap:12px}.ev{flex:1 1 480px;min-width:0}
.ev img{max-width:100%;border:1px solid #ddd}
.gold{overflow-x:auto;font-size:13px}.gold table{border-collapse:collapse}
.gold td,.gold th,.lk td,.lk th{border:1px solid #ccc;padding:2px 6px}
.lk{border-collapse:collapse;font-size:13px}.lk tr.loose{background:#fff3cd}
pre.code{background:#f4f4f4;padding:8px;border-radius:6px;overflow-x:auto;font-size:13px;white-space:pre-wrap}
.pair{display:flex;gap:12px;flex-wrap:wrap}.pair details{flex:1 1 480px;min-width:0}
.resp{white-space:pre-wrap;background:#fafafa;padding:8px;border-radius:6px;font-size:14px}
mark{background:#ffe58a}.leak summary{color:#a40}.warn{color:#c00}
.form{display:flex;flex-wrap:wrap;gap:12px;margin-top:8px}.form .wide{flex:1 1 100%}.form input{width:100%}
"""

_SCRIPT = """
const KEY='pot_review:'+document.title;
const cards=[...document.querySelectorAll('.card')];
const F=['cause','g1_ok','note'];
let store=null;try{localStorage.getItem(KEY);store=localStorage;}catch(e){}
const saved=JSON.parse((store&&store.getItem(KEY))||'{}');
function rowOf(c){const r={};for(const k of F)r[k]=c.querySelector('[name='+k+']').value;return r;}
function refresh(){let n=0;for(const c of cards){const d=!!rowOf(c).cause;c.classList.toggle('done',d);if(d)n++;}
  document.getElementById('progress').textContent=n+'/'+cards.length+' claim đã kiểm'+
    (store?'':' (trình duyệt không cho tự lưu: nhớ bấm Tải CSV trước khi đóng trang)');}
for(const c of cards){const s=saved[c.dataset.id]||{};
  for(const k of F){const el=c.querySelector('[name='+k+']');if(s[k])el.value=s[k];
    el.addEventListener('change',()=>{saved[c.dataset.id]=rowOf(c);
      if(store)store.setItem(KEY,JSON.stringify(saved));refresh();});}}
refresh();
function q(v){return '"'+String(v).replace(/"/g,'""')+'"';}
document.getElementById('export').onclick=()=>{
  const head=['claim_id','outcome','label'].concat(F);
  const lines=[head.join(',')].concat(cards.map(c=>{const r=rowOf(c);
    return [c.dataset.id,c.dataset.outcome,c.dataset.label].concat(F.map(k=>r[k])).map(q).join(',');}));
  const blob=new Blob(['\\ufeff'+lines.join('\\n')],{type:'text/csv'});
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);
  a.download='pot_review_result.csv';a.click();};
"""


def render_html(items: list[dict], title: str) -> str:
    counts = {k: sum((it["outcome_vs_img"], it["label"]) == k for it in items) for k in ORDER}
    summary = " · ".join(f"{o} / {lab}: {n}" for (o, lab), n in counts.items())
    legend = "".join(f"<li><b>{c}</b>: {html.escape(d)}</li>" for c, d in CAUSES.items())
    return (f"<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            f"<style>{_STYLE}</style></head><body>"
            f"<header><b>{html.escape(title)}</b> · <span id='progress'></span> · "
            f"<button id='export'>Tải CSV kết quả kiểm</button></header>"
            f"<p>{html.escape(summary)}</p>"
            f"<details><summary>Danh mục nguyên nhân</summary><ul>{legend}</ul></details>"
            "<p>Cách kiểm: đọc claim, xem ảnh, rồi xem code tra những ô nào (dòng tô vàng là khớp lỏng) và "
            "kết quả tính. So với ảnh để biết phép tính đúng hay sai và sai ở đâu, rồi chọn nguyên nhân. "
            "Với claim sai, tự tìm chỗ bị sửa trước rồi mới mở mục \"Đáp án của dataset\". Kết quả tự lưu "
            "trong trình duyệt; xong thì bấm \"Tải CSV\".</p>"
            f"{''.join(_card(it) for it in items)}<script>{_SCRIPT}</script></body></html>")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tạo trang HTML để kiểm tay claim PoT sửa được hoặc làm hỏng.")
    ap.add_argument("--run", required=True, help="thư mục lượt PoT (có eval/pot_claims.csv)")
    ap.add_argument("--data-root", default="data/raw/SciVer", help="thư mục dataset SciVer")
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--outcome", action="append", choices=["fixed", "broke"],
                    help="chỉ lấy kết cục này (lặp lại được; mặc định cả hai)")
    ap.add_argument("--include-excluded", action="store_true", help="lấy cả claim trong danh sách loại")
    ap.add_argument("--out", default="outputs/pot_review/pot_review.html")
    ap.add_argument("--title", default="Kiểm tay PoT: claim sửa được và làm hỏng")
    ap.add_argument("--no-embed-images", action="store_true", help="trỏ ảnh bằng file:// thay vì nhúng")
    a = ap.parse_args(argv)
    items = build_items(Path(a.run), Path(a.data_root), a.split, tuple(a.outcome or ("fixed", "broke")),
                        a.include_excluded, embed_images=not a.no_embed_images)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(items, a.title), encoding="utf-8")
    missing = sum(not ev["image_src"] for it in items for ev in it["evidence"])
    # chỉ ASCII: console Windows (cp1252) không in được tiếng Việt
    print(f"[pot-review] {len(items)} claims -> {out}" + (f" ({missing} images missing)" if missing else ""))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
