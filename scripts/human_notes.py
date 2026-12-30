"""Phép thử "note đúng": người đọc biểu đồ và ghi số, thay cho Qwen (điều kiện C1_HUMAN). Chỉ dùng CPU, không gọi model.

    python scripts/human_notes.py make  --data-root ../sciver_pilot/data/raw/SciVer [--sent <run>/eval/compare]
                                                                # ghi_phan1..4.html: mỗi phần một người ghi
    python scripts/human_notes.py check ghi_phan1_an.json       # kiem_phan1.html: người KHÁC kiểm và sửa
    python scripts/human_notes.py finish ghi_*.json kiem_*.json # bảng cuối cho pipeline

Phiếu chỉ có ảnh và chú thích của biểu đồ: KHÔNG có claim, đáp án, bảng do Qwen đọc hay câu trả lời của model.
Phiếu chứa hình của các bài báo: chỉ gửi trong nhóm, không đưa lên repo công khai (outputs/ đã bị git bỏ qua).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sciverx.chart_assist import parse_markdown_table  # noqa: E402
from sciverx.data.loader import dataset_rel, evidence_items, load_paper  # noqa: E402

SEED, PARTS, MAX_ROWS = 2026, 4, 40
OUT = ROOT / "outputs" / "human_notes"
TABLES = ROOT / "configs" / "experiments" / "human_chart_tables.jsonl"
SKIPS = {"khong_co_so": "Không phải biểu đồ số liệu (sơ đồ, ảnh chụp, minh họa…)",
         "qua_day": "Quá dày: cần hơn 40 dòng hoặc hơn 80 số", "mo": "Mờ, bị cắt, không đọc được trục"}


def sha(data: bytes | str) -> str:
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


def pick(queries: list[dict]) -> list[dict]:
    """Mọi biểu đồ là bằng chứng DUY NHẤT của ít nhất một claim, xếp theo sha256(seed + đường dẫn), chia đều các phần.
    Chỉ đọc loại và đường dẫn bằng chứng: không đọc nhãn, nội dung claim hay kết quả của model."""
    seen = {}
    for q in queries:
        items = evidence_items(q)
        if len(items) == 1 and items[0][0] == "chart":
            path = dataset_rel(items[0][2])
            seen.setdefault(path, {"image_path": path, "paper_id": q["paperid"], "item_id": items[0][1]})
    order = sorted(seen.values(), key=lambda r: sha(f"{SEED}:{r['image_path']}"))
    size = -(-len(order) // PARTS)
    return [{**r, "part": i // size + 1, "id": f"{i // size + 1}-{i % size + 1:02d}"} for i, r in enumerate(order)]


def sent_images(folder: Path | None) -> dict[str, Path]:
    """Ảnh lưu trong eval/compare của lượt trước, dùng khi máy này thiếu ảnh gốc. Ưu tiên bản nền trắng."""
    out: dict[str, Path] = {}
    if folder:
        for line in (folder / "claims.jsonl").read_text(encoding="utf-8").splitlines():
            for s in json.loads(line)["sources"]:
                img = s.get("image_white") or s.get("image")
                if s["type"] == "chart_image" and img:
                    out[s["image_path"]] = folder / img["file"]
    return out


def jpeg(path: Path) -> bytes:
    from PIL import Image

    from sciverx.verifier.white_background import on_white
    img = Image.open(path)
    img = on_white(img) or img.convert("RGB")      # ảnh trong suốt: nền trắng, để người đọc thấy chữ đen
    img.thumbnail((1800, 1800))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return buf.getvalue()


RULES = f"""<h2>Cách ghi</h2><ol>
<li><b>Chỉ nhìn ảnh và chú thích.</b> Không mở claim, đáp án, danh sách claim lỗi hay bảng do Qwen đọc.</li>
<li>Hàng đầu là tên cột: ô đầu là tên trục x hoặc nhóm, các ô sau là tên từng đường hoặc cột trong chú giải.</li>
<li>Mỗi hàng là một mốc trên trục x. Hình có nhiều khung thì thêm cột đầu tiên ghi tên khung.</li>
<li>Có số in trên hình thì chép đúng số đó. Không có thì ước lượng theo trục, mịn hơn vạch chia một bậc (vạch 0, 10, 20 thì ghi được 14).</li>
<li>Đường liền có nhiều điểm: chỉ đọc tại các mốc x <b>có ghi số</b> trên trục, và điểm được đánh dấu riêng.</li>
<li>Không đọc được một ô thì ghi <b>?</b>. Đừng đoán.</li>
<li>Chọn “Không ghi được” khi hình không có số liệu, quá mờ, hoặc cần hơn {MAX_ROWS} dòng hay hơn 80 số.</li></ol>
<p>Dán được bảng chép từ Excel: bấm vào một ô rồi Ctrl+V. Tên cột ghi đúng như trên hình (tiếng Anh).</p>"""
RULES_CHECK = """<h2>Cách kiểm</h2><ol><li>So <b>từng ô</b> với hình. Sai thì sửa thẳng vào ô.</li>
<li>Số ước lượng lệch dưới khoảng nửa vạch chia thì giữ nguyên.</li><li>Thấy hình thật ra không đọc được thì chọn “Không ghi được”.</li>
<li>Chỉ bấm “Đã kiểm” sau khi xem hết bảng. Không mở claim, đáp án hay bảng do Qwen đọc.</li></ol>"""

PAGE = """<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title><style>
*{box-sizing:border-box}body{font:16px/1.5 system-ui,sans-serif;margin:0;color:#1c1c1c;background:#f6f6f4}main{max-width:1240px;margin:0 auto;padding:16px}h1{font-size:26px}h2{font-size:20px;margin:0 0 6px}
#bar{position:sticky;top:0;z-index:2;background:#fff;border-bottom:1px solid #ccc;padding:8px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}input,select,button{font:inherit;border:1px solid #888;border-radius:6px;padding:5px 10px;background:#fff}
button{cursor:pointer}button.main{background:#1f4e8c;color:#fff;border-color:#1f4e8c}section{background:#fff;border:1px solid #ddd;border-radius:8px;padding:16px;margin:16px 0;scroll-margin-top:70px}section.done{border-left:6px solid #2e7d4f}
.cap{color:#444;overflow-wrap:anywhere}.fig{overflow:auto;max-height:600px;border:1px solid #ccc}.fig img{display:block;max-width:100%;max-height:596px;margin:auto;cursor:zoom-in}.fig.big{max-height:85vh}.fig.big img{max-width:none;max-height:none;cursor:zoom-out}
.t{overflow:auto;margin:12px 0}td{padding:0}td input{width:120px;border-radius:0;border-color:#bbb;padding:4px 6px}tr:first-child input{font-weight:600;background:#eef2f7}.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}.err{color:#a11}</style>
<div id="bar"><label>Tên bạn <input id="who" autocomplete="off"></label><span id="n" role="status"></span><button id="next">Tới hình chưa xong</button><button id="save" class="main">Tải file</button><span id="msg" class="err" role="alert"></span></div>
<main><h1>__TITLE__</h1><p>Tự lưu trong trình duyệt này. Làm xong bấm <b>Tải file</b> và gửi file đó lại.</p><section>__RULES__</section><div id="list"></div></main>
<script type="application/json" id="data">__DATA__</script><script>
const D=JSON.parse(document.getElementById("data").textContent),K="note-"+D.sheet,$=s=>document.querySelector(s),blank=()=>[["","",""],["","",""],["","",""],["","",""]];
let st={who:"",items:{}};try{st=Object.assign(st,JSON.parse(localStorage.getItem(K)||"{}"))}catch(e){}
const el=(t,p={},...c)=>{const e=Object.assign(document.createElement(t),p);e.append(...c);return e};
const clean=r=>{let x=r.map(a=>a.map(v=>v.trim()));x=x.filter(a=>a.some(v=>v));const w=x.length?Math.max(...x.map(a=>a.reduce((m,v,i)=>v?i+1:m,0))):0;return x.map(a=>a.slice(0,w))};
function bad(s){if(s.skip)return"";const r=clean(s.rows);if(r.length<2||r[0].length<2)return"Cần hàng tên cột, ít nhất một dòng số và hai cột.";if(r.length>D.max+1)return"Quá "+D.max+" dòng: chọn “Quá dày”.";
 if(!r.slice(1).some(a=>a.slice(1).some(v=>/\\d/.test(v))))return"Chưa có số nào.";return s.ok?"":(D.mode==="check"?"Chưa bấm “Đã kiểm”.":"Chưa bấm “Xong hình này”.")}
function keep(){try{localStorage.setItem(K,JSON.stringify(st))}catch(e){$("#msg").textContent="Không tự lưu được: đừng đóng trang trước khi tải file."}
 $("#n").textContent="Xong "+D.items.filter(i=>!bad(st.items[i.id])).length+"/"+D.items.length;D.items.forEach(i=>$("#i"+i.id).classList.toggle("done",!bad(st.items[i.id])))}
function draw(i,box){const s=st.items[i.id],tb=el("table");s.rows.forEach((r,y)=>{const tr=el("tr");r.forEach((v,x)=>{const c=el("input",{value:v,ariaLabel:"Hình "+i.id+" dòng "+(y+1)+" cột "+(x+1)});
  c.oninput=()=>{r[x]=c.value;s.ok=false;ok.checked=false;keep()};
  c.onpaste=e=>{const t=e.clipboardData.getData("text");if(!/[\\t\\n]/.test(t.trim()))return;e.preventDefault();t.replace(/\\r/g,"").replace(/\\n+$/,"").split("\\n").forEach((l,dy)=>l.split("\\t").forEach((w,dx)=>{while(s.rows.length<=y+dy)s.rows.push(s.rows[0].map(()=>""));while(s.rows[0].length<=x+dx)s.rows.forEach(q=>q.push(""));s.rows[y+dy][x+dx]=w.trim()}));s.ok=false;draw(i,box);keep()};
  tr.append(el("td",{},c))});tb.append(tr)});
 const b=(t,f)=>el("button",{type:"button",textContent:t,onclick:()=>{f();s.ok=false;draw(i,box);keep()}});
 const ok=el("input",{type:"checkbox",checked:s.ok}),err=el("span",{className:"err"});ok.onchange=()=>{s.ok=ok.checked;const m=s.ok?bad(s):"";err.textContent=m;if(m){s.ok=false;ok.checked=false}keep()};
 const sk=el("select",{ariaLabel:"Không ghi được hình "+i.id},el("option",{value:"",textContent:"Ghi được"}),...Object.entries(D.skips).map(([k,v])=>el("option",{value:k,textContent:"Không ghi được: "+v})));sk.value=s.skip;sk.onchange=()=>{s.skip=sk.value;draw(i,box);keep()};
 box.replaceChildren(el("div",{className:"row"},sk));if(!s.skip)box.append(el("div",{className:"t"},tb),el("div",{className:"row"},b("+ Dòng",()=>s.rows.push(s.rows[0].map(()=>""))),b("+ Cột",()=>s.rows.forEach(r=>r.push(""))),
  b("− Dòng cuối",()=>{if(s.rows.length>2)s.rows.pop()}),b("− Cột cuối",()=>{if(s.rows[0].length>2)s.rows.forEach(r=>r.pop())}),el("label",{},ok,D.mode==="check"?" Đã kiểm":" Xong hình này"),err))}
D.items.forEach(i=>{st.items[i.id]=st.items[i.id]||{rows:i.rows||blank(),skip:"",ok:false};const f=el("div",{className:"fig",title:"Bấm để phóng to"},el("img",{alt:"Biểu đồ "+i.id,src:"data:image/jpeg;base64,"+i.jpg}));f.onclick=()=>f.classList.toggle("big");
 const box=el("div");$("#list").append(el("section",{id:"i"+i.id},el("h2",{textContent:"Hình "+i.id}),el("p",{className:"cap",textContent:i.caption}),f,box));draw(i,box)});
$("#who").value=st.who;$("#who").oninput=e=>{st.who=e.target.value;keep()};
const go=()=>{const i=D.items.find(i=>bad(st.items[i.id]));if(i)$("#i"+i.id).scrollIntoView();return i};$("#next").onclick=()=>{$("#msg").textContent=go()?"":"Đã xong hết."};
$("#save").onclick=()=>{const w=st.who.trim();if(!w){$("#msg").textContent="Ghi tên bạn trước.";$("#who").focus();return}const i=go();if(i){$("#msg").textContent="Hình "+i.id+": "+bad(st.items[i.id]);return}
 const items={};D.items.forEach(i=>{const s=st.items[i.id];items[i.id]=s.skip?{skip:s.skip}:{rows:clean(s.rows)}});
 const a=el("a",{href:URL.createObjectURL(new Blob([JSON.stringify({sheet:D.sheet,mode:D.mode,part:D.part,who:w,items},null,1)],{type:"application/json"}))});
 a.download=(D.mode==="check"?"kiem":"ghi")+"_phan"+D.part+"_"+w.normalize("NFD").replace(/[\\u0300-\\u036f]/g,"").replace(/[đĐ]/g,"d").toLowerCase().replace(/[^a-z0-9]+/g,"-")+".json";a.click();$("#msg").textContent="Đã tải "+a.download};
keep();</script></html>"""


def render(mode: str, part: int, sheet: str, items: list[dict]) -> str:
    title = f"{'Kiểm bảng số' if mode == 'check' else 'Ghi số từ biểu đồ'}, phần {part}"
    data = json.dumps({"sheet": sheet, "mode": mode, "part": part, "max": MAX_ROWS, "skips": SKIPS, "items": items},
                      ensure_ascii=False).replace("<", "\\u003c")
    page = PAGE.replace("__TITLE__", html.escape(title)).replace("__RULES__", RULES_CHECK if mode == "check" else RULES)
    return page.replace("__DATA__", data)              # dữ liệu thay sau cùng


def to_table(rows: list[list[str]]) -> str:
    """Hàng/cột người ghi → bảng Markdown chuẩn hóa y như bảng do model đọc (chart_assist)."""
    cells = [[" ".join(str(c).replace("|", "/").split()) for c in r] for r in rows]
    table, _, err = parse_markdown_table("\n".join("| " + " | ".join(r) + " |" for r in cells), MAX_ROWS)
    if err or len(rows) - 1 > MAX_ROWS:
        raise ValueError(err or f"quá {MAX_ROWS} dòng")
    return table


def load_index(out: Path) -> dict:
    return json.loads((out / "danh_sach_hinh.json").read_text(encoding="utf-8"))


def sheet_id(mode: str, part: int, index: dict, written: dict | None = None) -> str:
    return sha(json.dumps([mode, part, index["sha256"], written], sort_keys=True))[:16]


def make(data_root: Path, out: Path, sent: Path | None) -> None:
    items = pick(json.loads((data_root / "valset.json").read_text(encoding="utf-8")))
    if (out / "danh_sach_hinh.json").exists() and load_index(out)["items"] != items:
        raise SystemExit(f"{out} đã có danh sách hình khác; đổi --out để không trộn phiếu")
    backup = sent_images(sent)
    src = {it["id"]: p if (p := data_root / it["image_path"]).exists() else backup.get(it["image_path"]) for it in items}
    missing = [it["image_path"] for it in items if src[it["id"]] is None]
    if missing:
        raise SystemExit(f"thiếu {len(missing)} ảnh, ví dụ {missing[0]}; thêm --sent hoặc tải đủ ảnh")
    out.mkdir(parents=True, exist_ok=True)
    index = {"seed": SEED, "sha256": sha(json.dumps(items, sort_keys=True)), "items": items}
    (out / "anh").mkdir(exist_ok=True)
    for it in items:
        (out / "anh" / f"{it['id']}.jpg").write_bytes(jpeg(src[it["id"]]))
        paper = load_paper(data_root, f"papers/{it['paper_id']}.json")
        index.setdefault("captions", {})[it["id"]] = paper["image_paths"].get(it["item_id"], {}).get("caption", "")
    (out / "danh_sach_hinh.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    for part in range(1, PARTS + 1):
        rows = page_items(out, index, part)
        (out / f"ghi_phan{part}.html").write_text(render("write", part, sheet_id("write", part, index), rows), encoding="utf-8")
        print(f"phần {part}: {len(rows)} hình → {out / f'ghi_phan{part}.html'}")


def page_items(out: Path, index: dict, part: int, only: dict | None = None) -> list[dict]:
    return [{"id": it["id"], "caption": index["captions"][it["id"]], "rows": (only or {}).get(it["id"]),
             "jpg": base64.b64encode((out / "anh" / f"{it['id']}.jpg").read_bytes()).decode()}
            for it in index["items"] if it["part"] == part and (only is None or it["id"] in only)]


def read_sheet(path: Path, index: dict) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("mode") not in ("write", "check") or not str(d.get("who", "")).strip():
        raise SystemExit(f"{path}: không phải file tải từ phiếu")
    if d["mode"] == "write":
        ids = {it["id"] for it in index["items"] if it["part"] == d["part"]}
        if d["sheet"] != sheet_id("write", d["part"], index) or set(d["items"]) != ids:
            raise SystemExit(f"{path}: không khớp danh sách hình hiện tại")
    for i, v in d["items"].items():
        if v.get("skip"):
            continue
        try:
            to_table(v["rows"])
        except ValueError as exc:
            raise SystemExit(f"{path}: hình {i}: {exc}") from exc
    return d


def written_rows(d: dict) -> dict[str, list]:
    return {i: v["rows"] for i, v in d["items"].items() if not v.get("skip")}


def check(out: Path, path: Path) -> Path:
    index = load_index(out)
    d = read_sheet(path, index)
    if d["mode"] != "write":
        raise SystemExit(f"{path}: cần file ghi_*.json")
    rows = written_rows(d)
    p = out / f"kiem_phan{d['part']}.html"
    p.write_text(render("check", d["part"], sheet_id("check", d["part"], index, rows), page_items(out, index, d["part"], rows)),
                 encoding="utf-8")
    print(f"{len(rows)} hình cần kiểm → {p}\nGửi cho người KHÁC {d['who']}.")
    return p


def cells_changed(a: str, b: str) -> int:
    x, y = ([ln.split("|") for ln in t.splitlines()] for t in (a, b))
    if len(x) != len(y) or any(len(p) != len(q) for p, q in zip(x, y)):
        return max(sum(map(len, x)), sum(map(len, y)))           # đổi hình dạng bảng: tính là đổi cả bảng
    return sum(c.strip() != d.strip() for p, q in zip(x, y) for c, d in zip(p, q))


def finish(out: Path, paths: list[Path], dest: Path) -> dict:
    index = load_index(out)
    got: dict[tuple[str, int], dict] = {}
    for p in paths:
        d = read_sheet(p, index)
        if got.setdefault((d["mode"], d["part"]), d) is not d:
            raise SystemExit(f"{p}: trùng phần {d['part']}")
    parts = sorted({part for _, part in got})
    if parts != list(range(1, len(parts) + 1)):
        raise SystemExit(f"phải làm các phần theo thứ tự từ 1, đang có {parts}")
    recs, skipped, changed = [], Counter(), 0
    where = {it["id"]: it for it in index["items"]}
    for part in parts:
        w, c = got.get(("write", part)), got.get(("check", part))
        if not w or not c:
            raise SystemExit(f"phần {part}: cần cả file ghi và file kiểm")
        rows = written_rows(w)
        if c["sheet"] != sheet_id("check", part, index, rows) or set(c["items"]) != set(rows):
            raise SystemExit(f"phần {part}: file kiểm không ứng với file ghi này")
        if w["who"].strip().casefold() == c["who"].strip().casefold():
            raise SystemExit(f"phần {part}: người kiểm phải khác người ghi")
        skipped.update(v["skip"] for v in [*w["items"].values(), *c["items"].values()] if v.get("skip"))
        for i in sorted(rows):
            if c["items"][i].get("skip"):
                continue
            old, new = to_table(rows[i]), to_table(c["items"][i]["rows"])
            n = cells_changed(old, new)
            changed += n > 0
            recs.append({"image_path": where[i]["image_path"], "sheet_id": i, "table": new, "cells_changed_by_checker": n})
    if not recs:
        raise SystemExit("không có bảng nào")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8", newline="\n")
    info = {"parts": parts, "tables": len(recs), "changed_by_checker": changed, "skipped": dict(skipped),
            "sha256": sha(dest.read_bytes())}
    print(f"{len(recs)} bảng từ phần {parts} → {dest}\nngười kiểm có sửa: {changed} bảng | bỏ: {dict(skipped)}\nsha256 {info['sha256']}")
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phép thử note đúng: phiếu ghi số, phiếu kiểm, bảng cuối")
    ap.add_argument("--out", type=Path, default=OUT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--data-root", type=Path, required=True)
    m.add_argument("--sent", type=Path, help="thư mục eval/compare của lượt trước, lấy ảnh máy này thiếu")
    sub.add_parser("check").add_argument("file", type=Path)
    f = sub.add_parser("finish")
    f.add_argument("files", type=Path, nargs="+")
    f.add_argument("--dest", type=Path, default=TABLES)
    a = ap.parse_args(argv)
    if a.cmd == "make":
        make(a.data_root, a.out, a.sent)
    elif a.cmd == "check":
        check(a.out, a.file)
    else:
        finish(a.out, a.files, a.dest)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
