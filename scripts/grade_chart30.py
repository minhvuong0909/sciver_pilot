"""Phiếu chấm tay 30 biểu đồ: model nào đọc số đúng hơn? Chạy sau khi cả hai model đọc xong (scripts/run_chart30.sh).
Chỉ dùng CPU, chạy ở máy nào cũng được miễn có outputs/chart30 và outputs/chart30_runs.

    python scripts/grade_chart30.py make                          # phieu_cham.html + khoa_KHONG_MO.json
    python scripts/grade_chart30.py merge  cham_an.json cham_binh.json     # hai người lệch chỗ nào (không lộ model)
    python scripts/grade_chart30.py score  cham_an.json cham_binh.json --agreed cham_thong-nhat.json

Giấu tên: mỗi ảnh có bảng A và B, thứ tự xáo riêng từng ảnh; chỉ file khóa biết bảng nào của model nào. KHÔNG gửi file khóa
cho người chấm. `score` chỉ mở khóa khi hai người đã thống nhất mọi bảng, nên không ai sửa điểm sau khi biết tên model.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import random
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import read_chart30 as rc  # noqa: E402

GRADES = {"dung": "Đúng", "gan": "Gần đúng", "sai": "Sai"}
USABLE = ("dung", "gan")
# Cửa để đi tiếp sang lượt chính, chốt trước khi hai model đọc ảnh. Chỉ tính nhóm "gon"; nhóm "day_dac" báo kèm.
MIN_USABLE_GON = 8        # model mới: ít nhất 8/12 bảng đúng hoặc gần đúng
MIN_LEAD_GON = 4          # và số ảnh chỉ model mới dùng được nhiều hơn số ảnh chỉ model cũ dùng được ít nhất 4
SHEET, KEY, AGREE = "phieu_cham.html", "khoa_KHONG_MO.json", "phieu_thong_nhat.html"

RULES = """<h2>Cách chấm</h2>
<p>So từng bảng với ảnh. Bảng do máy đọc ra; bạn không cần biết máy nào.</p>
<table class="rules"><tr><th></th><th>Ảnh gọn</th><th>Ảnh dày đặc</th></tr>
<tr><th>Đúng</th><td>Mọi số khớp ảnh, đúng hàng và cột.</td><td>Đúng tên đường hoặc khung, đúng khoảng giá trị trên trục, đúng xu hướng.</td></tr>
<tr><th>Gần đúng</th><td>Đúng hàng và cột, số lệch nhỏ (dưới khoảng 10% độ dài trục), không có số bịa.</td><td>Đúng tên và xu hướng chính, chỉ sai một chi tiết nhỏ.</td></tr>
<tr><th>Sai</th><td colspan="2">Có số sai rõ, nhầm hàng hoặc cột, số tự bịa (ví dụ dãy số cách đều không có trên ảnh), hoặc bỏ mất hơn nửa số đường, cột hay khung.</td></tr></table>
<ul><li>Ô “?” hoặc ô trống là máy không đọc được, <b>không tính là sai</b>, trừ khi thiếu hơn nửa.</li>
<li>Bảng dài bị cắt ở 40 dòng. Phần bị cắt không tính là thiếu.</li>
<li>Hai bảng của một ảnh chấm độc lập: có thể cùng đúng hoặc cùng sai.</li>
<li>Chấm một mình, không bàn với người chấm kia. Phân vân thì chọn mức thấp hơn và ghi lý do.</li></ul>"""

PAGE = """<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title><style>
*{box-sizing:border-box}body{font:16px/1.5 system-ui,sans-serif;margin:0;color:#1c1c1c;background:#f6f6f4}
main{max-width:1240px;margin:0 auto;padding:16px}h1{font-size:26px;margin:16px 0 4px}h2{font-size:20px;margin:0 0 6px}h3{font-size:16px;margin:0 0 6px}
#bar{position:sticky;top:0;z-index:2;background:#fff;border-bottom:1px solid #ccc;padding:8px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
#bar input{font:inherit;padding:6px 8px;border:1px solid #888;border-radius:6px;width:180px}button{font:inherit;padding:6px 12px;border:1px solid #888;border-radius:6px;background:#fff;cursor:pointer}
button.main{background:#1f4e8c;color:#fff;border-color:#1f4e8c}section{background:#fff;border:1px solid #ddd;border-radius:8px;padding:16px;margin:16px 0;scroll-margin-top:64px}
.cap{color:#444;margin:0 0 8px;overflow-wrap:anywhere}.fig{overflow:auto;max-height:560px;border:1px solid #ccc;background:#fff}.fig img{display:block;max-width:100%;max-height:556px;margin:auto;cursor:zoom-in}
.fig.big{max-height:85vh}.fig.big img{max-width:none;max-height:none;cursor:zoom-out}.two{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:12px}@media(max-width:800px){.two{grid-template-columns:1fr}}
.card{border:1px solid #ccc;border-radius:8px;padding:10px;min-width:0}.t{overflow:auto;max-height:400px}.t table,.rules{border-collapse:collapse;font-size:14px}.t td,.t th,.rules td,.rules th{border:1px solid #bbb;padding:3px 8px;text-align:left;vertical-align:top}
.g{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0 6px}.g label{border:1px solid #888;border-radius:6px;padding:5px 12px;cursor:pointer}.g label:has(:checked){background:#1f4e8c;color:#fff;border-color:#1f4e8c}.g label:has(:focus-visible){outline:3px solid #e0a100}
.note{width:100%;font:inherit;padding:5px 8px;border:1px solid #aaa;border-radius:6px}.tag{font-size:14px;font-weight:400;border:1px solid #888;border-radius:99px;padding:1px 10px;margin-left:8px}.prev{background:#fff6d8;padding:6px 8px;border-radius:6px}</style>
<div id="bar"><label>Tên người chấm <input id="who" autocomplete="off"></label><span id="done" role="status"></span>
<button id="next">Tới bảng chưa chấm</button><button id="save" class="main">Tải file điểm</button><span id="msg" role="alert"></span></div>
<main><h1>__TITLE__</h1><p>__INTRO__ Điểm tự lưu trong trình duyệt này. Chấm xong bấm <b>Tải file điểm</b> và gửi file đó lại.</p>
<section>__RULES__</section>__ITEMS__</main>
<script>
const SHEET="__ID__",FIXED="__WHO__",K="chart30-"+SHEET,$=s=>document.querySelector(s),cards=[...document.querySelectorAll(".card[data-k]")];
let st={who:FIXED,g:{},n:{}};try{st=Object.assign(st,JSON.parse(localStorage.getItem(K)||"{}"))}catch(e){}
if(FIXED){st.who=FIXED;$("#who").readOnly=true}$("#who").value=st.who;
function keep(){try{localStorage.setItem(K,JSON.stringify(st))}catch(e){$("#msg").textContent="Trình duyệt không tự lưu được: đừng đóng trang trước khi tải file."}
 $("#done").textContent="Đã chấm "+cards.filter(c=>st.g[c.dataset.k]).length+"/"+cards.length+" bảng"}
cards.forEach(c=>{const k=c.dataset.k;c.querySelectorAll("input[type=radio]").forEach(r=>{r.checked=st.g[k]===r.value;r.onchange=()=>{st.g[k]=r.value;keep()}});
 const n=c.querySelector(".note");n.value=st.n[k]||"";n.oninput=()=>{st.n[k]=n.value;keep()}});
$("#who").oninput=e=>{st.who=e.target.value;keep()};
document.querySelectorAll(".fig").forEach(f=>f.onclick=()=>f.classList.toggle("big"));
function go(){const c=cards.find(c=>!st.g[c.dataset.k]);if(c){c.scrollIntoView({block:"center"});c.querySelector("input").focus({preventScroll:true})}return c}
$("#next").onclick=()=>{$("#msg").textContent=go()?"":"Đã chấm hết."};
$("#save").onclick=()=>{const w=st.who.trim();if(!w){$("#msg").textContent="Ghi tên người chấm trước.";$("#who").focus();return}
 if(cards.some(c=>!st.g[c.dataset.k])){$("#msg").textContent="Còn bảng chưa chấm.";go();return}
 const g={},n={};cards.forEach(c=>{const k=c.dataset.k;g[k]=st.g[k];if((st.n[k]||"").trim())n[k]=st.n[k].trim()});
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify({sheet:SHEET,grader:w,grades:g,notes:n},null,1)],{type:"application/json"}));
 a.download="cham_"+w.normalize("NFD").replace(/[\\u0300-\\u036f]/g,"").replace(/[đĐ]/g,"d").toLowerCase().replace(/[^a-z0-9]+/g,"-")+".json";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);$("#msg").textContent="Đã tải "+a.download};
keep();
</script></html>"""


def table_html(md: str) -> str:
    """Bảng Markdown đã chuẩn hóa (chart_assist.parse_markdown_table) → HTML; mọi chữ đều được escape."""
    rows, tail = [], ""
    for ln in md.splitlines():
        if not ln.startswith("|"):
            tail = f"<p>{html.escape(ln)}</p>"
        elif set(ln) - set("|-: "):
            rows.append([c.strip() for c in ln.strip()[1:-1].split("|")])
    out = "".join("<tr>" + "".join(f"<{t}>{html.escape(c)}</{t}>" for c in r) + "</tr>"
                  for i, r in enumerate(rows) for t in ("th" if i == 0 else "td",))
    return f'<div class="t"><table>{out}</table></div>{tail}'


def render(sheet: str, items: list[dict], title: str, intro: str, who: str = "") -> str:
    """items: id, group, caption, jpg (bytes), tables {"A": md, "B": md}, only (các khóa cần chấm), prev (điểm hai người)."""
    parts = []
    for it in items:
        cards = []
        for s in "AB":
            k, md = f"{it['id']}{s}", it["tables"][s]
            if not md:
                cards.append(f'<div class="card"><h3>Bảng {k}</h3><p>Máy không đưa ra được bảng. Không cần chấm.</p></div>')
                continue
            if k not in it["only"]:
                cards.append(f'<div class="card"><h3>Bảng {k}</h3>{table_html(md)}<p>Hai người đã cùng điểm. Không cần chấm lại.</p></div>')
                continue
            prev = "".join(f"<br>{html.escape(w)}: <b>{GRADES[g]}</b>{' – ' + html.escape(n) if n else ''}"
                           for w, g, n in it.get("prev", {}).get(k, []))
            radios = "".join(f'<label><input type="radio" name="g{k}" value="{v}"> {t}</label>' for v, t in GRADES.items())
            cards.append(f'<div class="card" data-k="{k}"><h3>Bảng {k}</h3>{table_html(md)}'
                         + (f'<p class="prev">Hai người đã chấm:{prev}</p>' if prev else "")
                         + f'<div class="g" role="radiogroup" aria-label="Điểm bảng {k}">{radios}</div>'
                           f'<input class="note" aria-label="Ghi chú bảng {k}" placeholder="Ghi chú (không bắt buộc)"></div>')
        group = "ảnh gọn" if it["group"] == "gon" else "ảnh dày đặc: chỉ chấm tên, trục, xu hướng"
        src = base64.b64encode(it["jpg"]).decode()
        parts.append(f'<section id="i{it["id"]}"><h2>Ảnh {it["id"]}<span class="tag">{group}</span></h2>'
                     f'<p class="cap">{html.escape(it["caption"])}</p><div class="fig" title="Bấm để phóng to">'
                     f'<img alt="Biểu đồ {it["id"]}" src="data:image/jpeg;base64,{src}"></div><div class="two">{"".join(cards)}</div></section>')
    page = PAGE
    for a, b in (("__TITLE__", html.escape(title)), ("__INTRO__", html.escape(intro)), ("__RULES__", RULES), ("__ID__", sheet),
                 ("__WHO__", who), ("__ITEMS__", "".join(parts))):       # nội dung từ dữ liệu thay sau cùng
        page = page.replace(a, b)
    return page


def load_both(out: Path, index: dict, old: str, new: str) -> dict[str, dict[int, dict]]:
    rc.compare(out, index, old, new)                    # dừng nếu hai lượt không cùng ảnh, prompt, thiết lập
    return {m: rc.load_run(out / m, index)[1] for m in (old, new)}


def usable_table(rec: dict) -> str:
    return rec["table"] if rec["status"] == "ok" else ""      # như pipeline: bảng bị cắt hoặc hỏng thì không dùng


def sheet_items(out: Path, index: dict, key: dict, runs: dict) -> list[dict]:
    items = []
    for it in index["items"]:
        tables = {s: usable_table(runs[key["order"][str(it["id"])][i]][it["id"]]) for i, s in enumerate("AB")}
        items.append({**it, "jpg": (out / "inputs" / it["jpg"]).read_bytes(), "tables": tables,
                      "only": {f"{it['id']}{s}" for s, md in tables.items() if md}})
    return items


def make(out: Path, index: dict, old: str, new: str) -> Path:
    d = out / "cham"
    if (d / KEY).exists():
        raise rc.Stop(f"{d / KEY} đã có: tạo lại sẽ xáo thứ tự khác và làm hỏng điểm đã chấm")
    runs, order, rnd = load_both(out, index, old, new), {}, random.Random(secrets.token_hex(16))
    ids = [it["id"] for it in index["items"]]
    flips = [i < len(ids) // 2 for i in range(len(ids))]      # mỗi model đứng ở A đúng một nửa số ảnh
    rnd.shuffle(flips)
    for i, f in zip(ids, flips):
        order[str(i)] = [new, old] if f else [old, new]
    key = {"sheet": secrets.token_hex(6), "old": old, "new": new, "order": order,
           "readings_sha256": {m: rc.sha((out / m / "readings.jsonl").read_bytes()) for m in (old, new)}}
    d.mkdir(parents=True, exist_ok=True)
    (d / SHEET).write_text(render(key["sheet"], sheet_items(out, index, key, runs), "Phiếu chấm 30 biểu đồ",
                                  "Mỗi ảnh có hai bảng do hai máy khác nhau đọc ra, thứ tự đã xáo."), encoding="utf-8")
    rc.write_json(d / KEY, key)
    print(f"\nGửi cho hai người chấm: {d / SHEET}\nGIỮ RIÊNG, không mở và không gửi: {d / KEY}")
    return d


def load_state(out: Path, index: dict) -> tuple[dict, list[dict]]:
    f = out / "cham" / KEY
    if not f.is_file():
        raise rc.Stop(f"không thấy {f}; chạy make trước")
    key = json.loads(f.read_text(encoding="utf-8"))
    runs = {m: rc.load_run(out / m, index)[1] for m in (key["old"], key["new"])}
    if any(rc.sha((out / m / "readings.jsonl").read_bytes()) != h for m, h in key["readings_sha256"].items()):
        raise rc.Stop("kết quả đọc ảnh đã đổi sau khi tạo phiếu")
    return key, sheet_items(out, index, key, runs)


def load_grades(path: Path, sheet: str, want: set[str]) -> dict:
    g = json.loads(path.read_text(encoding="utf-8-sig"))
    if g.get("sheet") != sheet:
        raise rc.Stop(f"{path} thuộc phiếu khác")
    if set(g["grades"]) != want or set(g["grades"].values()) - set(GRADES):
        raise rc.Stop(f"{path} thiếu, thừa hoặc sai điểm (cần {len(want)} bảng, có {len(g['grades'])})")
    return g


def two_graders(paths: list[Path], key: dict, items: list[dict]) -> tuple[dict, dict, list[str]]:
    want = set().union(*(it["only"] for it in items))
    a, b = (load_grades(p, key["sheet"], want) for p in paths)
    if a["grader"].strip().casefold() == b["grader"].strip().casefold():
        raise rc.Stop("hai file cùng một người chấm; cần hai người độc lập")
    return a, b, sorted((k for k in want if a["grades"][k] != b["grades"][k]), key=lambda k: (int(k[:-1]), k))


def kappa(x: list[str], y: list[str]) -> float | None:
    n = len(x)
    po = sum(p == q for p, q in zip(x, y)) / n
    pe = sum(x.count(g) * y.count(g) for g in GRADES) / n ** 2
    return None if pe == 1 else (po - pe) / (1 - pe)


def agreement(a: dict, b: dict) -> dict:
    ks = sorted(a["grades"])
    x, y = [a["grades"][k] for k in ks], [b["grades"][k] for k in ks]
    kp = kappa(x, y)
    return {"n_tables": len(ks), "same": sum(p == q for p, q in zip(x, y)), "kappa": None if kp is None else round(kp, 3)}


def merge(out: Path, index: dict, paths: list[Path]) -> list[str]:
    key, items = load_state(out, index)
    a, b, diff = two_graders(paths, key, items)
    ag = agreement(a, b)
    print(f"Cùng điểm {ag['same']}/{ag['n_tables']} bảng, kappa {ag['kappa']}")
    if not diff:
        print("Không lệch bảng nào: chạy score")
        return diff
    print("Lệch:", ", ".join(diff))
    left = [{**it, "only": it["only"] & set(diff),
             "prev": {k: [(g["grader"], g["grades"][k], g.get("notes", {}).get(k, "")) for g in (a, b)] for k in diff}}
            for it in items if it["only"] & set(diff)]
    f = out / "cham" / AGREE
    f.write_text(render(key["sheet"] + "-tn", left, "Phiếu thống nhất", "Chỉ gồm các bảng hai người chấm khác nhau. "
                        "Hai người cùng xem lại ảnh và chọn một điểm chung.", who="thong nhat"), encoding="utf-8")
    print(f"Hai người cùng mở {f}, chọn điểm chung rồi tải file, sau đó chạy score với --agreed")
    return diff


def score(out: Path, index: dict, paths: list[Path], agreed: Path | None) -> dict:
    key, items = load_state(out, index)
    a, b, diff = two_graders(paths, key, items)
    final = {k: g for k, g in a["grades"].items() if k not in diff}
    if diff:
        if agreed is None:
            raise rc.Stop(f"còn {len(diff)} bảng chưa thống nhất; chạy merge rồi thêm --agreed. Chưa mở tên model")
        final.update(load_grades(agreed, key["sheet"] + "-tn", set(diff))["grades"])
    old, new = key["old"], key["new"]
    per = [{"id": it["id"], "group": it["group"],
            **{m: final.get(f"{it['id']}{'AB'[key['order'][str(it['id'])].index(m)]}", "khong_bang") for m in (old, new)}}
           for it in items]
    res = {"old": old, "new": new, "graders": [a["grader"], b["grader"]], "agreement": agreement(a, b),
           "agreed_by_discussion": diff, "groups": {}, "per_image": per}
    for g in ("gon", "day_dac"):
        rows = [r for r in per if r["group"] == g]
        res["groups"][g] = {"n": len(rows), **{m: {lv: sum(r[m] == lv for r in rows) for lv in (*GRADES, "khong_bang")}
                                               for m in (old, new)},
                            "only_new_usable": sum(r[new] in USABLE and r[old] not in USABLE for r in rows),
                            "only_old_usable": sum(r[old] in USABLE and r[new] not in USABLE for r in rows)}
    x = res["groups"]["gon"]
    usable, lead = sum(x[new][lv] for lv in USABLE), x["only_new_usable"] - x["only_old_usable"]
    res["gate"] = {"usable_new": usable, "min_usable": MIN_USABLE_GON, "lead": lead, "min_lead": MIN_LEAD_GON,
                   "passed": usable >= MIN_USABLE_GON and lead >= MIN_LEAD_GON}
    rc.write_json(out / "cham" / "ket_qua.json", res)
    print(f"Hai người chấm: {a['grader']}, {b['grader']}; cùng điểm {res['agreement']['same']}/{res['agreement']['n_tables']}, "
          f"kappa {res['agreement']['kappa']}")
    for g, name in (("gon", "Ảnh gọn"), ("day_dac", "Ảnh dày đặc")):
        x = res["groups"][g]
        print(f"\n{name} ({x['n']} ảnh)")
        for m in (old, new):
            c = x[m]
            print(f"  {m:12} đúng {c['dung']}, gần đúng {c['gan']}, sai {c['sai']}, không có bảng {c['khong_bang']}")
        print(f"  chỉ {new} dùng được: {x['only_new_usable']}; chỉ {old} dùng được: {x['only_old_usable']}")
    print(f"\nCửa đi tiếp (ảnh gọn): {new} dùng được {usable} (cần ≥ {MIN_USABLE_GON}), hơn {old} {lead} ảnh (cần ≥ {MIN_LEAD_GON}) → "
          + ("ĐẠT" if res["gate"]["passed"] else "KHÔNG ĐẠT, không chạy lượt chính"))
    return res


def main(argv: list[str] | None = None) -> int:
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "outputs/chart30")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/chart30_runs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("make")
    p.add_argument("--old", choices=sorted(rc.MODELS), default="qwen25vl_7b")
    p.add_argument("--new", choices=sorted(rc.MODELS), default="qwen3vl_32b")
    for c in ("merge", "score"):
        p = sub.add_parser(c)
        p.add_argument("grades", type=Path, nargs=2)
    p.add_argument("--agreed", type=Path)
    a = ap.parse_args(argv)
    index = rc.check_inputs(a.out, rc.load_rows(a.data))
    if a.cmd == "make":
        make(a.out, index, a.old, a.new)
    elif a.cmd == "merge":
        merge(a.out, index, a.grades)
    else:
        score(a.out, index, a.grades, a.agreed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
