# VERIFICATION_LOG

Ghi lại các giả định [CẦN KIỂM] của SPEC đã được kiểm trên dữ liệu thật và kết quả. Chỉ dùng **validation**; `testset.json` chưa được tải (SPEC 2.1, 5.4).

## Nguồn

| Thành phần | Phiên bản |
|---|---|
| Dataset `chengyewang/SciVer` (Hugging Face) | commit `5695ac384d247ae5df2a7b73568dc63d189296b0` (2025-06-19) |
| Code gốc `QDRhhhh/SciVer` (GitHub) | commit `0a97282dec3f500e0b10d12ea4d3b3eaf19993e3` (2025-07-24) |
| Tải về bằng | `scripts/download_sciver_val.py` (chỉ `valset.json`, paper JSON và ảnh của validation) |

## Audit D1–D8 (validation, `python -m sciverx audit`)

| # | Kết quả |
|---|---|
| D1 | `valset.json`, 1.000 claim (`testset.json` 2.000 claim, chưa mở) |
| D2 | Đủ mọi trường SPEC 5.1. Trường thêm: `paperid`, `request_id`, `origin_statement`, `perturbed_statement`, `perturbed_explanation`. **Ba trường cuối lộ nhãn**: `claim == origin_statement` ở 505 claim, `claim == perturbed_statement` ở 495 claim; `perturbed_explanation` giải thích vì sao claim sai. Ba trường này bị bỏ hoàn toàn ở `select.py`, không vào `ClaimInput` lẫn `GoldInfo`. `request_id` **không duy nhất** → `claim_id = "{split}-{vị trí trong file}"`. |
| D3 | `tables[id]` = `{table_html, capture}`. **Mọi bảng (2.590/2.590) có `table_html`** là LaTeXML của arXiv đúng phiên bản bài → bảng chuẩn G0 lấy thẳng từ dataset (`extractor=gold_json`), không cần tải HTML arXiv. |
| D4 | 405 bài, 2.590 bảng (6,4 bảng/bài), 10,5 biểu đồ/bài. Paper JSON có **mọi** bảng của bài. **Ảnh**: dataset chỉ có ảnh cho một phần bảng (mẫu 15 bài: 29/85 bảng có ảnh `images/{paperid}-Table{N}-1.png`), nhiều khả năng chỉ bảng từng làm bằng chứng. Paper JSON còn có các trường sinh ra khi gán nhãn (`extract_table_info`, `extract_figure_info`, `table_result`, `image_result`, `Chart`, `validation`) — liên kết câu ↔ item, **không** đưa vào kho M1. Chưa so số bảng với trang HTML arXiv. |
| D5 | 7.217 section, 614 section rỗng (tiêu đề cha). Nhãn `section` ghi tới cấp 1 (210), cấp 2 (783), cấp 3 (150) → chấm truy xuất văn bản ở mức section: section lá khớp section chuẩn khi trùng hoặc là tiểu mục của nó. |
| D6 | ID bảng là số (`"1"`, `"4"`); ID biểu đồ có thể là hình con (`"3(b)"`). Mọi `paperid` có phiên bản (`2411.03788v1`). |
| D7 | Theo trạng thái bằng chứng: `all_table` 291, `mixed` (bảng + biểu đồ) 194, `no_table` 515. Chọn mặc định 291 claim: analytical 117 (T59/F58), direct 108 (T51/F57), parallel 32 (T10/F22), sequential 34 (T20/F14). |
| D8 | 315 bảng bằng chứng duy nhất trên 213 bài; 41 bảng dùng chung bởi nhiều claim (83 claim). |

## Bảng HTML thật khác giả định của bản pilot

Kiểm trên toàn bộ 2.590 bảng của 405 bài:

- 142 bảng viết bằng `<span class="ltx_tabular">` (`ltx_tr`, `ltx_td`, `ltx_th`), span ghi bằng class `ltx_colspan_N` / `ltx_rowspan_N` → parser đọc cả hai dạng.
- 68 bảng có nhiều bảng con ngoài cùng (panel cạnh nhau) → xếp chồng theo chiều dọc, đưa vào danh sách kiểm tay.
- ~1.300 bảng không khai báo hàng tiêu đề (LaTeXML chỉ đánh `ltx_th_row` cho cột đầu) → đoán hàng tiêu đề bằng luật của bản pilot, dùng chung cho G và E.
- Chữ trong ô còn dấu vết tiền xử lý `###reference_b7###` → bỏ đi.
- Sau khi sửa: 2.555 bảng đọc được, 33 không có bảng HTML (ảnh hoặc rỗng), 2 bảng lỗi span.

## M1 trên 291 claim đã chọn

| Bước | Kết quả |
|---|---|
| sources | 213 bài, 1.327 bảng, 2.235 biểu đồ |
| gold (G0) | 1.307 `ok`, 20 `gold_unavailable`; 154 bảng vào `annotation/gold_audit.csv` (lỗi, nhiều phần, mẫu ngẫu nhiên phân tầng seed 2026) — **[DỪNG & HỎI] H2: chờ người kiểm tay** |
| normalize (G1) | 2.866 ô đổi: `na_token` 1.113, `plus_minus` 894, `thousands_separator` 635, `footnote_mark` 142, `percent_space` 49, `unicode_minus` 32, `ambiguous_separator` 3 |
| ảnh trong dataset | đủ 1.256/1.256 ảnh bằng chứng của validation (315/315 bảng bằng chứng của 291 claim có ảnh); nhưng chỉ 379/1.327 bảng của 213 bài có ảnh |
| E0 (Docling 2.150, PDF arXiv) | 1.327 bảng: **1.244 `ok`** (1.180 ghép theo nhãn caption, 64 theo trang), 83 `no_table_found` (51 Docling không thấy bảng, 32 không thấy caption trong PDF); 0 bảng mất chữ ở hàng tiêu đề sau khi bật cell matching (trước đó 238/1.220) |
| normalize (G1, E1) | 7.212 ô đổi: `plus_minus` 3.004, `na_token` 2.162, `thousands_separator` 1.246, `header_arrow_legend` 410, `footnote_mark` 225, `percent_space` 137, `unicode_minus` 32, `ambiguous_separator` 3 |
| quality (E1 so với G1, 1.225 bảng) | TEDS trung bình 0,76 (trung vị 0,87); TEDS-Struct 0,87 (0,976); precision số 0,82 (1,0); recall số 0,95 (1,0) |
| cellmap (E1↔G1) | 1.225 bảng; ô G không ánh xạ được 35.231/97.516 (36%) |
| units | G1: 10.174 đơn vị; E1: 9.986 đơn vị; dài nhất 384 word pieces (tokenizer `all-mpnet-base-v2`); chia ép G1/E1: hàng theo cột 87/71, ô theo từ 39/10, câu theo từ 4/4 — đều có trong `units_log.jsonl` |
| index | embedding `all-mpnet-base-v2` (CPU): G1 10.174 vector, E1 9.986 vector |
| PAIRED_RETR / PAIRED_ORACLE | 271 / 287 trên 291 claim |

## Chạy thử truy xuất (smoke, không dùng để báo cáo)

BM25 trên kho G1, 291 claim, `k_units = 50`: Hit@1 0,83 · Hit@3 0,96 · Recall@3 0,75 · VisualComplete@3 0,70 · TextRecall@3 0,78 · MRR 0,90. VisualComplete@3 của parallel/sequential chỉ ~0,47 (cần hai bảng). Dense và hybrid chưa chạy (cần torch + sentence-transformers).

## Kiểm tay H2: bảng chữ G1 so với ảnh (X1 bước 1)

- Phạm vi: 315 bảng bằng chứng của 291 claim bảng validation (không phải 154 dòng của
  `gold_audit.csv`, trong đó chỉ 29 là bảng bằng chứng). Dữ liệu prep ở commit `22fb519`.
- File kết quả: `h2_kiem_bang_chung.csv`, nhận 14/12/2026,
  sha256 `185d6e6e9f8c578ea23ef89cb3c32359429ca56decd172e39b0c8bda45d875b8` (không commit, lưu ngoài repo).
- Kết luận: Khớp 239, Sai 73, Sai nhẹ 2, Không kiểm được 1. Lỗi nhiều nhất: ô có công thức hoặc
  ký hiệu toán bị rỗng (`mat_so`, 46 bảng); dấu ± hoặc gạch nối khoảng bị mất làm hai số dính
  nhau (`dinh_pm` 6, `dinh_khoang` 2); bảng chữ là bảng khác (`sai_bang` 6); mất tiêu đề (7).
- Ca biên: claim 445 (`>1000` thành `1000`) và 191 (ảnh hỏng) loại; claim 683 (thừa `\hdashline`) giữ.
- Danh sách loại: `configs/experiments/x1_khoa_g1_t0_exclude.txt`, 72/291 claim, còn 219.
  Bản gốc T=0 (máy Khoa) đúng 74,3% trên claim bị loại, 76,5% trên claim giữ lại.
- Chưa làm rõ: 10 bảng ghi "Khớp" nhưng có số trong `table_html` mất ở bảng chữ (#9, 17, 18,
  19, 20, 22, 24, 29, 30, 34); cách kiểm "OCR/xem tay" chưa tách bảng nào xem tay.

## Nhiễu ở T=0 trên A40: so sánh A/A tự nhiên (lượt full val)

- Lượt `20261217_x1_cloud_full_t0_validation_82c77132` (A40, T=0). Ở 515 claim chỉ có biểu đồ, G1 và IMG
  nhận cùng prompt và cùng ảnh (G1 chỉ đổi bảng, nhóm này không có bảng; test
  `test_chart_only_claims_get_the_same_request_in_g1_and_img`).
- Kết quả: cùng kết luận 83,7% (84 claim đổi kết luận, 49 theo một chiều, 35 chiều kia), Δ −2,7 điểm,
  CI 95% [−6,4; +0,7], McNemar p = 0,16.
- Suy ra: khoảng 16% claim tự đổi kết luận giữa hai lần sinh ở T=0; độ lệch chuẩn của Δ do nhiễu khoảng
  ±1,8 điểm trên 515 claim, khoảng ±2,9 điểm trên 200 claim. Cùng mức với parity (code gốc chạy lại 20 claim:
  16/20 cùng kết luận trên A40, 17/20 trên máy Khoa).
- Dùng cho: PoT chép câu trả lời IMG khi request giống hệt (`pot.reuse_img`); điều kiện kèm theo CI thay
  ngưỡng cứng.
- **Chưa xác nhận trên file thật:** chưa đối chiếu `request_hash` của 515 claim giữa
  `G1/verifier_requests.jsonl` và `IMG/verifier_requests.jsonl` của lượt A40 (máy này không có hai file đó).

## PoT bậc 1 trên A40 (lượt chính thức, 18/12/2026)

- Lượt `20261218_pot_cloud_t0_validation_4f70558a`, commit `2000c87`, config `pot_cloud_t0.yaml`
  (485 claim có bảng, danh sách loại 78 claim sha256 `a43d516b…`, còn 407). A40, vLLM 0.9.0.1, T=0.
  Kết quả lưu ngoài repo: `pot_results/20261218_pot_A40/` (thiếu `verifier_requests.jsonl`, còn trên volume).
- Trước lượt chạy: prep 485 claim, bảng G1 khác `processed_full` 0 bảng; `STEP=check` token dài nhất 20.778
  (< 38.912), parity prompt và ảnh 485/485. IMG mới so với lượt 17/12: chỉ bảng 73,9 (72,5), bảng + biểu đồ
  58,8 (58,2), trong mức nhiễu.
- **Tiêu chí chính `POT_vs_IMG/pred_new`, t0, 407 claim:** IMG 68,6, POT 68,1, Δ −0,5, CI 95% [−3,9; +2,9],
  McNemar p = 0,89 (fixed 26, broke 28). **Không đạt.**
- **Điều kiện kèm (chốt trước):** claim đúng 75,9 → 69,0 (fixed 5, broke 19, p ≈ 0,007): **trượt**.
  Claim sai 61,3 → 67,2 (fixed 21, broke 9, p ≈ 0,04). Trên 177 claim được chèn kết quả tính: claim đúng
  76,5 → 59,3, claim sai 65,6 → 78,1.
- Đối chứng: POT so POT_NOEXEC Δ −0,2, CI [−3,6; +3,2]: chạy code không thêm giá trị đo được so với chỉ
  cho model xem code. **(Diễn giải này sai, xem mục "Sửa diễn giải về POT_NOEXEC và lượt tự sửa".)**
- Phễu: 398/485 claim có khung bảng; chạy được và có kết quả ngay lần đầu 167; tự sửa thử 231, cứu 22;
  chèn kết quả vào prompt 189/485 (39%); 296 claim dùng lại câu trả lời IMG. Lỗi code còn lại: LookupError
  104, SyntaxError 34, ValueError 24, TypeError 21, khác 26. Lượt viết code bị cắt ở 1.024 token: 52/398
  (35 lặp vòng, 11 code dài, 6 chép cả bảng); 48/52 sẽ chạy được nếu bỏ dòng cuối bị cắt (chưa làm).
- Phép tính: 161 claim có kết luận từ phép tính, đúng nhãn 100 (62%). Trên claim đúng chỉ 33/73 (45%),
  phép tính nói "refute" 40/73; trên claim sai 67/88 (76%). Khi IMG sai mà phép tính đúng (31), POT sửa
  được 20; khi IMG đúng mà phép tính sai (43), POT làm hỏng 15.
- Diễn giải: PoT làm model khắt khe hơn, giống G1. Điểm nghẽn là code của model so sai (tra nhầm ô, so quá
  chặt hoặc hiểu sai claim), không phải phép tính của Python.
- **Sai lệch và hạn chế phải ghi trong báo cáo:** prompt viết code chỉnh 4 vòng (v1 → v4) trên 20 claim
  thử của val (`x1_khoa_t0_parity_ids.txt`); `pot.repair: true` thêm sau khi chốt tiêu chí (đổi cách chạy,
  không đổi tiêu chí); một lượt T=0; claim `validation-767` của IMG bị cắt vì lặp "000…" (tính sai).
- Bước tiếp: kiểm tay 54 claim fixed/broke (`scripts/review_pot.py`) để tách nguyên nhân phép tính sai
  trước khi chọn thiết kế tiếp.

## Sửa sandbox PoT sau lượt A40 (chạy lại trên CPU, chưa có kết luận mới)

- Dựng lại prep 485 claim trên máy nhà: sha256 `gold.jsonl`, `claims_input.jsonl`, `tables/G1.jsonl` trùng
  với pod. `scripts/pot_replay_sandbox.py` chạy lại sandbox trên code model đã viết của lượt `…4f70558a`
  (lượt đầu và lượt tự sửa), không gọi model: bản code cũ cho lại đúng 189 claim có kết quả.
- Ba sửa ở sandbox: tra ô đổi chiều khi bảng xoay ngang (`swapped`), tìm hàng theo ô chữ duy nhất khi nhãn
  nằm ở cột khác (`row_by_text`), bỏ dòng cuối dở của code bị cắt ở 1.024 token (`n_cut_lines`). Kết quả
  chạy lại: 189 → 218 claim có kết quả (thêm 29, mất 0); SyntaxError 34 → 3; LookupError 104 → 98.
- Rủi ro: tra đổi chiều có thể lấy sai ô khi nhãn thật bị mất (vd `validation-305`, hàng "None" thành cột
  "None"); mọi ô tra theo cách này được ghi là khớp lỏng và hiện trong khối bằng chứng.
- Đây là sửa **sau khi đã thấy kết quả val**: chỉ là thí nghiệm khám phá, chưa đổi kết luận của lượt A40.
  Muốn biết ảnh hưởng tới độ chính xác phải chạy lại lượt 2 trên GPU; con số chính thức phải lấy trên test.
- Còn lại (cần đổi khung bảng, tức đổi prompt, phải chạy GPU mới đo được): tiêu đề cột mất (`C1`, `C2`),
  nhãn hàng mất (`R1`, `R2`), hàng tiêu đề nằm trong thân bảng, model gọi bảng không có (`T2`, `T3`).

## Claim sai bị sửa ở đâu (cho bậc 2, chỉ phân tích)

- 204 claim Refuted trong 407 claim có bảng (lượt `…4f70558a`). So `origin_statement` với claim theo từ
  (`sciverx.evaluation.perturbation`, `scripts/count_perturbations.py`); dùng đáp án của dataset, không đưa vào model.
- Loại sửa: đổi số 113 (55%), đổi cả số và chữ 73 (36%), chỉ đổi chữ 14 (7%: đảo hướng so sánh, đổi tên
  phương pháp), viết lại gần hết 4 (2%). **91% claim sai có ít nhất một con số bị đổi.**
- Vị trí: chỉ trong mệnh đề diễn giải (sau "suggesting", "indicating", "due to", "hence"…) 13 (6%), nhưng
  9/13 vẫn là đổi số hoặc đếm nằm trong mệnh đề đó; chỉ khoảng 2 claim đổi thuần ý diễn giải
  (`validation-981` global → local, `validation-908` null space → range).
- Độ chính xác theo loại: đổi số IMG 55,8 → POT 65,5; đổi cả số và chữ 69,9 → 71,2; chỉ đổi chữ 50,0 → 50,0.
- Hệ quả cho bậc 2: luật "ý diễn giải chỉ cần không bị bác bỏ" làm lọt nhiều nhất khoảng 13 claim sai (6%),
  thực tế khoảng 2–4; phần lớn sức nặng nằm ở kiểm số. Bộ phân loại dựa trên danh sách từ nối và so từ, chỉ
  ước lượng (đã xem tay các claim nhóm diễn giải).

## Kiểm 54 claim fixed/broke của lượt PoT A40 (Claude gợi ý, chưa có người xác nhận)

- Nguồn: `pot_a40_broke_claude.csv`, `pot_a40_fixed_claude.csv` (lưu ở `pot_results/20261218_pot_A40/review/`,
  ngoài git). Cả 54 ghi chú bắt đầu bằng "[Claude gợi ý]": nguyên nhân do Claude đề xuất khi đọc trang kiểm tay,
  **cần người xác nhận trước khi đưa vào luận văn**. Đã đối chiếu 11 claim (4, 18, 94, 202, 205, 260, 320, 557,
  653, 818, 980) với bảng G1 và `POT/pot_trace.jsonl`: ô đã tra, kết quả tính và phép so đều khớp ghi chú.
- Claim bị hỏng (28): B5 tính đúng nhưng model kết luận sai 9, B1 tra nhầm ô 7, B3 phép so không đúng điều claim
  nói 6, X nhãn dataset đáng ngờ 4, B2 so quá chặt 2. Trong đó claim đúng (19): B1 5, B3 4, B5 4, X 4, B2 2;
  claim sai (9): B5 5, B3 2, B1 2.
- Claim được sửa (26): F1 nhờ phép tính 19 (73%), F3 đúng do may 6, F2 nhờ lý do khác 1.
- Bảng G1 sai so với ảnh: 4/54 (569, 584, 747, 767); không claim nào có B4 là nguyên nhân chính.
- Nhãn đáng ngờ (4 claim Entailed, cả bốn có claim = `origin_statement`): 30 (ImageNet100 tăng 3,4 chứ không
  phải 3,1), 260 (0,073 chứ không phải 0,075), 341 (cột ChartQA bị gọi là "PDF page understanding"), 4 (EN+DE
  không làm BLEU giảm một nửa; dấu * trong bảng có thể giải thích). Bỏ 4 claim này, claim đúng vẫn là 5 sửa / 15
  hỏng, nên kết luận "PoT làm claim đúng tụt" giữ nguyên.
- Kết luận "computed" của chẩn đoán sai hướng ở 3/54 (202, 205, 818): luật "có False → refute, toàn True →
  support" không biết phép so được viết theo hướng của claim hay ngược lại. Số "phép tính đúng 62%" ở mục PoT
  A40 vì vậy chỉ là ước lượng; tiêu chí chính không bị ảnh hưởng (dùng kết luận của model).
- Không nguyên nhân nào áp đảo. B5: ở claim đúng, model bác vì phần diễn giải hoặc phần nằm ở biểu đồ không có
  trong bảng (109, 569, 783); ở claim sai, model vẫn nói yes dù phép tính đã bác (205, 653, 980). B2 và một phần B3
  là so không có dung sai, hoặc nhầm hiệu tuyệt đối với tương đối (18, 94, 320, 672). B1 có 3 claim mà số cần
  kiểm nằm ở biểu đồ, không ở bảng (517, 769, 931).
- Hệ quả cho bậc 2: code chỉ trả giá trị cho từng ý số; luật cố định so với dung sai và ra kết luận từng ý; ý diễn
  giải chỉ cần không bị bác bỏ. Thiết kế này nhắm B5, B2 và một phần B3, tức tối đa 17/24 claim bị hỏng (không
  tính X). Lỗi do số nằm ở biểu đồ cần bậc 3.

## Đo lại chẩn đoán PoT trên đủ 177 claim có kết quả tính (chỉ phân tích, không cần GPU)

- Dữ liệu: lượt `…4f70558a`, 177 claim POT tự sinh trong 407 claim có bảng. Script và kết quả trung gian:
  `pot_results/20261218_pot_A40/review/{near_miss,value_rule}.{py,json}` (ngoài git). Dùng đáp án chỉ để chấm.
- Claim đúng mà phép tính ra "bác" (40): 26 claim chỉ có boolean không đọc được (`"claim": false`,
  `"claim_true"`…, tức model tự phán trong code); 14 claim có phép so đọc được, trong đó 4 là so sát ngưỡng hoặc
  bằng đúng ngưỡng (4, 83, 94, 359), còn lại so sai đại lượng: hiệu tuyệt đối thay cho tương đối (18), phân số
  thay cho phần trăm (96, 836), sai dấu (540), giá trị 0 hoặc thiếu (855, 867), số nằm ở biểu đồ (769).
  **So quá chặt (B2) nhỏ trên toàn tập; lỗi chính là code kiểm sai điều claim nói (B3) hoặc giấu phán đoán.**
- Thử luật chỉ dựa trên giá trị, trên chính kết quả đã có:
  - "yes khi mọi con số trong claim đều có trong giá trị tra hoặc tính": 63,1% so với IMG 71,0% (claim đúng
    30,9%). Chỉ 31% claim đúng có đủ số; 108/159 số bị thiếu ở claim đúng không phải ô của bảng (số suy ra, hoặc
    lấy từ biểu đồ hay văn bản).
  - "giữ kết luận IMG, chỉ bác khi có phép so tường minh với một con số của claim và lệch rõ": 70,6% → 71,2%,
    claim đúng vẫn mất 7 (62 → 55), đúng các claim so sai đại lượng ở trên.
- Kết luận: đề xuất bậc 2 "code trả giá trị, luật so với dung sai" (trước đó ước tối đa 17/24 claim hỏng) **không
  được số liệu này ủng hộ**. Nút thắt là bước biến claim thành đúng đại lượng cần tính; luật quyết định đặt sau
  bước đó không sửa được. Phần chưa kiểm: prompt bậc 2 hỏi thẳng "số trong claim / ô / công thức" có thể tách ý
  tốt hơn prompt hiện tại, việc này cần GPU.
- Giới hạn: tách số trong claim bằng regex; phép thử "số suy ra từ hai ô" quá dễ khớp (claim sai cũng khớp nhiều)
  nên không dùng để kết luận.

## Sửa diễn giải về POT_NOEXEC và lượt tự sửa (19/12/2026)

- Trên 177 claim POT tự sinh (407 claim có bảng), POT và POT_NOEXEC đúng gần bằng nhau (69,5 so với 70,1; 25 và
  26 claim lệch mỗi bên, p = 1,0) nhưng **khác kết luận ở 51/177 claim (29%)**. Kết quả chạy code làm model nói "no"
  nhiều hơn: tỉ lệ "no" ở claim đúng 41% (NOEXEC 28%, IMG 22%), ở claim sai 78% (NOEXEC 70%, IMG 66%). Claim đúng:
  POT kém NOEXEC (7 so với 16, p = 0,09); claim sai: POT hơn (18 so với 10, p = 0,18).
- Vì vậy câu "chạy code không thêm giá trị so với chỉ cho xem code" ở mục PoT A40 là **sai**: kết quả chạy có làm
  model đổi kết luận, nhưng thắng ở claim sai và thua ở claim đúng gần bằng nhau nên tổng không đổi. Thêm code vào
  prompt (NOEXEC) đã đẩy về "no" một phần; chạy code đẩy thêm. Câu đúng: model **có** phản ứng với kết quả tính,
  nhưng kết quả tính sai đủ thường để phần lợi bị triệt tiêu.
- Lượt tự sửa: 146/231 lần (63%) model trả lại **đúng y** code cũ, trung vị độ giống 1,00, 198/231 giống từ 90% trở
  lên. Prompt sửa đã kèm thông báo lỗi và nhãn ứng viên, nên "đưa lỗi cụ thể" không phải cách sửa; giả thuyết còn
  lại (chưa thử): nhiệt độ > 0 cho riêng bước sửa, hoặc không đưa code cũ vào prompt sửa.

## Môi trường đã chạy

Windows 11, không GPU, `.venv` Python 3.12: torch 2.15.0+cpu, sentence-transformers 6.3.0, docling 2.150.0, transformers (tokenizer). Docling trên PDF: ~25–60 giây/bài trên CPU. API `DocumentConverter` + `PdfFormatOption`, `TableItem.caption_text`, `export_to_html`, `prov[0].page_no` đã chạy thật.

## Chưa kiểm

- Cấu hình GPU thật cho vLLM (`max_model_len`, bộ nhớ); M4 và verifier chưa chạy với Qwen (phần đánh giá giao cho người khác).
- Nhánh Docling trên ảnh (`source: image`) chưa chạy thật.
- B0 (code SciVer gốc) chưa chạy.
- So số bảng trong paper JSON với trang HTML arXiv.
