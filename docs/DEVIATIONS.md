# DEVIATIONS

Mọi khác biệt so với code gốc SciVer và so với SPEC (SPEC 2.7, 14.1-4).

## So với code gốc SciVer

| Điểm | Code gốc | Dự án này | Vì sao |
|---|---|---|---|
| Seed | `GENERATION_SEED=215` khai báo nhưng không truyền vào vLLM | Seed truyền thật vào `SamplingParams`; 3 lượt temperature 1.0 (seed 1/2/3) + 1 lượt temperature 0 | Tái lập được, đo độ ổn định (SPEC 8.1) |
| Chấm điểm | Entailed nếu `'yes' in response.lower()` | Báo cả `pred_old` (cách cũ, câu trả lời rỗng = sai) và `pred_new` = **bộ chấm chặt chung của nhóm `strict_v2`** (từ 01/12/2026, kế hoạch X1 bước 2b): kết luận CUỐI sau "final answer (is)" hoặc "answer", chấp nhận `:`, `**`, `_`, nháy, ngoặc, `$` và `Answer:`/`$ANSWER` lồng nhau; không đọc được → `None`, tính là sai. Trùng `strict_v2` trong `src/scoring.py` của repo capstone-project-experiment (Khoa). Bản trước bắt buộc `:` sau "answer" và không đọc `$NO$` | Cách cũ tính "eyes", "yes" trong lập luận là Entailed (SPEC 8.4); dùng chung một bộ chấm với baseline của Khoa |
| Đầu vào bảng | Chỉ ảnh | Thêm bảng văn bản G0/G1/E0/E1: khối `Table content (as text):` + chú thích bảng; prompt 1 và 3 đổi "image" → "table" theo `TEXT_MODE_EDITS` | RQ1 |
| Prompt | 4 prompt theo `claim_type` | Giữ nguyên ở S-oracle; thêm `unified_v1` / `unified_v1_numeric` cho các thiết lập không biết loại claim | SPEC 8.3 |
| Bằng chứng | Cho sẵn theo nhãn | Thêm S-retr, S-align4, S-align45 | RQ2, RQ3 |
| `max_model_len` | Mặc định của vLLM | 32768 (giảm nếu GPU không đủ, ghi vào VERIFICATION_LOG) | SPEC 8.1 — **chưa thử trên GPU**. Kiểm trước bằng `python -m sciverx count-tokens --config …` |
| `pred_old` với đầu ra rỗng | Mẫu rỗng sai ở cả hai nhãn (`if item["response"]`) | `pred_old("")` = `None` (tính sai), giống gốc | Trước đây pilot tính mẫu rỗng là đúng với nhãn Refuted |
| Trạng thái đầu ra | Không có | `VerifierOutput.status` ∈ `ok` / `parse_error` / `empty` / `error`; báo tỷ lệ trong `condition_summary.status_pct` | Tách lỗi kỹ thuật, đầu ra rỗng và lỗi định dạng |
| Retry | Không có (một lần gọi cả tập) | Lô lỗi → gửi lại từng request, tối đa `verifier.max_retries` (mặc định 1); số lần gọi ghi ở `attempts`, tổng retry ở manifest | Quy tắc cố định, áp dụng đều cho mọi cấu hình |
| Cách gửi cho vLLM | `llm.generate` cả tập trong một lần, template dựng bằng `AutoProcessor` | `llm.chat` theo lô `verifier.chunk_size` (mặc định 64), mỗi request một `SamplingParams` có seed riêng | Nhanh như gửi cả tập nhưng ghi ra đĩa sau mỗi lô. [CẦN KIỂM trên GPU] so chuỗi prompt và vài đầu ra với cách gửi từng câu |
| Chạy tiếp từ chỗ dừng | Không có (ngắt giữa chừng là mất cả điều kiện) | Chạy lại cùng lệnh (cùng `run_id`) bỏ qua (claim, lượt) đã có đầu ra không lỗi và cùng `request_hash`; mẫu `status=error` được chạy lại | Tránh tốn giờ GPU khi máy bị ngắt |
| Chịu sập engine (máy 16 GB) | Không có | Lỗi CUDA/driver làm chết engine (`device not ready`, OOM…) → ghi `crash_state.json`, thoát **mã 3**; `scripts/run_x1_khoa.sh` khởi động lại. Lô từng làm sập → lần sau chạy riêng từng claim; claim sập ≥ `max_alone_crashes` (2) lần khi chạy riêng → `status=error`, bỏ qua. Lỗi đầu vào (prompt quá dài) chỉ ghi lỗi claim đó | Cách làm của `run_full.py` (Khoa) đã vượt 30 lần sập ở Table 4. Claim lỗi bị loại khỏi cả hai bên khi so (kế hoạch X1 2d) |
| Môi trường máy Khoa | vLLM 0.9.0.1, không offload | `configs/experiments/x1_khoa_t1.yaml`: vLLM **0.10.2**, torch 2.8.0, transformers 4.56.1 (`requirements/gpu-sm120.txt`); `cpu_offload_gb` 7, `gpu_memory_utilization` 0,86, `max_num_seqs` 16, `max_model_len` 45.056; ép bật pinned memory trong WSL, phần đọc ảnh dùng SDPA; snapshot mô hình `cc594898…` | vLLM 0.9.0.1 không có kernel cho RTX 5070 Ti (sm_120). Cùng bộ tham số với E0/Table 4 của Khoa (E0 đã tái lập paper) |
| Temperature của X1 trên máy Khoa | 1.0, 1 lượt, không seed | **1.0, 3 seed** (1/2/3); mốc so là **E0 của Khoa** (code gốc, T=1.0, cùng máy) nhập bằng `b0-import` (`b0.raw_json`). Kiểm đối xứng ở mức model chạy riêng ở **T=0** với Original T=0 (`x1_khoa_t0_parity.yaml`) | Giữ temperature của paper; T=1 rất nhiễu (2 lần chạy code gốc chỉ trùng 55% kết luận) nên cần 3 seed và kiểm đối xứng phải làm ở T=0 |

## Prompt và hash

Hash = 16 ký tự đầu SHA-256 của nội dung template (prompt `_text` gồm cả `TEXT_MODE_EDITS`). Prompt 4 của SciVer giống hệt prompt 2 nên trùng hash. Đã so nguyên văn với `utils/constant.py` của repo gốc (commit `0a97282`).

| prompt_id | hash |
|---|---|
| `sciver_p1` | `c71f88b0664f3c53` |
| `sciver_p1_text` | `e149e8e061671a81` |
| `sciver_p2` | `4f15a22567ce6907` |
| `sciver_p2_text` | `9257b106a22a16f3` |
| `sciver_p3` | `a3ebd796e47ceae9` |
| `sciver_p3_text` | `05c1fa8e6b46c282` |
| `sciver_p4` | `4f15a22567ce6907` |
| `sciver_p4_text` | `9257b106a22a16f3` |
| `unified_v1` | `4e9d96fb8eb7e230` — **bản nháp, chờ duyệt (H5)** |
| `unified_v1_numeric` | `3eea2c1965b7f479` — **bản nháp, chờ duyệt (H5)** |
| `align_v1` | `cc50b9137c12613e` |

## Bảng và chuẩn hóa

- **Bảng chuẩn**: dataset đã có `tables[id].table_html` (LaTeXML đúng phiên bản bài) cho mọi bảng, nên luôn dùng `extractor=gold_json`; nhánh tải HTML arXiv của SPEC M1.2 bước 2 không cần dùng. `source_version` lấy từ hậu tố `vN` của `paperid`.
- **Bảng nhiều phần** (nhiều tabular ngoài cùng trong một figure): xếp chồng theo chiều dọc, đưa hết vào danh sách kiểm tay.
- **Hàng tiêu đề không khai báo**: đoán = các hàng trước hàng đầu tiên có ô số ở cột ≥ 1 (luật của bản pilot), dùng chung cho G và E.
- **TEDS**: viết lại so với bản pilot — cây dựng từ `cells` còn rowspan/colspan và có `thead`/`tbody`, thay vì lưới đã trải.
- **Luật chuẩn hóa** (thứ tự áp): tách ký hiệu chú thích → dấu trừ Unicode → khoảng trắng trước `%` → `±` → dấu nghìn → gắn lại `x [*]`; ô `–`, `—`, `-`, `n/a`, `na`, `NA` → `N/A`; mũi tên chỉ chú giải trong ô tiêu đề. Khác bản pilot: giữ ký hiệu chú thích và mũi tên thay vì xóa.
- **Chữ đậm**: mặc định không đưa vào văn bản (`include_bold=false`) vì Docling không cho biết chữ đậm (`bold=None`). Claim chứa từ trong `configs/format_terms.txt` được gắn cờ `format_dependent`.
- **Dấu vết tiền xử lý** `###reference_xx###` trong chữ ô bị bỏ. Từ 26/11/2026 cũng bị bỏ trong **đơn vị đoạn văn** của kho tìm kiếm (khoảng 52% đơn vị còn dính, theo đánh giá 25/11), vì nó làm nhiễu BM25/embedding và làm prompt S-retr dài thêm. `char_start`/`char_end` vẫn trỏ vào section text gốc. **Context của S-oracle không đổi** (vẫn nguyên văn như code SciVer) để giữ baseline. Phải chạy lại `units` và `index`.

## Truy xuất

- Khóa cha có tiền tố (`section:1`, `table:1`) vì ID section và ID bảng trùng nhau trong một bài.
- Section truy xuất được tính khớp section chuẩn khi trùng hoặc là tiểu mục của nó (nhãn ghi tới cấp 1–3, kho chia theo section lá).
- Ô bảng quá dài (cả đoạn văn trong một ô) được chia theo từ, mỗi phần lặp lại caption và tiêu đề.
- **Tùy chọn cải thiện truy xuất (X2b, mặc định tắt):** `m3.rrf_weights` (RRF có trọng số; SPEC dùng RRF 1:1), `m3.rerank` (cross-encoder chấm lại `top_n` đơn vị đầu), `m3.visual_slots` (giữ ≥ n bảng/biểu đồ trong top-k). Lý do: trên 1.000 claim validation, hybrid 1:1 kém BM25 (Recall@5 75,8 so với 79,8; VisualComplete@5 66,2 so với 75,1) vì dense yếu (Recall@5 64,0). Chỉ chọn biến thể trên phần chỉnh của validation, xác nhận trên phần xác nhận (hyper_parameter.md mục 8).
- **`max_parents` 3 → 5 (25/11/2026, tạm thời):** với 3 cha, chỉ 69% claim (291 claim G1, BM25) có đủ bảng chuẩn trong bằng chứng gửi cho model; parallel/sequential 44%/47% vì claim cần 2 bảng + đoạn văn. Với 5 cha: 80% (parallel 69%, sequential 65%), token bằng chứng TB 1.862 → 3.038, 18 claim chạm trần 6.000 token. Con số đo trên chính 291 claim dùng để quyết định, nên phải xác nhận trên phần xác nhận; chốt cuối cùng theo accuracy của verifier khi có GPU (chạy S-retr với 3 và 5). Biến thể `bm25-mp3` trong X2b giữ cấu hình cũ để so.
- **`visual_slots.k` mặc định = `max_parents`:** bản đầu đặt k = 5 khi model chỉ nhận 3 cha, nên bảng được giữ chỗ ở hạng 4–5 bị cắt (top-5 tăng 81% → 90% nhưng đủ bảng khi đến model vẫn 69%). `evaluate` nay báo thêm "đủ bảng khi đến model" (`delivered/…`, đọc `selection/*.jsonl`).
- **Bỏ rerank ms-marco khỏi X2b:** 66% đủ bảng khi đến model, kém BM25 (69%); model huấn luyện trên văn bản web, không đọc tốt bảng toàn số. Code `m3.rerank` vẫn giữ cho model khác.

## E0: Docling trên PDF arXiv

SPEC M1.3 chạy Docling trên **ảnh bảng**. Dataset chỉ có ảnh cho 379/1.327 bảng của các bài đã chọn (và gần như trùng với bảng làm bằng chứng), nên theo quyết định của nhóm (2026-11-13) E0 được lấy từ **PDF arXiv đúng phiên bản** của bài (`m1.docling.source: pdf`):

- Chỉ đưa vào Docling các trang có dòng caption "Table N" (tìm bằng lớp chữ của PDF) để chạy được trên CPU.
- **OCR tắt** khi đọc PDF (`do_ocr_pdf: false`) vì PDF arXiv đã có lớp chữ; OCR vẫn bật khi chạy trên ảnh.
- **Cell matching bật** khi đọc PDF (`do_cell_matching_pdf: true`), khác SPEC (`do_cell_matching=False`, đặt cho ảnh). Với thiết lập của SPEC, Docling để trống chữ ở hàng tiêu đề của 238/1.220 bảng; thử trên 27 bảng của 3 bài, bật lên làm TEDS tăng 0,571 → 0,777 và không còn bảng mất tiêu đề. Nhánh ảnh vẫn tắt như SPEC.
- Bảng Docling được ghép với `table_id` của dataset qua **nhãn in trên caption** lấy từ caption của dataset (ID của dataset đánh số liên tục, trong khi bảng phụ lục in là "Table C.1"; số La Mã được đổi sang số), hoặc theo trang khi chỉ còn đúng một bảng và một ID chưa ghép. Bảng không ghép được nằm trong kho với `status=no_table_found` và lý do trong `quality.reason`.
- Lớp chữ PDF nối độ lệch chuẩn viết dạng chỉ số dưới vào số chính (`83.20.3`); Docling không tách được, lỗi này được phản ánh trong TEDS và độ khớp số.
- Nhánh ảnh (`source: image`) vẫn giữ để so sánh trên các bảng có ảnh.

## Chỉ số dưới / trên trong ô

LaTeXML viết độ lệch chuẩn bằng `<sub>` (hoặc MathML `msub`). Chữ của ô ghi thành `78.9_{1.2}` (chỉ số trên không phải ký hiệu chú thích: `10^{-3}`) để không dính thành `78.91.2`; ký hiệu chú thích trong `<sup>` vẫn nối liền (`92.4*`).

## Môi trường

SPEC tách hai môi trường (`sciver` với vLLM, `docling`) để tránh xung đột torch. Máy phát triển (Windows, không GPU) không cài vLLM nên dùng **một** `.venv` Python 3.12 với torch 2.15 CPU, sentence-transformers 6.3, Docling 2.150. Trên máy GPU vẫn dùng hai môi trường theo `requirements/`.

## Trường dữ liệu bị loại

`origin_statement`, `perturbed_statement`, `perturbed_explanation` (lộ nhãn) và các trường gán nhãn của paper (`extract_table_info`, `extract_figure_info`, `table_result`, `image_result`, `Chart`, `validation`) không vào kho tài liệu hay model.

## Bảng dạng chữ thiếu hoặc lỗi trong G1 (X1 bước 1)

Một số bảng bằng chứng có `table_html` rỗng, mất hàng tiêu đề, chỉ là bảng con, hoặc không có bản ghi G0 (báo cáo 70 claim sai, mục 7.4: ví dụ claim 187, 486, 688, 825 không có G0). Ảnh của các bảng này vẫn đủ số, nên so G1 với Original (đưa ảnh) trên các claim đó là không công bằng với G1.

- Phòng thủ: nếu thiếu hẳn bản ghi bảng (bước gold vốn đã ghi bản ghi `gold_unavailable` cho bảng rỗng, nên với dữ liệu thật trường hợp này không xảy ra), `build_oracle` đưa `[EMPTY TABLE - extraction failed]` thay vì dừng cả lượt chạy.
- Mỗi dòng `verifier_outputs.jsonl` ghi `table_status` (trạng thái từng bảng chữ đã đưa model), để biết claim nào chạy với bảng rỗng.
- Phân tích chính của G1 loại các claim trong `eval.exclude_claims_file`. File này lập trước khi chạy G1: lọc tự động bằng `scripts/g1_exclude_candidates.py` (thiếu, status khác ok, rỗng, không có tiêu đề), rồi bổ sung sau khi kiểm tay H2. File phải được commit trước lượt chạy G1 (script dừng nếu chưa commit). sha256 của file được khóa vào `manifest.json` khi mở lượt chạy; `verify` và `report` từ chối nếu file đổi sau đó. File rỗng nhưng có khai báo vẫn được khóa và vẫn in dòng `/all_claims`.
- Báo cáo in thêm dòng `/all_claims` (mọi claim, chỉ loại claim lỗi chạy) để thấy bảng lỗi kéo G1 xuống bao nhiêu. Kết luận chỉ dùng dòng chính. Báo cáo tách `n_excluded_prereg` (chốt trước) và `n_excluded_error` (lỗi chạy).
- Không sửa tay bảng chữ cho phân tích chính. Nếu cần, làm thành một biến thể riêng ("G1 sửa tay").

## Tiêu chí X1 trên đủ val (x1_cloud_full_t0), chốt 17/12/2026 trước khi chạy IMG và G1

- **Đổi phép so chính** từ "G1 so B0" (`x1_cloud_g1_t0.yaml`) sang **"G1 so IMG" trên nhóm chỉ bảng**,
  đã loại danh sách H2 (219 claim). Lý do: G1 so B0 khác cả code lẫn dạng bảng; G1 so IMG chạy cùng máy,
  cùng code, cùng prompt, chỉ khác bảng là chữ hay ảnh. Chốt trước khi có kết quả IMG hay G1 nào.
  G1 so B0 trên đủ 1.000 claim vẫn báo kèm (dòng `/all_claims`), để đối chiếu với code gốc.
- **Bất lợi của việc loại claim:** bỏ claim có bảng chữ hỏng nghĩa là kết quả chính chỉ trả lời "bảng chữ
  có ích khi được chuyển đúng". Báo kèm dòng `/all_claims` theo từng nhóm (không loại claim nào).
- **`max_model_len` 49.152** (lượt 291 claim: 45.056): prompt dài nhất trên 1.000 claim khoảng 35.470 token,
  cộng `max_tokens` 10.240 vượt 45.056. Code gốc không đặt giới hạn này.
- **B0 nạp từ file đã chạy trên máy thuê**, không chạy lại bằng `STEP=b0` (hết RAM khi nạp cả 1.000 claim
  một lúc). Phải ghi môi trường của lượt B0 và đối chiếu với IMG, G1.
- **Danh sách loại 78 claim:** 72 claim H2 (chỉ bảng) + 6 claim bảng + biểu đồ bị gắn cờ tự động
  (rỗng hoặc không có tiêu đề). Nhóm bảng + biểu đồ chưa kiểm tay nên loại mọi bảng bị gắn cờ; ở nhóm chỉ
  bảng, claim no_header mà H2 ghi "Khớp" (193, 451, 489) được giữ.


## X5: M4 + M5 trên nền S-oracle (`x5_cloud_t0.yaml`)

| Điểm | SPEC / X1 | X5 | Vì sao |
|---|---|---|---|
| Nền bằng chứng của M4/M5 | S-align4/45 đứng trên bằng chứng do M3 tìm | Đứng trên S-oracle: ứng viên M4 là đúng các bảng bằng chứng mà code gốc đưa vào (`OracleEvidenceLocator.visual_items`), dạng chữ G1 | Dòng A (thêm khối BM25) không hơn Original (60,5 vs 61,4, p≈0,64) vì bằng chứng gốc đã có sẵn |
| Điều kiện | — | `X5` là một điều kiện verifier riêng (bảng chữ G1 + khối ghi chú), chạy cùng lượt với IMG và G1 | So X5 với G1 tách đúng phần đóng góp của khối ghi chú; so với IMG theo tiêu chí chung |
| Prompt | S-align dùng `unified_v1` / `unified_v1_numeric` | Giữ 4 prompt SciVer (`sciver_p*_text`), câu lệnh không đổi một chữ (test `test_prompt_instruction_unchanged_only_evidence_differs`) | Chỉ khác G1 ở phần bằng chứng |
| Vị trí kết quả M4/M5 | Khối "Numeric checks to consider" trong prompt `unified_v1_numeric` | Khối `Relevant table cells:` / `Computed from the table values above:` ngay dưới khối bảng chữ, trước prompt gốc | Như trên |
| Máy tính M5 | `computed` lấy mốc theo thứ tự ô: `v1 − v0`, `(v1 − v0) / v0` | Hiệu, thay đổi tương đối, tỉ số chỉ tính khi có ĐÚNG hai ô; luôn lấy lớn trừ nhỏ; thay đổi tương đối ghi theo cả hai mốc. Trung bình, tổng giữ máy tính M5. Thêm giá trị lớn nhất / nhỏ nhất của cột khi tập so sánh đầy đủ | Thứ tự ô do M4 trả về, không theo claim; tránh sai mốc hoặc sai dấu (lỗi kiểu claim 18, 672 ở PoT) |
| Nội dung khối ghi chú | — | Chỉ giá trị lấy từ bảng và phép tính trên chúng; không chép số hay câu của claim, không so với claim, không nói bên nào "tốt hơn", không kết luận | Không đưa đáp án vào đầu vào; tránh boolean tự đặt như ở PoT |
| Gọi M4 | `align_claim` từng claim | `align_claims`: mọi claim của một phần (`x5.chunk_size`) trong một lời gọi, lượt sau chỉ gửi lại claim lỗi; `align_claim` giữ nguyên hành vi | Tiết kiệm thời gian GPU |
| Chạy lại sau khi sập | — | Kết quả M4/M5 lưu ở `<run>/X5/x5_assist.jsonl` sau mỗi phần và được dùng lại, nên `request_hash` không đổi | M4 ở T=0 vẫn có thể dao động giữa các lần chạy (chẩn đoán parity 09/12/2026) |
| Đếm token (`count-tokens`) | — | Không có model nên không chạy M4: X5 được đếm như G1 (khối ghi chú vài trăm token) | `count-tokens` chạy trước khi nạp model |

## Tiêu chí parity X1 (bước 4b), sửa sau khi chạy

Kế hoạch ban đầu: IMG của pipeline ở T=0 phải trùng kết luận với Original T=0 (Table 4) ở ≥ 95% claim, vì cho rằng T=0 gần như tất định. Giả định này sai trên máy Khoa (vLLM 0.10.2, bf16, `cpu_offload_gb` 7).

- Lượt parity 20 claim (`configs/experiments/x1_khoa_t0_parity_ids.txt`, code `509f52f`): IMG trùng Table 4 ở 15/20, dưới ngưỡng.
- Khoa chạy lại chính code SciVer gốc (`run_full.py`, tham số Table 4, T=0) trên cùng 20 claim (repo của Khoa, commit `bb6a05f`, `results/x1_parity_diag/`): trùng Table 4 ở 17/20; không câu trả lời nào giống hệt từng ký tự; ba claim lệch là 104, 658, 683. Nghi do thành phần lô khác (Table 4 chạy lô 50 trên 1.000 claim, lần chạy lại một lô 20), chưa tách riêng yếu tố này.
- Vì code gốc tự nó không đạt 0,95, ngưỡng này bị bỏ. Tiêu chí mới (đầu `configs/experiments/x1_khoa_t0_parity.yaml`): (1) prompt chữ và ảnh trùng code gốc ở mọi claim (đã đạt 291/291); (2) không sập, không câu trả lời rỗng; (3) McNemar chính xác trên từng claim giữa "IMG lệch Table 4" và "lần chạy lại lệch Table 4", đạt khi p ≥ 0,05.
- Tiêu chí được đổi SAU khi thấy kết quả. Chọn phép so đối xứng (IMG lệch so với code gốc tự lệch, cùng mốc Table 4), không chọn "agree(IMG, lần chạy lại) ≥ agree(Table 4, lần chạy lại)" dù cách sau cũng đạt (18/20 ≥ 17/20), vì cách sau chọn mốc so có lợi cho pipeline.
- Kết quả theo README của Khoa: IMG lệch Table 4 ở 5 claim, gồm cả 3 claim của lần chạy lại, nên cặp lệch là 2 và 0, McNemar p = 0,5 → đạt. Chưa đối chiếu được từng claim của IMG vì thư mục run `20261209_x1_khoa_t0_parity_validation_2ee0064b` chưa được gửi; cần kiểm lại khi nhận.
- Hạn chế: n = 20 (khoảng tin cậy 95% của 17/20 là khoảng 62–97%), 15/20 claim là claim ảnh lớn nhất. Phép kiểm ở mức model chỉ bắt được lỗi thô; bằng chứng chính là đầu vào trùng code gốc.
- Hệ quả cho X1: ở T=0 vẫn có nhiễu giữa các lần chạy (ước lượng thô khoảng 15% claim đổi kết luận). McNemar G1 so với Original vẫn hợp lệ vì nhiễu đổi theo cả hai chiều, nhưng kém nhạy hơn; "chưa kết luận được" có khả năng cao hơn.
## X5I và bảng chữ có in đậm (`x5i_cloud_t0.yaml`)

| Điểm | Trước | Bây giờ | Vì sao |
|---|---|---|---|
| Điều kiện `X5I` | Khối ghi chú M4/M5 chỉ đi với bảng chữ (X5) | `X5I` = request IMG (ảnh bảng, prompt `sciver_p*` ảnh, không đổi một chữ) + cùng khối ghi chú, đặt ở đầu nội dung như X5 | X1: G1 thua IMG ở claim chỉ có bảng; X5I và IMG chỉ khác đúng khối ghi chú |
| M4 cho X5I | — | M4 chọn ô trên bảng chữ G1 như X5; X5 và X5I dùng chung `<run>/X5/x5_assist.jsonl` | M4 chạy một lần; hai điều kiện có cùng ghi chú nên so X5I với X5 chỉ khác ảnh hay chữ |
| `x5.only_matched` | Ghi chú cả khi M4 trả partial / ambiguous | `true`: chỉ chèn khi M4 trả "matched"; mặc định `false` (X5 cũ không đổi) | PoT A40: kết quả tính sai làm hỏng claim đúng |
| `verifier.reuse_identical` | Chỉ PoT chép câu trả lời IMG | Điều kiện bất kỳ chép câu trả lời của điều kiện nền khi request giống hệt (`reused_from` = tên nền); cấu hình `{X5I: IMG, X5: G1}` | Ở T=0 sinh lại chỉ thêm nhiễu (khoảng 16% claim tự đổi kết luận) |
| `verifier.text_bold` | Bảng chữ bỏ dấu in đậm (`include_bold=False`, để G và E công bằng) | `true`: ô đậm của bảng chữ (G1, X5) ghi `**giá trị**`; mặc định `false` | Ảnh bảng cho model thấy chữ đậm (thường là kết quả tốt nhất); so bảng chữ với ảnh thì bỏ dấu này là thiệt cho bảng chữ. Docling không có thông tin đậm (E*) nên không áp dụng cho so G với E |

## M4: bảng bỏ qua `sentence_ids` (sửa sau lượt `x5i_cloud_t0` 19/12/2026)

- Lượt `20261219_x5i_cloud_t0_validation_c630eadb`: M4 trả `parse_error` ở 459/485 claim, 1.351 lỗi "bảng không có sentence_ids". Mẫu JSON trong prompt `align_v1` có cả `"cell_ids"` lẫn `"sentence_ids": ["s0"]`; Qwen-7B chép nguyên cho cả bảng, và cách đọc cũ loại cả câu trả lời. Chỉ 20 claim có ghi chú, nên X5 ≈ G1 và X5I ≈ IMG trong lượt đó không nói gì về khối ghi chú.
- Sửa: với bảng, `sentence_ids` bị bỏ qua (ô vẫn được kiểm như cũ). Prompt M4 không đổi. `ALIGN_PARSER_VERSION = 2` được ghi vào cache `x5_assist.jsonl`; khi chạy lại cùng config, claim `parse_error` của bản cũ được gửi lại M4 một lần, claim khác giữ nguyên.
- Đây là sửa lỗi đọc đầu ra, phát hiện sau khi thấy kết quả lượt đó; tiêu chí trong `x5i_cloud_t0.yaml` giữ nguyên. Báo cáo phải ghi lượt chạy lại dùng lại IMG/G1 của phiên 19/12 và M4/X5/X5I sinh ở phiên sau.

## C1: số liệu đọc từ biểu đồ (`c1_cloud_t0.yaml`), lọc claim theo nhóm bằng chứng, ghi chú X5 bản 2

| Điểm | Trước | Bây giờ | Vì sao |
|---|---|---|---|
| Điều kiện `C1` | Biểu đồ luôn là ảnh, pipeline không xử lý | `C1` = request IMG (ảnh giữ nguyên, prompt `sciver_p*` không đổi một chữ) + khối "Data read from the chart image(s)" đặt ở đầu nội dung, như X5I | 709/1.000 claim val có biểu đồ, là nhóm điểm thấp nhất; DePlot (arXiv 2212.10505) đổi biểu đồ thành bảng rồi để LLM suy luận |
| Bước đọc biểu đồ (`sciverx.chart_assist`) | — | Qwen2.5-VL-7B, T=0, seed 0, mỗi ẢNH biểu đồ một lời gọi, KHÔNG thấy claim; trả bảng Markdown, kiểm có tiêu đề + dòng số liệu + ô số; cache `<run>/C1/chart_assist.jsonl` theo đường dẫn ảnh (`chart_prompt` = 1) | Không thấy claim nên bảng đọc ra không nghiêng theo claim; đọc hỏng thì không chèn gì, request giống hệt IMG và chép câu trả lời IMG |
| `selection.evidence_kinds` | Chọn claim theo `allow_mixed` / `include_no_table` lúc prep | Lọc thêm lúc verify / b0-import / count-tokens theo nhóm bằng chứng (`table_only`, `table+chart`, `chart_only`), đọc vị trí bằng chứng không label | Chạy C1 riêng trên 515 claim chỉ biểu đồ, dùng lại prep 1.000 claim có sẵn, không chạy lại prep |
| Ghi chú X5 bản 2 (`NOTES_VERSION = 2`) | In mọi ô M4 chọn, kể cả ô rỗng (`… = `) và ô không tiêu đề (`C /  = 2.03`); in `mean/sum of 1 values` | Bỏ ô rỗng và ô không có cả tiêu đề dòng lẫn cột; tiêu đề rỗng một phía thì chỉ in phía còn lại; phép trung bình/tổng cần ≥ 2 ô | Lượt `x5i_cloud_t0` chạy lại 19/12: 70/413 claim có ghi chú chứa dòng rỗng hoặc thiếu tiêu đề, 25 claim có phép tính trên 1 ô. Chỉ ảnh hưởng lượt chạy MỚI (cache `x5_assist.jsonl` cũ giữ ghi chú cũ); không dùng để chấm lại lượt 19/12 |
| Bỏ phiếu VOTE3 (`scripts/vote_check.py`) | — | Chỉ là phân tích trên kết quả có sẵn (không đổi pipeline): Yes khi ≥ 2/3 của IMG, X5, X5I nói Yes. Luật chốt 19/12/2026 11:20 UTC sau khi xem 291 claim chỉ bảng (khám phá: 76,3 vs B0 73,9, p 0,42); kiểm xác nhận trên 194 claim bảng + biểu đồ chưa xem | Lỗi của IMG và X5 khác nhau (bất đồng 91/291 claim); ghi rõ là ý tưởng sau khi xem dữ liệu |

## X5IC: pipeline cuối cho bước 5 (`final_cloud_t0.yaml`)

- `X5IC` = request IMG + ghi chú bảng của X5I (claim có bảng, M4 "matched") + số liệu biểu đồ của C1 (claim có biểu đồ), ghi chú bảng đứng trước. M4 ghi ở `<run>/X5IC/x5_assist.jsonl`, biểu đồ ở `<run>/X5IC/chart_assist.jsonl`. Claim không có khối nào chép câu trả lời IMG.
- Báo cáo thêm cặp `X5IC_vs_IMG` khi mốc (`eval.reference`) không phải IMG. Bước 5 lấy mốc là B0 (code gốc), vì câu hỏi là pipeline có hơn SciVer gốc trên đủ val không.
- Ghép sau khi đã thấy kết quả C1 và X5I trên val; không chỉnh tham số nào của hai khối theo kết quả đó. Lượt bước 5 vẫn là val (đã xem), nên số cho paper lấy từ test, chạy một lần.

## C1 bản 2 (`c1v2_cloud_t0.yaml`), sửa sau lượt `c1_cloud_t0` 19/12/2026

- Lượt `20261219_c1_cloud_t0_validation_458aeca8`: tiêu chí chính đạt (+5,6, p 0,024) nhưng điều kiện kèm trượt (Entailed −8,3, CI dưới 0).
- Chia 515 claim theo bài thành hai nửa, chốt TRƯỚC khi xem nhãn từng claim (`scripts/half_check.py`, 13:20 UTC). Chẩn đoán chỉ trên nửa A (250 claim): Entailed nửa A không tụt (67,7 → 70,7); trong 17 claim đúng bị bác có các trường hợp model coi giá trị đọc xấp xỉ là mâu thuẫn với số của claim. Bảng trông bịa không phải nguyên nhân (bỏ chúng chỉ làm mất claim sai được bắt), nên không lọc bảng.
- Bản 2: `c1.notes_version: 2` thêm "~" trước mỗi giá trị số; `c1.max_chart_tokens: 3072` đọc lại 70 ảnh bị cắt; `c1.reuse_cache` dùng lại bảng của lượt trước cho ảnh khác (cùng prompt đọc biểu đồ, T=0, không thấy claim). Prompt SciVer và prompt đọc biểu đồ không đổi.
- Kiểm trên nửa B (265 claim) theo tiêu chí trong config. Nửa A đã bị xem nên số trên nửa A và cả 515 claim chỉ là tham khảo.
- `half_check.py` tính câu không đọc được đáp án là SAI, như `verdict_report` (trước đây bỏ claim đó khỏi cả hai bên); chỉ bỏ claim lỗi chạy.

## X5IC_FIX, X5IC_ROUND, X5IC_FAKE, X5IC_ROUND_FAKE (`x5ic_7b_t0.yaml`)

Mọi bước dùng model vẫn do Qwen2.5-VL-7B làm. Ảnh đưa verifier và prompt SciVer không đổi.

| Điểm | X5IC | Bây giờ | Vì sao |
|---|---|---|---|
| `X5IC_FIX` | Đọc biểu đồ từ ảnh `convert("RGB")` (ảnh trong suốt thành nền đen), tối đa 1.536 token | Nền trắng cho ảnh bị nền đen (cùng luật `IMG_WHITE`), tối đa 3.072 token. Chỉ đọc lại ảnh nền đen và ảnh bị cắt; ảnh khác chép bảng của X5IC | Trục và chữ phải nhìn thấy mới đọc được. X5IC_FIX so X5IC gộp nền ảnh và giới hạn token |
| `X5IC_ROUND` | Ghi chú không dặn cách dùng; phép tính in thêm tối đa hai chữ số | Như X5IC_FIX, cùng ô và cùng bảng. Thêm lời dặn ở đầu khối ghi chú; hiệu, tổng, trung bình, tỉ số in kèm khoảng do làm tròn. Ô là số nguyên hoặc không phải số thập phân thuần thì không có khoảng | Model bác claim đúng vì lệch chữ số cuối hoặc vì không thấy số trong ghi chú. Prompt SciVer giữ nguyên để so được với B0 |
| `X5IC_FAKE` | — | Mỗi biểu đồ nhận bảng (do X5IC đọc) thuộc bài khác, cỡ gần nhất, mỗi bảng dùng một lần, seed 2026 | Đối chứng: model dùng nội dung số liệu hay chỉ phản ứng với việc có thêm chữ |
| `X5IC_ROUND_FAKE` | — | Như X5IC_ROUND (cùng lời dặn, cùng ghi chú bảng), nhưng tráo các bảng biểu đồ X5IC_ROUND dùng, cùng luật và seed | X5IC_ROUND có thêm lời dặn mà X5IC_FAKE không có; cần đối chứng cùng lời dặn để biết lợi ích đến từ số liệu |
| `verifier.reuse_identical` | Một điều kiện nền | Nhận danh sách nền theo thứ tự ưu tiên | Request không đổi thì chép câu trả lời, không sinh lại |
| Báo cáo | — | Thêm dòng `/has_chart` khi lượt chạy có `X5IC_FIX`; thêm cột d′; thêm dòng so từng X5IC* với B0 khi mốc là IMG | d′ phân biệt "nhận đúng tốt hơn" với "dễ dãi hơn" |

## IMG_WHITE: ảnh trong suốt đặt lên nền trắng (`img_white_t0.yaml`)

| Điểm | Trước | Bây giờ | Vì sao |
|---|---|---|---|
| Điều kiện `IMG_WHITE` | IMG và code SciVer gốc gọi `convert("RGB")`: phần trong suốt lấy màu bên dưới, thường là đen | `IMG_WHITE` = request IMG, nhưng ảnh bị ảnh hưởng được ghép lên nền trắng. IMG không đổi, vẫn khớp code gốc | Trục, số và chú giải màu đen biến mất trên nền đen; model và bước đọc biểu đồ không thể đọc được |
| Luật chọn ảnh | — | Ít nhất 2% điểm ảnh đổi độ sáng hơn 64/255 giữa hai cách (`verifier/white_background.py`). Chỉ nhìn điểm ảnh; ngưỡng chốt trước khi chạy bằng cách xem ảnh: các ảnh dưới 2% đã xem vẫn đọc được bình thường, chỉ khác viền chữ | Ảnh gần như không đổi thì giữ nguyên byte để không thêm nhiễu T=0 |
| `request_hash` | sha256 của file ảnh gốc | Ảnh nền trắng có hash riêng; ảnh khác giữ hash cũ | File gốc không đổi nên nếu không tách, `reuse_identical` sẽ chép nhầm câu trả lời của IMG |
| `selection.black_background_only` | — | Chỉ giữ claim có ít nhất một ảnh bị ảnh hưởng (không đọc nhãn) | Claim khác có request giống hệt IMG, chạy thêm chỉ tốn GPU |

Trên 1.075 ảnh có ở máy local: 76 ảnh bị, không có ảnh bảng nào, thuộc 77/922 claim (208 claim còn thiếu ảnh ở máy này, nên số trên máy thuê có thể cao hơn). `scripts/count_transparent_images.py` dùng luật khác (diện tích trong suốt ≥ 20%, ≥ 50% tối) nên đếm ra số khác.

## IMG_ZOOM: nền trắng rồi phóng to ảnh nhỏ (`img_zoom_t0.yaml`)

| Điểm | Trước | Bây giờ | Vì sao |
|---|---|---|---|
| Điều kiện `IMG_ZOOM` | IMG đưa ảnh đúng cỡ file (chỉ phóng ảnh có cạnh < 224 px) | Ảnh bị nền đen ghép lên nền trắng (luật `IMG_WHITE`), rồi ảnh nhỏ được phóng to bằng LANCZOS. Prompt, số ảnh, thứ tự giữ nguyên | Qwen2.5-VL chia ảnh thành ô 28×28 điểm ảnh; số nhỏ trên trục chỉ chiếm chưa tới một ô. Độ đúng của MLLM phụ thuộc kích thước vật cần nhìn (Zhang et al., ICLR 2025, arXiv 2502.17422) |
| Luật phóng | — | Hệ số = min(2, √(1.600.000 / số điểm ảnh)); chỉ phóng khi hệ số ≥ 1,25 (`verifier/zoom.py`). Chỉ nhìn kích thước ảnh, không nhìn claim hay nhãn; chốt trước khi chạy | Trần 1,6 MP (~2.040 token/ảnh) giữ prompt dài nhất dưới giới hạn; hệ số nhỏ đổi ảnh quá ít, chỉ thêm nhiễu T=0 |
| `request_hash` | — | Ảnh phóng có hash riêng gồm luật phóng (`ZOOM_TAG`); ảnh không đổi giữ hash cũ | Để `reuse_identical` chỉ chép câu trả lời khi model thật sự nhận cùng ảnh |
| `max_model_len` | 49.152 | 53.248 trong `img_zoom_t0.yaml` | Ảnh phóng thêm tối đa ~1.500 token/ảnh; `count-tokens` đếm theo ảnh đã phóng |
| Báo cáo | — | Thêm dòng `IMG_ZOOM_vs_IMG_WHITE` (chỉ khác việc phóng) | Tách tác dụng phóng to khỏi tác dụng đổi nền |

Lưu ý: bài ICLR 2025 thử trên model nhận ảnh độ phân giải thấp. Qwen2.5-VL đã nhận ảnh gần cỡ thật, nên phóng to chỉ là nội suy (không thêm thông tin); lợi ích với Qwen chưa có bằng chứng, đây là điều lượt chạy kiểm.

Kết quả lượt img_zoom_t0 (29/12, A40, 922 claim): IMG_ZOOM so IMG_WHITE −1,3 điểm, CI [−3,8; 1,3], p 0,38: tiêu chí chính
không đạt. Nhóm chỉ biểu đồ −4,1 (p 0,017, chỉ báo).

## IMG_NOCTX và hiệu chỉnh lệch yes (`img_noctx_calib_t0.yaml`)

| Điểm | Trước | Bây giờ | Vì sao |
|---|---|---|---|
| Điều kiện `IMG_NOCTX` | Ô `Context:` chứa các section cấp 1 có bằng chứng (như code gốc) | Ô `Context:` để trống; khung prompt, claim, caption, ảnh giữ nguyên | Hướng 1 của thầy (bớt từng đầu vào); SciClaimEval (arXiv 2602.07621): không kèm ngữ cảnh thường tốt hơn |
| `verifier.answer_logprobs` | Không xin logprobs | Xin top-k logprobs; lưu log p(yes), log p(no) ở token kết luận cuối (`answer_logprobs` trong verifier_outputs) | Cần điểm để hiệu chỉnh; không đổi token được sinh |
| `eval.calibrate` | — | Thêm điều kiện ảo `X_CAL`: cùng câu trả lời, kết luận = yes khi s − trung bình s (theo prompt_id, trên chính lô) > 0 (`verifier/calibration.py`) | Batch calibration (Zhou et al., ICLR 2024, arXiv 2309.17249), không dùng nhãn; IMG nói yes 613/1000 |
| Caption | — | Không bỏ | Prompt SciVer yêu cầu dựa vào "the image and the caption" |

