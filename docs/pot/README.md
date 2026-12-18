# PoT: log và chẩn đoán

Sau mỗi lượt chạy PoT (`STEP=g1`, `STEP=pot`), các file dưới đây cho biết **chậm ở đâu** và **hỏng ở đâu**.
`STEP=pot` tự chạy `python -m sciverx pot-diagnose` ở cuối (chỉ CPU, chạy lại bao nhiêu lần cũng được).

## File log

| File | Nội dung | Dùng để |
| --- | --- | --- |
| `logs/x1_cloud_<step>_*.log` | Toàn bộ màn hình: môi trường (GPU, vLLM, torch, transformers), sha256 dữ liệu prep, mỗi lô một dòng | Xem lại lượt chạy, lỗi sập |
| Màn hình / log, dưới mỗi dòng lô | **Mỗi claim một dòng** (`verifier.log_claims`: `all` mọi claim, `problems` chỉ claim có vấn đề, `none`): trạng thái, kết luận đọc được, token vào/ra, số lần thử, cờ lỗi/bị cắt/gần hết max_tokens/không đọc được kết luận, đuôi câu trả lời khi có vấn đề. Sau lượt viết code, mỗi claim một dòng `[pot sandbox]`: code chạy được không, lỗi, số ô tra, khớp lỏng (nhãn model viết → nhãn thật). Không in nhãn đúng/sai | Thấy ngay claim nào hỏng, trong lô nào |
| `<run_dir>/<điều kiện>/claims_log.jsonl` | Như dòng trên, cho mọi claim, dạng máy đọc được | Lọc sau khi chạy |
| `<run_dir>/<điều kiện>/timing.jsonl` | Mỗi lô một dòng: số request, giây, req/s, token vào/ra, token ra lớn nhất, số bị cắt, lỗi, ETA, bộ nhớ GPU | **Điểm nghẽn tốc độ**: lô chậm, câu trả lời quá dài, GPU gần đầy |
| `<run_dir>/manifest.json` | Config, commit, môi trường của lượt verify, số lỗi theo loại | Đối chiếu môi trường IMG với PoT |
| `<run_dir>/POT/code_outputs.jsonl` | Lượt 1: code model viết (nguyên văn) | Đọc code của claim hỏng |
| `<run_dir>/POT/pot_trace.jsonl` | Mỗi claim: code, chạy được không, kết quả, **ô đã tra** (nhãn hàng/cột thật, nhãn model viết, khớp chính xác hay lỏng), lỗi | Biết code tra ô nào, sai ở đâu |
| `<run_dir>/POT/pot_summary.json` | Đếm: có khung bảng, có code, chạy được, không rỗng, khớp lỏng, dùng lại câu trả lời IMG, thời gian từng lượt, môi trường có trùng IMG không | Kiểm nhanh sau lượt thử 20 claim |
| `<run_dir>/eval/pot_claims.csv` | **Một dòng mỗi claim**: nhóm, loại, nhãn, từng bước PoT, dự đoán và đúng/sai của IMG, POT, POT_NOEXEC, kết cục (fixed/broke), bước hỏng | Lọc, sắp xếp trong Excel; chọn claim để đọc tay |
| `<run_dir>/eval/pot_diagnostics.md` / `.json` | Phễu theo nhóm, POT sai ở bước nào, phép tính đúng không và model có theo không, tốc độ từng lượt | **Bản đọc nhanh** |
| `<run_dir>/eval/verdict_report.md` | So sánh thống kê (McNemar, CI) theo tiêu chí đã chốt | Kết luận chính |

Nhãn đúng/sai của claim chỉ xuất hiện trong `eval/` (bước chấm). Prompt, code, trace không bao giờ có nhãn.

## Đọc chẩn đoán: hỏng ở đâu thì sửa gì

Phễu cho mỗi claim: có khung bảng → model viết code → code chạy được → kết quả không rỗng → chèn vào prompt →
đổi kết luận so với IMG → fixed / broke. Bước nào tụt mạnh là điểm hỏng chính.

| Dấu hiệu trong `pot_diagnostics.md` | Nghĩa | Hướng sửa |
| --- | --- | --- |
| `has_table_frame` thấp | Nhiều bảng không dựng được khung | Bộ tách bảng G1, danh sách loại |
| `code` thấp | Model không viết code đúng định dạng | Prompt: ví dụ, nhắc chỉ trả một khối code |
| Nhiều `code_error:LookupError` | Model gọi sai tên hàng/cột | Tra ô theo giá trị, đưa nhãn rõ hơn vào prompt |
| Nhiều `code_error:ValueError` (ô không có số) | Tra trúng ô chữ, hoặc số dạng lạ | Cách tách số trong ô |
| `result_nonempty` thấp | Model hay trả `result = {}` | Ví dụ trong prompt theo loại claim |
| Nhiều `computation_wrong` | Code tra sai ô hoặc sai phép (xem `n_loose`, ô đã tra trong trace) | Khớp nhãn, ví dụ phép tính |
| Nhiều `model_ignored` | Phép tính đúng mà model kết luận khác | Cách trình bày khối bằng chứng; bậc 2 (luật quyết định) |
| `broke` nhiều ở nhóm `label=Entailed` | PoT làm model bác nhầm claim đúng | Xem khối bằng chứng của các claim đó |
| Khớp lỏng (`loose_matches`) có nhiều `broke` | Tra nhầm ô gây hại | Siết khớp nhãn |
| `truncated` > 0, `max_output_tokens` gần `max_tokens` | Câu trả lời bị cắt | Tăng `max_tokens` hoặc sửa prompt |
| `slowest_chunk_s` lớn hơn nhiều lô khác, `max_gpu_mem_mb` gần đầy | Ảnh lớn, prompt dài làm chậm hoặc sắp hết bộ nhớ | Giảm `chunk_size`, kiểm ảnh lớn |

Đọc tay: lọc `pot_claims.csv` theo `outcome_vs_img = broke` hoặc `pot_failure = model_ignored`, lấy `claim_id`,
rồi xem code và ô đã tra trong `pot_trace.jsonl`, câu trả lời trong `POT/verifier_outputs.jsonl`.

## Theo dõi trực tiếp từ máy nhà

Chạy ở máy nhà (Git Bash), từ thư mục gốc repo, sau khi pod đã có IP và cổng:

```bash
bash scripts/pod_watch.sh <IP> <CỔNG> --run pot_cloud_t0
```

- Chạy nền `scripts/pull_pod_logs.sh`: mỗi 60 giây kéo `logs/`, `outputs/runs/`, `outputs/b0_cloud/` và trạng thái
  pod (GPU, RAM, ổ đĩa, tiến trình) về `pod_logs/latest/`. Chỉ đọc trên pod.
- Mở `scripts/pod_dashboard.py`: bảng vẽ lại mỗi 5 giây gồm trạng thái pod, tiến độ từng bước kèm cảnh báo (lô chậm
  bất thường, câu bị cắt, lỗi, GPU/RAM gần đầy), sandbox PoT, claim có vấn đề mới nhất, các dòng cuối của log.
- Ctrl+C dừng cả hai; log đã kéo về vẫn còn. Xem lại không cần pod: `python scripts/pod_dashboard.py --once`.
- Bảng chỉ để xem. Điều khiển job vẫn làm trên pod (`tmux attach -t pot`).

## Kiểm tay claim fixed/broke

Sau một lượt PoT đã có `eval/pot_claims.csv`, tạo trang kiểm tay (chỉ cần CPU, cần dataset SciVer validation có ảnh):

```bash
python scripts/download_sciver_val.py --root data/raw/SciVer --images
python scripts/review_pot.py --run <thư mục lượt chạy> --data-root data/raw/SciVer --out outputs/pot_review/pot.html
```

- Mặc định lấy các claim fixed và broke so với IMG, không nằm trong danh sách loại, theo thứ tự: broke trên claim
  đúng, broke trên claim sai, fixed trên claim sai, fixed trên claim đúng. Thêm `--outcome broke` để chỉ lấy
  claim bị hỏng, `--include-excluded` để lấy cả claim bị loại.
- Mỗi claim: claim, ảnh, bảng chuẩn, code cuối cùng, các ô đã tra (model hỏi gì → ô thật, dòng vàng là khớp lỏng),
  kết quả tính, câu trả lời IMG và POT. Người kiểm chọn nguyên nhân (`B1`–`B5` cho claim bị hỏng, `F1`–`F3` cho
  claim sửa được, `X` khi nhãn có vấn đề), đánh dấu bảng G1 có đúng với ảnh không, rồi bấm "Tải CSV".
- Trang có nhãn và phần giải thích của dataset; chỉ dùng cho người kiểm.
