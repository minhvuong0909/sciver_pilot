# Kiểm tay lỗi của Original T=0 trên 291 claim bảng

`original_t0_errors.csv` liệt kê 70 claim bảng (validation, `table_only = 1`) mà lần
chạy Original T=0 của Khoa (code SciVer gốc, ảnh bảng, Qwen2.5-VL-7B, chấm `strict_v2`)
trả lời sai. Mỗi claim đã được gán một nhóm lỗi bằng cách đọc câu trả lời của model.
Lúc gán chưa có nội dung bảng, nên cần người kiểm lại bằng bảng gốc.

Cột: `idx` (vị trí trong `valset.json`), `category`, `claim_type`, `label`, `pred`,
`A_correct` / `E0_correct` (lần chạy A và E0 có trả đúng claim này không), `paperid`, `claim`.

## Các nhóm lỗi

| Nhóm | Số claim | Nghĩa | Hướng sửa |
| --- | --- | --- | --- |
| `E1_qua_chat_suy_luan` | 15 | Entailed → no: số đúng nhưng bác vì phần diễn giải "không nêu trực tiếp" | prompt / quy tắc quyết định |
| `E2_qua_chat_xap_xi` | 1 | Entailed → no: số gần đúng nhưng đòi khớp chính xác | M5 (dung sai) |
| `E3_hieu_sai_claim` | 3 | Entailed → no: hiểu sai claim | prompt |
| `E4_tinh_dem_sai` | 2 | Entailed → no: tính hoặc đếm sai | M5 / PoT |
| `E5_doc_sai_bang` | 16 | Entailed → no: đọc sai số hoặc không tìm thấy ô | G1 |
| `R1_thay_lech_van_yes` | 7 | Refuted → yes: thấy số lệch nhưng vẫn chấp nhận | M5 (dung sai) |
| `R2_tinh_so_sai` | 4 | Refuted → yes: tính hoặc so sánh sai | M5 / PoT |
| `R3_dem_sai` | 2 | Refuted → yes: đếm sai | G1 / PoT |
| `R4_nhan_dien_giai_sai` | 6 | Refuted → yes: chấp nhận diễn giải sai | prompt |
| `R5_lap_lai_so_cua_claim` | 14 | Refuted → yes: lặp lại số của claim, chưa rõ sai ở đâu | cần xem bảng |

## Cách kiểm

Không cần GPU. Từ thư mục gốc repo, trên máy đã có dataset (`data/raw/SciVer`):

```bash
python scripts/review_errors.py \
    --errors docs/error_review/original_t0_errors.csv \
    --responses <đường dẫn tới val_original_t0.csv> \
    --data-root data/raw/SciVer \
    --out outputs/error_review/original_t0.html
```

Mở file HTML bằng trình duyệt. Mỗi claim có ảnh bảng, bảng chuẩn (`table_html` của
dataset), claim, toàn văn câu trả lời (số được tô vàng) và nhóm đã gán. Với mỗi claim:

1. Xem bảng, tìm xem model sai ở đâu.
2. Chọn **Kết luận**: đồng ý nhóm đã gán, sai nhóm (chọn **Nhóm đúng**), hoặc nhãn dataset có vấn đề.
3. Ghi **Vị trí lỗi**, ví dụ "claim ghi 2975, bảng ghi 2975, model đọc thành 2875".
4. Với claim Refuted, tự tìm chỗ sai trước rồi mới mở mục "Đáp án của dataset"
   (`origin_statement`, `perturbed_explanation`).

Thứ tự trên trang: `R5` (14 claim) và `E5` (16 claim) trước, vì hai nhóm này cần bảng nhất.
Chỉ muốn kiểm hai nhóm đó thì thêm `--category R5_lap_lai_so_cua_claim --category E5_doc_sai_bang`.

Kết quả tự lưu trong trình duyệt. Kiểm xong bấm **Tải CSV kết quả kiểm** và gửi file
`error_review_result.csv` lại.

Trang có hiện các trường lộ nhãn của dataset. Chỉ dùng cho người kiểm, không đưa vào model.
