# Kết quả các lượt chạy, tính lại từ câu trả lời gốc

Tập validation của SciVer, 922 claim (1.000 trừ 78 claim trong danh sách loại chốt trước), T=0, A40.
Điểm lấy từ `verifier_outputs.jsonl` của từng lượt. Điểm và p tính lại bằng code riêng, khớp báo cáo của nhóm.
CI 95%: bootstrap theo bài, 4.000 lần (báo cáo của nhóm dùng 1.000 lần, nên có thể lệch nhẹ). p: McNemar chính xác.

## Lượt cũ (19/12 đến 25/12/2026)

| Bản | Model kết luận | Chung | Claim đúng | Claim sai | Không đọc được đáp án |
|---|---|---|---|---|---|
| Code gốc SciVer | Qwen2.5-VL-7B | 60,6 | 71,4 | 49,6 | 0 |
| Chỉ ảnh | Qwen2.5-VL-7B | 59,8 | 71,6 | 47,6 | 0 |
| Chỉ ảnh, thêm lời dặn kiểm tra kỹ | Qwen2.5-VL-7B | 60,8 | 67,5 | 54,0 | 3 |
| X5IC | Qwen2.5-VL-7B | 63,4 | 65,0 | 61,9 | 0 |
| Chỉ ảnh | Pixtral-12B | 64,9 | 86,5 | 42,5 | 21 |
| X5IC (note do Qwen-7B viết) | Pixtral-12B | 62,3 | 74,6 | 49,6 | 40 |
| Chỉ ảnh | InternVL3-8B | 62,3 | 81,0 | 43,0 | 1 |
| X5IC (note do Qwen-7B viết) | InternVL3-8B | 64,9 | 74,4 | 55,1 | 2 |

| So sánh | Chênh | CI 95% | p |
|---|---|---|---|
| X5IC so với code gốc (tiêu chí chính của lượt đó) | +2,8 | −0,8 đến +6,4 | 0,132 |
| X5IC so với chỉ ảnh | +3,7 | +0,3 đến +7,0 | 0,037 |
| X5IC so với chỉ ảnh có lời dặn | +2,6 | −1,2 đến +6,5 | 0,188 |
| Pixtral: X5IC so với chỉ ảnh | −2,6 | −5,9 đến +0,8 | 0,133 |
| InternVL3: X5IC so với chỉ ảnh | +2,6 | −0,9 đến +5,9 | 0,158 |

Thiết lập lượt X5IC 63,4% theo manifest: commit 37d4be9, ghi chú bản 1, 1.536 token đọc biểu đồ.

## Lượt x5ic_7b_t0 (PR #35, commit 828fdc5, 29/12/2026)

Đủ 1.000 claim cho cả 6 bản, không lỗi chạy. Điểm tính lại bằng code riêng trùng với cách chấm của nhóm ở mọi claim.
Code gốc SciVer không chạy lại, lấy từ lượt cũ.

| Bản | Chung | Claim đúng | Claim sai | Không đọc được đáp án |
|---|---|---|---|---|
| Code gốc SciVer (lượt cũ) | 60,6 | 71,4 | 49,6 | 0 |
| Chỉ ảnh (IMG) | 59,4 | 71,6 | 46,9 | 0 |
| X5IC | 62,6 | 64,1 | 61,0 | 1 |
| X5IC_FIX | 62,4 | 64,1 | 60,6 | 1 |
| X5IC_ROUND (bản cuối) | 61,1 | 61,5 | 60,6 | 2 |
| X5IC_FAKE (ghi chú giả của X5IC) | 62,0 | 67,3 | 56,6 | 1 |
| X5IC_ROUND_FAKE (ghi chú giả của bản cuối) | 62,6 | 71,4 | 53,5 | 1 |

### Tiêu chí chốt trước khi chạy

| Tiêu chí | Tập | Chênh | CI 95% | p | Đạt |
|---|---|---|---|---|---|
| Chính 1: bản cuối hơn chỉ ảnh | 922 | +1,6 | −1,9 đến +5,3 | 0,432 | Không |
| Chính 2: bản cuối hơn ghi chú giả | 703 có biểu đồ | −2,0 | −6,2 đến +2,3 | 0,393 | Không |
| ROUND hơn FIX | 922 | −1,3 | −4,7 đến +2,1 | 0,506 | Không |
| FIX hơn X5IC | 703 có biểu đồ | −0,3 | −2,0 đến +1,4 | 0,868 | Không |
| X5IC hơn ghi chú giả | 703 có biểu đồ | +0,7 | −3,5 đến +5,1 | 0,792 | Không |

Kết luận theo tiêu chí: chưa chứng minh được ghi chú số liệu có ích cho Qwen2.5-VL-7B.

### So sánh khác

| So sánh | Tập | Chênh | CI 95% | p |
|---|---|---|---|---|
| Bản cuối so với code gốc | 922 | +0,4 | −3,4 đến +4,4 | 0,868 |
| X5IC so với chỉ ảnh | 922 | +3,1 | −0,6 đến +6,7 | 0,095 |
| X5IC so với code gốc | 922 | +2,0 | −2,0 đến +5,9 | 0,318 |
| Ghi chú giả của X5IC so với chỉ ảnh | 922 | +2,6 | −0,9 đến +6,0 | 0,139 |
| Ghi chú giả của bản cuối so với chỉ ảnh | 703 có biểu đồ | +5,3 | +1,1 đến +9,3 | 0,011 |

Dòng cuối không nằm trong tiêu chí chốt trước, chỉ để tham khảo.

### Chạy lại so với lượt 19/12

- Chỉ ảnh: 59,8 thành 59,4; 29/922 claim đổi kết luận.
- X5IC: 63,4 thành 62,6; 108/922 claim đổi kết luận. Chênh với chỉ ảnh: +3,7 (p = 0,037) thành +3,1 (p = 0,095).

### Trục trặc

Bước xuất `eval/compare/claims.csv` lỗi giữa chừng (lỗi ghi CSV), nên file đó thiếu dòng. Báo cáo điểm được tạo xong trước lỗi này.
