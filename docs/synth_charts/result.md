# Biểu đồ tự vẽ: KHÔNG ĐẠT tiêu chí chính

Thiết kế, luật chấm và tiêu chí: `configs/experiments/synth_charts_t0.yaml`, commit `cc70a8c`, đã push trước khi chạy bộ chính.
Chạy một lần trên A40, chấm ngày 2026-12-31: Qwen2.5-VL-7B-Instruct (revision `cc594898`), T=0, 540 hình, cả 540 bảng tách được.

**Câu hỏi:** cùng bộ số, cùng hình, chỉ bỏ số in trên cột thì Qwen có đọc sai nhiều hơn hẳn không?

## Tỉ lệ ô đúng (lệch ≤ 2,5 điểm trên trục 0–100)

| Loại hình | 2 nhóm | 4 nhóm | 8 nhóm |
|---|---|---|---|
| Cột, có in số | 100% | 100% | 100% |
| Cột, không in số | 94,2% | 99,0% | 95,6% |
| Đường, không in số | 96,5% | 97,9% | 94,6% |

Với dung sai rộng 5 điểm, mọi loại hình đều đúng từ 99,4% trở lên.

## Kiểm định (60 bộ số)

| Phép so | Chênh | p | KTC 95% | Kết luận |
|---|---|---|---|---|
| **Chính:** cột có in − không in | **+3,7 điểm** | < 0,001 | [2,2; 5,7] | có thật nhưng dưới ngưỡng 10 điểm → **không đạt** |
| Phụ: 2 nhóm − 8 nhóm | −1,5 điểm | 1,0 (Holm) | [−5,4; 2,7] | không thấy khác biệt |
| Phụ: cột − đường | −0,1 điểm | 1,0 (Holm) | [−1,8; 1,7] | không thấy khác biệt |
| Phụ: ghi đúng nhóm cao hơn, chênh 20 − chênh 2 | +12,8 điểm | < 0,001 (Holm) | [7,8; 18,3] | chênh càng ít càng khó |

Điều kiện dùng được (bản có in số đúng ≥ 90%): đạt, 100%.

## Mô tả thêm, không kiểm định

Hai nhóm có giá trị khác nhau nhưng Qwen ghi bằng nhau, trên 180 cặp mỗi ô:

| Chênh thật | Cột, không in số | Đường, không in số |
|---|---|---|
| 2 điểm | 23 | 32 (thêm 2 cặp bị đảo ngược) |
| 5 điểm | 3 | 3 |
| 10 điểm | 1 | 0 |
| 20 điểm | 0 | 0 |

Khi không in số, 26% (cột) và 38% (đường) số Qwen ghi chia hết cho 5, trong khi không số thật nào chia hết cho 5: model có làm tròn.

## Kết luận được phép

- Trên biểu đồ tự vẽ đơn giản, Qwen đọc trục tốt cả khi không in số. Bỏ số in làm đọc kém đi, nhưng ít hơn mức đã chốt.
- Vì vậy riêng việc thiếu số in chưa đủ để giải thích chênh lệch trên 164 hình thật (khớp 95% khi có in số, 64% khi không).
  Hai con số đó được so với bản nháp do AI đọc, chưa có người kiểm.

## Không được kết luận

- Đã tìm ra nguyên nhân Qwen đọc sai trên hình thật. Trục log, nhiều khung, đường không có điểm, chữ nhỏ chưa được thử.
- Mức đọc đúng này cũng đúng cho hình trong bài báo, hay sửa bước đọc thì điểm kiểm chứng claim tăng.

Câu trả lời gốc không nằm trong repo; sha256 của `tra_loi.jsonl`:
`919fdaaf9b04fea320f9972f76b45f42d04d4d7df1786a1af9974d50a955bdcb`.
