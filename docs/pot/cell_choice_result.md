# Luật "số vắng" (PoT v3, bước 1): KHÔNG ĐẠT

Luật, cách chia claim và tiêu chí: `configs/experiments/cell_choice.yaml`, commit `011a2e6`, đã push trước khi đo.
Đo một lần trên nửa test ngày 2026-12-31, không chạy lại model (câu trả lời chỉ ảnh lấy từ lượt 2026-12-29).

**Luật:** claim có số được hỏi mà không ô nào trong bảng khớp → "sai"; còn lại giữ câu trả lời của bản chỉ ảnh (IMG).

| Nhóm claim | Claim | IMG đúng | Luật đúng | Sửa / hỏng | Chênh | p | KTC 95% |
|---|---|---|---|---|---|---|---|
| dev, chỉ bảng (đã dùng để chỉnh luật) | 125 | 82 | 99 | 19 / 2 | +13,6 | 0,0002 | [7,0; 20,0] |
| **test, chỉ bảng (tiêu chí chính)** | 68 | 58 | 56 | **2 / 4** | **−2,9** | **0,69** | [−10,1; 3,1] |
| dev, bảng + biểu đồ | 98 | 50 | 54 | 23 / 19 | +4,1 | 0,64 | [−8,6; 17,5] |
| test, bảng + biểu đồ (phụ) | 60 | 47 | 30 | 1 / 18 | −28,3 | 0,0001 | [−41,3; −15,0] |

**Kết luận:** không thấy lợi trên claim chưa ai đọc. Kết quả tốt trên dev không lặp lại và không được dùng làm kết quả.

## Claim bị làm hỏng (test, chỉ bảng)

| Claim | Số "vắng" | Là gì |
|---|---|---|
| validation-35 | 51 | số mũ trong 10^51 |
| validation-291 | 3.0 | mức cài đặt "budget" |
| validation-295 | 97.4 | số trung bình, có vẻ do claim tự tính |
| validation-309 | 0.1% | tỉ lệ nhãn dùng để huấn luyện |

Sửa đúng: validation-657, validation-675.

## Hạn chế

- Luật được chỉnh trên dev (một vòng sửa luật và một lỗi code), nên số trên dev lạc quan.
- Hai nửa không tương đương: mọi claim đã đọc tay nằm ở dev, nơi IMG chỉ đúng 66%. Trên test, IMG đúng 85% và chỉ bỏ lọt
  6 claim sai, nên luật có tối đa 6 claim để sửa và phép đo có rất ít khả năng thấy lợi. Hạn chế này không được nêu trước khi đo.
- Nửa test đã bị xem. Không sửa luật rồi đo lại trên các claim này.

Bước tiếp theo dự kiến (Qwen chọn ô) phụ thuộc vào việc tín hiệu này giữ được, nên không làm.
