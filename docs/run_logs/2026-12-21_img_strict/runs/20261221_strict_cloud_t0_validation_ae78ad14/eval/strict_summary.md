# IMG_STRICT: bảng phụ

Lượt chạy: `outputs/runs/20261221_strict_cloud_t0_validation_ae78ad14` · 922 claim (loại 78 chốt trước, 0 lỗi chạy) · pred_new, góc nhìn t0 (B0: b0)

## 1. Từng điều kiện

| Điều kiện | Accuracy | Entailed | Refuted | Balanced | Số "yes" | Không đọc được |
|---|---|---|---|---|---|---|
| B0 | 60.6 | 71.4 | 49.6 | 60.5 | 563 | 0 |
| IMG | 59.8 | 71.6 | 47.6 | 59.6 | 573 | 0 |
| IMG_STRICT | 60.8 | 67.5 | 54.0 | 60.7 | 524 | 3 |
| X5IC | 63.4 | 65.0 | 61.9 | 63.4 | 477 | 0 |

Số claim thật sự Entailed: 468 / 922.

## 2. Theo việc X5IC có ghi chú hay không

| Nhóm | n | IMG | IMG_STRICT | X5IC |
|---|---|---|---|---|
| X5IC có ghi chú | 857 | 59.7 | 60.7 | 63.7 |
| X5IC không ghi chú (= IMG) | 65 | 60.0 | 63.1 | 60.0 |

## 3. Lật "yes" của IMG thành "no"

| Điều kiện | IMG nói yes | Lật thành no | Lật đúng (claim Refuted) | Tỷ lệ lật đúng |
|---|---|---|---|---|
| IMG_STRICT | 573 | 162 | 85 | 52.5 |
| X5IC | 573 | 174 | 99 | 56.9 |

Lật ngẫu nhiên đúng 41.5% (tỷ lệ claim Refuted trong số IMG nói yes).

