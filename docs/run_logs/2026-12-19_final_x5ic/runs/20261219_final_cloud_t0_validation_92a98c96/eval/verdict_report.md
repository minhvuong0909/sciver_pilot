# Báo cáo verifier

Lượt chạy: `outputs/runs/20261219_final_cloud_t0_validation_92a98c96` · tham chiếu: **B0**

## 1. Accuracy (pred_new; pred_old trong ngoặc)

| Điều kiện | t0 | TB 3 seed ± SD | Majority | B0 | % parse_error | % rỗng | % lỗi | % bị cắt |
|---|---|---|---|---|---|---|---|---|
| B0 | — | — | — | 61.2 (61.3) | 0.1 | 0.0 | 0.0 | 0.0 |
| IMG | 60.8 (61.1) | — | — | — | 0.0 | 0.0 | 0.0 | 0.0 |
| X5IC | 63.8 (63.7) | — | — | — | 0.0 | 0.0 | 0.0 | 0.0 |

## 2. Theo loại claim và nhãn (pred_new, lượt chính)

| Điều kiện (lượt) | analytical | direct | parallel | sequential | Entailed | Refuted |
|---|---|---|---|---|---|---|
| B0 (b0) | 61.3 | 66.5 | 55.5 | 61.4 | 71.3 | 50.9 |
| IMG (t0) | 62.5 | 66.5 | 55.1 | 59.0 | 71.9 | 49.5 |
| X5IC (t0) | 64.5 | 67.7 | 59.2 | 63.7 | 65.1 | 62.4 |

### Theo loại bằng chứng (mọi claim, chưa trừ danh sách loại; pred_new, pred_old trong ngoặc)

| Điều kiện (lượt) | chart_only | table+chart | table_only |
|---|---|---|---|
| B0 (b0) | 55.7 (55.9) | 56.7 (56.7) | 73.9 (73.9) |
| IMG (t0) | 55.1 (55.5) | 58.2 (58.2) | 72.5 (72.9) |
| X5IC (t0) | 58.3 (58.3) | 64.4 (64.4) | 73.2 (72.9) |

## 3. So với B0 trên cùng claim

Chấm chính: `pred_new` (strict_v2). Loại 0 claim có lỗi chạy ở bất kỳ điều kiện nào khỏi cả hai bên; cột 'Δ giữ lỗi' tính khi giữ các claim lỗi chạy (lỗi = sai). Phân tích chính loại thêm 78 claim chốt trước khi chạy (`eval.exclude_claims_file`, sha256 `a43d516b3615`, vd bảng chuẩn không đạt H2); dòng `/all_claims` tính trên mọi claim, chỉ để báo kèm.

| So sánh | Góc nhìn | n | Acc tham chiếu | Acc | Δ (điểm) | CI 95% (bootstrap theo bài) | McNemar p | Δ giữ lỗi | % cùng kết luận |
|---|---|---|---|---|---|---|---|---|---|
| IMG_vs_B0/pred_new | b0~t0 | 922 | 60.6 | 59.8 | -0.9 | [-3.7, 1.8] | 0.5652 | -0.9 | 83.9 |
| IMG_vs_B0/pred_new/chart_only | b0~t0 | 515 | 55.7 | 55.1 | -0.6 | [-4.0, 3.2] | 0.8284 | -0.6 | 83.5 |
| IMG_vs_B0/pred_new/chart_only/all_claims | b0~t0 | 515 | 55.7 | 55.1 | -0.6 | [-4.0, 3.2] | 0.8284 | -0.6 | 83.5 |
| IMG_vs_B0/pred_new/table+chart | b0~t0 | 188 | 56.9 | 58.0 | +1.1 | [-4.3, 6.8] | 0.8555 | +1.1 | 84.0 |
| IMG_vs_B0/pred_new/table+chart/all_claims | b0~t0 | 194 | 56.7 | 58.2 | +1.5 | [-4.2, 7.7] | 0.7201 | +1.5 | 84.0 |
| IMG_vs_B0/pred_new/table_only | b0~t0 | 219 | 75.3 | 72.1 | -3.2 | [-7.8, 1.8] | 0.2962 | -3.2 | 84.9 |
| IMG_vs_B0/pred_new/table_only/all_claims | b0~t0 | 291 | 73.9 | 72.5 | -1.4 | [-5.9, 2.9] | 0.6440 | -1.4 | 85.6 |
| IMG_vs_B0/pred_new/label=Entailed | b0~t0 | 468 | 71.4 | 71.6 | +0.2 | [-3.7, 4.0] | 1.0000 | +0.2 | 84.4 |
| IMG_vs_B0/pred_new/label=Refuted | b0~t0 | 454 | 49.6 | 47.6 | -2.0 | [-6.1, 1.8] | 0.3557 | -2.0 | 83.5 |
| IMG_vs_B0/pred_new/all_claims | b0~t0 | 1000 | 61.2 | 60.8 | -0.4 | [-2.8, 2.0] | 0.8115 | -0.4 | 84.2 |
| IMG_vs_B0/pred_old | b0~t0 | 922 | 60.8 | 60.2 | -0.7 | [-3.6, 2.0] | 0.6812 | -0.7 | 83.9 |
| IMG_vs_B0/pred_old/all_claims | b0~t0 | 1000 | 61.3 | 61.1 | -0.2 | [-2.7, 2.1] | 0.9366 | -0.2 | 84.2 |
| X5IC_vs_B0/pred_new | b0~t0 | 922 | 60.6 | 63.4 | +2.8 | [-1.1, 6.9] | 0.1322 | +2.8 | 70.1 |
| X5IC_vs_B0/pred_new/chart_only | b0~t0 | 515 | 55.7 | 58.3 | +2.5 | [-2.3, 7.5] | 0.3413 | +2.5 | 69.1 |
| X5IC_vs_B0/pred_new/chart_only/all_claims | b0~t0 | 515 | 55.7 | 58.3 | +2.5 | [-2.3, 7.5] | 0.3413 | +2.5 | 69.1 |
| X5IC_vs_B0/pred_new/table+chart | b0~t0 | 188 | 56.9 | 63.3 | +6.4 | [-2.6, 15.2] | 0.1945 | +6.4 | 61.7 |
| X5IC_vs_B0/pred_new/table+chart/all_claims | b0~t0 | 194 | 56.7 | 64.4 | +7.7 | [-1.6, 17.0] | 0.1053 | +7.7 | 61.3 |
| X5IC_vs_B0/pred_new/table_only | b0~t0 | 219 | 75.3 | 75.8 | +0.5 | [-5.6, 6.8] | 1.0000 | +0.5 | 79.5 |
| X5IC_vs_B0/pred_new/table_only/all_claims | b0~t0 | 291 | 73.9 | 73.2 | -0.7 | [-5.8, 4.5] | 0.8974 | -0.7 | 79.4 |
| X5IC_vs_B0/pred_new/label=Entailed | b0~t0 | 468 | 71.4 | 65.0 | -6.4 | [-11.2, -1.7] | 0.0101 | -6.4 | 72.6 |
| X5IC_vs_B0/pred_new/label=Refuted | b0~t0 | 454 | 49.6 | 61.9 | +12.3 | [6.9, 17.6] | 0.0000 | +12.3 | 67.4 |
| X5IC_vs_B0/pred_new/all_claims | b0~t0 | 1000 | 61.2 | 63.8 | +2.6 | [-0.7, 6.1] | 0.1447 | +2.6 | 70.6 |
| X5IC_vs_B0/pred_old | b0~t0 | 922 | 60.8 | 63.4 | +2.6 | [-1.2, 6.6] | 0.1646 | +2.6 | 70.3 |
| X5IC_vs_B0/pred_old/all_claims | b0~t0 | 1000 | 61.3 | 63.7 | +2.4 | [-0.8, 5.9] | 0.1782 | +2.4 | 70.8 |
| X5IC_vs_IMG/pred_new | t0 | 922 | 59.8 | 63.4 | +3.7 | [0.2, 7.5] | 0.0374 | +3.7 | 72.7 |
| X5IC_vs_IMG/pred_new/chart_only | t0 | 515 | 55.1 | 58.3 | +3.1 | [-1.7, 8.0] | 0.2205 | +3.1 | 70.9 |
| X5IC_vs_IMG/pred_new/chart_only/all_claims | t0 | 515 | 55.1 | 58.3 | +3.1 | [-1.7, 8.0] | 0.2205 | +3.1 | 70.9 |
| X5IC_vs_IMG/pred_new/table+chart | t0 | 188 | 58.0 | 63.3 | +5.3 | [-2.7, 13.4] | 0.2370 | +5.3 | 69.1 |
| X5IC_vs_IMG/pred_new/table+chart/all_claims | t0 | 194 | 58.2 | 64.4 | +6.2 | [-2.1, 14.1] | 0.1550 | +6.2 | 69.1 |
| X5IC_vs_IMG/pred_new/table_only | t0 | 219 | 72.1 | 75.8 | +3.7 | [-2.6, 9.3] | 0.2912 | +3.7 | 79.9 |
| X5IC_vs_IMG/pred_new/table_only/all_claims | t0 | 291 | 72.5 | 73.2 | +0.7 | [-4.1, 5.4] | 0.8877 | +0.7 | 82.8 |
| X5IC_vs_IMG/pred_new/label=Entailed | t0 | 468 | 71.6 | 65.0 | -6.6 | [-11.1, -1.8] | 0.0057 | -6.6 | 74.6 |
| X5IC_vs_IMG/pred_new/label=Refuted | t0 | 454 | 47.6 | 61.9 | +14.3 | [9.7, 18.9] | 0.0000 | +14.3 | 70.7 |
| X5IC_vs_IMG/pred_new/all_claims | t0 | 1000 | 60.8 | 63.8 | +3.0 | [-0.1, 6.3] | 0.0719 | +3.0 | 74.0 |
| X5IC_vs_IMG/pred_old | t0 | 922 | 60.2 | 63.4 | +3.3 | [-0.2, 7.0] | 0.0675 | +3.3 | 72.7 |
| X5IC_vs_IMG/pred_old/all_claims | t0 | 1000 | 61.1 | 63.7 | +2.6 | [-0.5, 6.0] | 0.1209 | +2.6 | 74.0 |

Đọc: `A_vs_B`: B là tham chiếu, Δ > 0 nghĩa là A tốt hơn B. Chỉ coi là khác biệt khi CI không chứa 0 và p < 0,05. pred_old là cách chấm của paper; dùng để đối chiếu, không dùng kết luận.
