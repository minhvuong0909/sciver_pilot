# Báo cáo verifier

Lượt chạy: `outputs/runs/20261225_xmodel_internvl3_8b_t0_validation_be9b0414` · tham chiếu: **IMG**

## 1. Accuracy (pred_new; pred_old trong ngoặc)

| Điều kiện | t0 | TB 3 seed ± SD | Majority | B0 | % parse_error | % rỗng | % lỗi | % bị cắt |
|---|---|---|---|---|---|---|---|---|
| IMG | 62.2 (62.1) | — | — | — | 0.1 | 0.0 | 0.0 | 0.0 |
| X5IC | 65.1 (65.1) | — | — | — | 0.2 | 0.0 | 0.0 | 0.0 |

## 2. Theo loại claim và nhãn (pred_new, lượt chính)

| Điều kiện (lượt) | analytical | direct | parallel | sequential | Entailed | Refuted |
|---|---|---|---|---|---|---|
| IMG (t0) | 65.2 | 67.7 | 53.9 | 61.8 | 79.8 | 44.2 |
| X5IC (t0) | 69.1 | 64.9 | 61.2 | 64.9 | 74.3 | 55.8 |

### Theo loại bằng chứng (mọi claim, chưa trừ danh sách loại; pred_new, pred_old trong ngoặc)

| Điều kiện (lượt) | chart_only | table+chart | table_only |
|---|---|---|---|
| IMG (t0) | 58.8 (58.8) | 63.4 (63.4) | 67.4 (67.0) |
| X5IC (t0) | 63.1 (63.1) | 62.4 (62.4) | 70.4 (70.4) |

## 3. So với IMG trên cùng claim

Chấm chính: `pred_new` (strict_v2). Loại 0 claim có lỗi chạy ở bất kỳ điều kiện nào khỏi cả hai bên; cột 'Δ giữ lỗi' tính khi giữ các claim lỗi chạy (lỗi = sai). Phân tích chính loại thêm 78 claim chốt trước khi chạy (`eval.exclude_claims_file`, sha256 `a43d516b3615`, vd bảng chuẩn không đạt H2); dòng `/all_claims` tính trên mọi claim, chỉ để báo kèm.

| So sánh | Góc nhìn | n | Acc tham chiếu | Acc | Δ (điểm) | CI 95% (bootstrap theo bài) | McNemar p | Δ giữ lỗi | % cùng kết luận |
|---|---|---|---|---|---|---|---|---|---|
| X5IC_vs_IMG/pred_new | t0 | 922 | 62.3 | 64.9 | +2.6 | [-0.8, 6.3] | 0.1583 | +2.6 | 71.0 |
| X5IC_vs_IMG/pred_new/chart_only | t0 | 515 | 58.8 | 63.1 | +4.3 | [-0.2, 9.4] | 0.0945 | +4.3 | 69.1 |
| X5IC_vs_IMG/pred_new/chart_only/all_claims | t0 | 515 | 58.8 | 63.1 | +4.3 | [-0.2, 9.4] | 0.0945 | +4.3 | 69.1 |
| X5IC_vs_IMG/pred_new/table+chart | t0 | 188 | 63.3 | 62.2 | -1.1 | [-9.0, 6.4] | 0.8974 | -1.1 | 68.1 |
| X5IC_vs_IMG/pred_new/table+chart/all_claims | t0 | 194 | 63.4 | 62.4 | -1.0 | [-8.1, 5.9] | 0.8991 | -1.0 | 68.0 |
| X5IC_vs_IMG/pred_new/table_only | t0 | 219 | 69.4 | 71.2 | +1.8 | [-3.8, 7.6] | 0.6655 | +1.8 | 78.1 |
| X5IC_vs_IMG/pred_new/table_only/all_claims | t0 | 291 | 67.4 | 70.4 | +3.1 | [-1.4, 7.9] | 0.2892 | +3.1 | 80.4 |
| X5IC_vs_IMG/pred_new/label=Entailed | t0 | 468 | 81.0 | 74.4 | -6.6 | [-10.9, -2.6] | 0.0042 | -6.6 | 76.1 |
| X5IC_vs_IMG/pred_new/label=Refuted | t0 | 454 | 43.0 | 55.1 | +12.1 | [6.8, 17.1] | 0.0000 | +12.1 | 65.9 |
| X5IC_vs_IMG/pred_new/all_claims | t0 | 1000 | 62.2 | 65.1 | +2.9 | [-0.2, 5.9] | 0.0923 | +2.9 | 72.2 |
| X5IC_vs_IMG/pred_old | t0 | 922 | 62.4 | 65.0 | +2.6 | [-0.8, 6.3] | 0.1568 | +2.6 | 71.4 |
| X5IC_vs_IMG/pred_old/all_claims | t0 | 1000 | 62.1 | 65.1 | +3.0 | [0.0, 6.1] | 0.0796 | +3.0 | 72.6 |

Đọc: `A_vs_B`: B là tham chiếu, Δ > 0 nghĩa là A tốt hơn B. Chỉ coi là khác biệt khi CI không chứa 0 và p < 0,05. pred_old là cách chấm của paper; dùng để đối chiếu, không dùng kết luận.
