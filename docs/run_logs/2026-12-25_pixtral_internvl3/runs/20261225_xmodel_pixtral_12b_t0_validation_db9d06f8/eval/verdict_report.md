# Báo cáo verifier

Lượt chạy: `outputs/runs/20261225_xmodel_pixtral_12b_t0_validation_db9d06f8` · tham chiếu: **IMG**

## 1. Accuracy (pred_new; pred_old trong ngoặc)

| Điều kiện | t0 | TB 3 seed ± SD | Majority | B0 | % parse_error | % rỗng | % lỗi | % bị cắt |
|---|---|---|---|---|---|---|---|---|
| IMG | 64.9 (67.2) | — | — | — | 2.4 | 0.0 | 0.0 | 0.0 |
| X5IC | 62.0 (64.6) | — | — | — | 4.3 | 0.0 | 0.0 | 0.0 |

## 2. Theo loại claim và nhãn (pred_new, lượt chính)

| Điều kiện (lượt) | analytical | direct | parallel | sequential | Entailed | Refuted |
|---|---|---|---|---|---|---|
| IMG (t0) | 66.8 | 69.4 | 58.0 | 65.3 | 86.3 | 43.0 |
| X5IC (t0) | 62.5 | 64.9 | 53.9 | 66.5 | 74.5 | 49.3 |

### Theo loại bằng chứng (mọi claim, chưa trừ danh sách loại; pred_new, pred_old trong ngoặc)

| Điều kiện (lượt) | chart_only | table+chart | table_only |
|---|---|---|---|
| IMG (t0) | 62.3 (63.3) | 60.8 (66.0) | 72.2 (74.9) |
| X5IC (t0) | 58.1 (60.0) | 64.4 (69.1) | 67.4 (69.8) |

## 3. So với IMG trên cùng claim

Chấm chính: `pred_new` (strict_v2). Loại 0 claim có lỗi chạy ở bất kỳ điều kiện nào khỏi cả hai bên; cột 'Δ giữ lỗi' tính khi giữ các claim lỗi chạy (lỗi = sai). Phân tích chính loại thêm 78 claim chốt trước khi chạy (`eval.exclude_claims_file`, sha256 `a43d516b3615`, vd bảng chuẩn không đạt H2); dòng `/all_claims` tính trên mọi claim, chỉ để báo kèm.

| So sánh | Góc nhìn | n | Acc tham chiếu | Acc | Δ (điểm) | CI 95% (bootstrap theo bài) | McNemar p | Δ giữ lỗi | % cùng kết luận |
|---|---|---|---|---|---|---|---|---|---|
| X5IC_vs_IMG/pred_new | t0 | 922 | 64.9 | 62.3 | -2.6 | [-6.1, 0.8] | 0.1325 | -2.6 | 72.7 |
| X5IC_vs_IMG/pred_new/chart_only | t0 | 515 | 62.3 | 58.1 | -4.3 | [-9.0, 0.4] | 0.0714 | -4.3 | 71.8 |
| X5IC_vs_IMG/pred_new/chart_only/all_claims | t0 | 515 | 62.3 | 58.1 | -4.3 | [-9.0, 0.4] | 0.0714 | -4.3 | 71.8 |
| X5IC_vs_IMG/pred_new/table+chart | t0 | 188 | 60.6 | 65.4 | +4.8 | [-3.6, 13.4] | 0.2806 | +4.8 | 67.6 |
| X5IC_vs_IMG/pred_new/table+chart/all_claims | t0 | 194 | 60.8 | 64.4 | +3.6 | [-4.0, 12.0] | 0.4270 | +3.6 | 67.5 |
| X5IC_vs_IMG/pred_new/table_only | t0 | 219 | 74.4 | 69.4 | -5.0 | [-10.6, 0.9] | 0.1263 | -5.0 | 79.0 |
| X5IC_vs_IMG/pred_new/table_only/all_claims | t0 | 291 | 72.2 | 67.4 | -4.8 | [-10.1, 0.3] | 0.0649 | -4.8 | 81.1 |
| X5IC_vs_IMG/pred_new/label=Entailed | t0 | 468 | 86.5 | 74.6 | -12.0 | [-16.2, -7.9] | 0.0000 | -12.0 | 76.9 |
| X5IC_vs_IMG/pred_new/label=Refuted | t0 | 454 | 42.5 | 49.6 | +7.0 | [2.1, 11.8] | 0.0063 | +7.0 | 68.3 |
| X5IC_vs_IMG/pred_new/all_claims | t0 | 1000 | 64.9 | 62.0 | -2.9 | [-6.0, 0.5] | 0.0722 | -2.9 | 73.7 |
| X5IC_vs_IMG/pred_old | t0 | 922 | 67.0 | 64.9 | -2.2 | [-5.6, 1.1] | 0.2102 | -2.2 | 75.1 |
| X5IC_vs_IMG/pred_old/all_claims | t0 | 1000 | 67.2 | 64.6 | -2.6 | [-5.8, 0.6] | 0.1049 | -2.6 | 76.2 |

Đọc: `A_vs_B`: B là tham chiếu, Δ > 0 nghĩa là A tốt hơn B. Chỉ coi là khác biệt khi CI không chứa 0 và p < 0,05. pred_old là cách chấm của paper; dùng để đối chiếu, không dùng kết luận.
