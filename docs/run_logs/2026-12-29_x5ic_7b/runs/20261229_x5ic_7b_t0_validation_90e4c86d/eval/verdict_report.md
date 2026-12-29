# Báo cáo verifier

Lượt chạy: `outputs/runs/20261229_x5ic_7b_t0_validation_90e4c86d` · tham chiếu: **IMG**

## 1. Accuracy (pred_new; pred_old trong ngoặc)

| Điều kiện | t0 | TB 3 seed ± SD | Majority | B0 | % parse_error | % rỗng | % lỗi | % bị cắt |
|---|---|---|---|---|---|---|---|---|
| B0 | — | — | — | 61.2 (61.3) | 0.1 | 0.0 | 0.0 | 0.0 |
| IMG | 60.5 (60.8) | — | — | — | 0.0 | 0.0 | 0.0 | 0.0 |
| X5IC | 63.0 (63.2) | — | — | — | 0.1 | 0.0 | 0.0 | 0.1 |
| X5IC_FIX | 62.8 (62.9) | — | — | — | 0.1 | 0.0 | 0.0 | 0.1 |
| X5IC_ROUND | 61.6 (61.8) | — | — | — | 0.2 | 0.0 | 0.0 | 0.1 |
| X5IC_FAKE | 62.6 (62.8) | — | — | — | 0.1 | 0.0 | 0.0 | 0.1 |
| X5IC_ROUND_FAKE | 63.1 (63.2) | — | — | — | 0.1 | 0.0 | 0.0 | 0.0 |

## 2. Theo loại claim và nhãn (pred_new, lượt chính)

| Điều kiện (lượt) | analytical | direct | parallel | sequential | Entailed | Refuted |
|---|---|---|---|---|---|---|
| B0 (b0) | 61.3 | 66.5 | 55.5 | 61.4 | 71.3 | 50.9 |
| IMG (t0) | 62.5 | 65.3 | 55.1 | 59.0 | 71.9 | 48.9 |
| X5IC (t0) | 64.5 | 66.5 | 55.5 | 65.3 | 64.0 | 62.0 |
| X5IC_FIX (t0) | 64.8 | 66.9 | 55.1 | 64.1 | 64.0 | 61.6 |
| X5IC_ROUND (t0) | 60.2 | 63.7 | 57.1 | 65.3 | 62.0 | 61.2 |
| X5IC_FAKE (t0) | 62.9 | 66.9 | 55.9 | 64.5 | 67.1 | 58.0 |
| X5IC_ROUND_FAKE (t0) | 62.9 | 64.9 | 59.6 | 64.9 | 71.3 | 54.7 |

### Theo loại bằng chứng (mọi claim, chưa trừ danh sách loại; pred_new, pred_old trong ngoặc)

| Điều kiện (lượt) | chart_only | table+chart | table_only |
|---|---|---|---|
| B0 (b0) | 55.7 (55.9) | 56.7 (56.7) | 73.9 (73.9) |
| IMG (t0) | 54.2 (54.6) | 59.8 (59.8) | 72.2 (72.5) |
| X5IC (t0) | 57.9 (58.3) | 62.4 (62.9) | 72.5 (72.2) |
| X5IC_FIX (t0) | 57.5 (57.7) | 62.4 (62.9) | 72.5 (72.2) |
| X5IC_ROUND (t0) | 56.7 (57.1) | 64.9 (64.9) | 68.0 (68.0) |
| X5IC_FAKE (t0) | 56.5 (56.9) | 63.9 (64.4) | 72.5 (72.2) |
| X5IC_ROUND_FAKE (t0) | 58.8 (59.0) | 67.0 (67.0) | 68.0 (68.0) |

## 3. So với IMG trên cùng claim

Chấm chính: `pred_new` (strict_v2). Loại 0 claim có lỗi chạy ở bất kỳ điều kiện nào khỏi cả hai bên; cột 'Δ giữ lỗi' tính khi giữ các claim lỗi chạy (lỗi = sai). Phân tích chính loại thêm 78 claim chốt trước khi chạy (`eval.exclude_claims_file`, sha256 `a43d516b3615`, vd bảng chuẩn không đạt H2); dòng `/all_claims` tính trên mọi claim, chỉ để báo kèm.

| So sánh | Góc nhìn | n | Acc tham chiếu | Acc | Δ (điểm) | CI 95% (bootstrap theo bài) | McNemar p | Δ giữ lỗi | % cùng kết luận | d′ tham chiếu → d′ |
|---|---|---|---|---|---|---|---|---|---|---|
| B0_vs_IMG/pred_new | t0~b0 | 922 | 59.4 | 60.6 | +1.2 | [-1.6, 4.0] | 0.4127 | +1.2 | 83.8 | 0.49 → 0.55 |
| B0_vs_IMG/pred_new/chart_only | t0~b0 | 515 | 54.2 | 55.7 | +1.6 | [-2.3, 4.9] | 0.4557 | +1.6 | 82.9 | 0.20 → 0.29 |
| B0_vs_IMG/pred_new/chart_only/all_claims | t0~b0 | 515 | 54.2 | 55.7 | +1.6 | [-2.3, 4.9] | 0.4557 | +1.6 | 82.9 | 0.20 → 0.29 |
| B0_vs_IMG/pred_new/table+chart | t0~b0 | 188 | 59.6 | 56.9 | -2.7 | [-8.2, 2.7] | 0.4421 | -2.7 | 85.6 | 0.48 → 0.35 |
| B0_vs_IMG/pred_new/table+chart/all_claims | t0~b0 | 194 | 59.8 | 56.7 | -3.1 | [-8.5, 2.5] | 0.3449 | -3.1 | 85.6 | 0.49 → 0.33 |
| B0_vs_IMG/pred_new/table_only | t0~b0 | 219 | 71.7 | 75.3 | +3.7 | [-1.4, 8.4] | 0.2295 | +3.7 | 84.5 | 1.17 → 1.37 |
| B0_vs_IMG/pred_new/table_only/all_claims | t0~b0 | 291 | 72.2 | 73.9 | +1.7 | [-2.7, 6.6] | 0.5424 | +1.7 | 85.2 | 1.19 → 1.28 |
| B0_vs_IMG/pred_new/label=Entailed | t0~b0 | 468 | 71.6 | 71.4 | -0.2 | [-3.8, 3.4] | 1.0000 | -0.2 | 85.3 | — |
| B0_vs_IMG/pred_new/label=Refuted | t0~b0 | 454 | 46.9 | 49.6 | +2.6 | [-1.4, 7.0] | 0.2185 | +2.6 | 82.4 | — |
| B0_vs_IMG/pred_new/all_claims | t0~b0 | 1000 | 60.5 | 61.2 | +0.7 | [-1.7, 3.1] | 0.6343 | +0.7 | 84.1 | 0.55 → 0.58 |
| B0_vs_IMG/pred_old | t0~b0 | 922 | 59.9 | 60.8 | +1.0 | [-1.8, 3.8] | 0.5124 | +1.0 | 83.8 | 0.52 → 0.56 |
| B0_vs_IMG/pred_old/all_claims | t0~b0 | 1000 | 60.8 | 61.3 | +0.5 | [-1.9, 2.9] | 0.7512 | +0.5 | 84.1 | 0.57 → 0.59 |
| X5IC_vs_IMG/pred_new | t0 | 922 | 59.4 | 62.6 | +3.1 | [-0.6, 7.4] | 0.0947 | +3.1 | 69.4 | 0.49 → 0.65 |
| X5IC_vs_IMG/pred_new/chart_only | t0 | 515 | 54.2 | 57.9 | +3.7 | [-1.5, 8.8] | 0.1584 | +3.7 | 68.2 | 0.20 → 0.40 |
| X5IC_vs_IMG/pred_new/chart_only/all_claims | t0 | 515 | 54.2 | 57.9 | +3.7 | [-1.5, 8.8] | 0.1584 | +3.7 | 68.2 | 0.20 → 0.40 |
| X5IC_vs_IMG/pred_new/table+chart | t0 | 188 | 59.6 | 62.8 | +3.2 | [-4.8, 11.7] | 0.5323 | +3.2 | 66.0 | 0.48 → 0.64 |
| X5IC_vs_IMG/pred_new/table+chart/all_claims | t0 | 194 | 59.8 | 62.4 | +2.6 | [-6.2, 11.3] | 0.6201 | +2.6 | 66.5 | 0.49 → 0.62 |
| X5IC_vs_IMG/pred_new/table_only | t0 | 219 | 71.7 | 73.5 | +1.8 | [-5.0, 7.4] | 0.6835 | +1.8 | 75.3 | 1.17 → 1.24 |
| X5IC_vs_IMG/pred_new/table_only/all_claims | t0 | 291 | 72.2 | 72.5 | +0.3 | [-4.9, 5.8] | 1.0000 | +0.3 | 79.0 | 1.19 → 1.18 |
| X5IC_vs_IMG/pred_new/has_chart | t0 | 703 | 55.6 | 59.2 | +3.6 | [-0.4, 7.8] | 0.1110 | +3.6 | 67.6 | 0.28 → 0.47 |
| X5IC_vs_IMG/pred_new/has_chart/label=Entailed | t0 | 361 | 69.5 | 62.0 | -7.5 | [-13.0, -1.8] | 0.0141 | -7.5 | 68.7 | — |
| X5IC_vs_IMG/pred_new/has_chart/label=Refuted | t0 | 342 | 40.9 | 56.1 | +15.2 | [9.7, 21.3] | 0.0000 | +15.2 | 66.4 | — |
| X5IC_vs_IMG/pred_new/label=Entailed | t0 | 468 | 71.6 | 64.1 | -7.5 | [-12.4, -2.5] | 0.0035 | -7.5 | 70.7 | — |
| X5IC_vs_IMG/pred_new/label=Refuted | t0 | 454 | 46.9 | 61.0 | +14.1 | [9.0, 18.9] | 0.0000 | +14.1 | 68.1 | — |
| X5IC_vs_IMG/pred_new/all_claims | t0 | 1000 | 60.5 | 63.0 | +2.5 | [-0.4, 6.2] | 0.1579 | +2.5 | 71.0 | 0.55 → 0.67 |
| X5IC_vs_IMG/pred_old | t0 | 922 | 59.9 | 62.8 | +2.9 | [-0.9, 7.2] | 0.1221 | +2.9 | 69.3 | 0.52 → 0.65 |
| X5IC_vs_IMG/pred_old/all_claims | t0 | 1000 | 60.8 | 63.2 | +2.4 | [-0.5, 5.9] | 0.1767 | +2.4 | 71.0 | 0.57 → 0.67 |
| X5IC_FIX_vs_IMG/pred_new | t0 | 922 | 59.4 | 62.4 | +2.9 | [-0.8, 7.0] | 0.1221 | +2.9 | 69.2 | 0.49 → 0.63 |
| X5IC_FIX_vs_IMG/pred_new/chart_only | t0 | 515 | 54.2 | 57.5 | +3.3 | [-1.9, 8.5] | 0.2100 | +3.3 | 68.2 | 0.20 → 0.37 |
| X5IC_FIX_vs_IMG/pred_new/chart_only/all_claims | t0 | 515 | 54.2 | 57.5 | +3.3 | [-1.9, 8.5] | 0.2100 | +3.3 | 68.2 | 0.20 → 0.37 |
| X5IC_FIX_vs_IMG/pred_new/table+chart | t0 | 188 | 59.6 | 62.8 | +3.2 | [-5.2, 11.6] | 0.5386 | +3.2 | 64.9 | 0.48 → 0.64 |
| X5IC_FIX_vs_IMG/pred_new/table+chart/all_claims | t0 | 194 | 59.8 | 62.4 | +2.6 | [-5.6, 10.8] | 0.6254 | +2.6 | 65.5 | 0.49 → 0.62 |
| X5IC_FIX_vs_IMG/pred_new/table_only | t0 | 219 | 71.7 | 73.5 | +1.8 | [-5.0, 7.4] | 0.6835 | +1.8 | 75.3 | 1.17 → 1.24 |
| X5IC_FIX_vs_IMG/pred_new/table_only/all_claims | t0 | 291 | 72.2 | 72.5 | +0.3 | [-4.9, 5.8] | 1.0000 | +0.3 | 79.0 | 1.19 → 1.18 |
| X5IC_FIX_vs_IMG/pred_new/has_chart | t0 | 703 | 55.6 | 58.9 | +3.3 | [-0.7, 7.7] | 0.1458 | +3.3 | 67.3 | 0.28 → 0.45 |
| X5IC_FIX_vs_IMG/pred_new/has_chart/label=Entailed | t0 | 361 | 69.5 | 62.0 | -7.5 | [-13.2, -1.7] | 0.0132 | -7.5 | 69.0 | — |
| X5IC_FIX_vs_IMG/pred_new/has_chart/label=Refuted | t0 | 342 | 40.9 | 55.6 | +14.6 | [8.7, 20.7] | 0.0000 | +14.6 | 65.5 | — |
| X5IC_FIX_vs_IMG/pred_new/label=Entailed | t0 | 468 | 71.6 | 64.1 | -7.5 | [-12.8, -2.4] | 0.0033 | -7.5 | 70.9 | — |
| X5IC_FIX_vs_IMG/pred_new/label=Refuted | t0 | 454 | 46.9 | 60.6 | +13.7 | [8.6, 18.5] | 0.0000 | +13.7 | 67.4 | — |
| X5IC_FIX_vs_IMG/pred_new/all_claims | t0 | 1000 | 60.5 | 62.8 | +2.3 | [-0.8, 6.1] | 0.1971 | +2.3 | 70.8 | 0.55 → 0.65 |
| X5IC_FIX_vs_IMG/pred_old | t0 | 922 | 59.9 | 62.5 | +2.6 | [-1.1, 6.7] | 0.1722 | +2.6 | 69.2 | 0.52 → 0.63 |
| X5IC_FIX_vs_IMG/pred_old/all_claims | t0 | 1000 | 60.8 | 62.9 | +2.1 | [-1.1, 5.8] | 0.2410 | +2.1 | 70.9 | 0.57 → 0.66 |
| X5IC_ROUND_vs_IMG/pred_new | t0 | 922 | 59.4 | 61.1 | +1.6 | [-2.3, 5.4] | 0.4317 | +1.6 | 65.5 | 0.49 → 0.57 |
| X5IC_ROUND_vs_IMG/pred_new/chart_only | t0 | 515 | 54.2 | 56.7 | +2.5 | [-2.4, 7.5] | 0.3725 | +2.5 | 64.9 | 0.20 → 0.34 |
| X5IC_ROUND_vs_IMG/pred_new/chart_only/all_claims | t0 | 515 | 54.2 | 56.7 | +2.5 | [-2.4, 7.5] | 0.3725 | +2.5 | 64.9 | 0.20 → 0.34 |
| X5IC_ROUND_vs_IMG/pred_new/table+chart | t0 | 188 | 59.6 | 64.9 | +5.3 | [-2.7, 13.3] | 0.2888 | +5.3 | 61.2 | 0.48 → 0.79 |
| X5IC_ROUND_vs_IMG/pred_new/table+chart/all_claims | t0 | 194 | 59.8 | 64.9 | +5.2 | [-2.9, 13.4] | 0.2954 | +5.2 | 61.3 | 0.49 → 0.79 |
| X5IC_ROUND_vs_IMG/pred_new/table_only | t0 | 219 | 71.7 | 68.0 | -3.7 | [-10.7, 2.8] | 0.3817 | -3.7 | 70.8 | 1.17 → 0.95 |
| X5IC_ROUND_vs_IMG/pred_new/table_only/all_claims | t0 | 291 | 72.2 | 68.0 | -4.1 | [-9.7, 1.7] | 0.2007 | -4.1 | 74.6 | 1.19 → 0.94 |
| X5IC_ROUND_vs_IMG/pred_new/has_chart | t0 | 703 | 55.6 | 58.9 | +3.3 | [-1.1, 7.8] | 0.1665 | +3.3 | 63.9 | 0.28 → 0.46 |
| X5IC_ROUND_vs_IMG/pred_new/has_chart/label=Entailed | t0 | 361 | 69.5 | 57.9 | -11.6 | [-17.2, -5.5] | 0.0002 | -11.6 | 65.4 | — |
| X5IC_ROUND_vs_IMG/pred_new/has_chart/label=Refuted | t0 | 342 | 40.9 | 59.9 | +19.0 | [12.6, 25.2] | 0.0000 | +19.0 | 62.3 | — |
| X5IC_ROUND_vs_IMG/pred_new/label=Entailed | t0 | 468 | 71.6 | 61.5 | -10.0 | [-14.9, -5.2] | 0.0001 | -10.0 | 67.9 | — |
| X5IC_ROUND_vs_IMG/pred_new/label=Refuted | t0 | 454 | 46.9 | 60.6 | +13.7 | [8.6, 18.8] | 0.0000 | +13.7 | 63.0 | — |
| X5IC_ROUND_vs_IMG/pred_new/all_claims | t0 | 1000 | 60.5 | 61.6 | +1.1 | [-2.1, 5.0] | 0.5815 | +1.1 | 67.0 | 0.55 → 0.59 |
| X5IC_ROUND_vs_IMG/pred_old | t0 | 922 | 59.9 | 61.3 | +1.4 | [-2.5, 5.1] | 0.5017 | +1.4 | 65.4 | 0.52 → 0.57 |
| X5IC_ROUND_vs_IMG/pred_old/all_claims | t0 | 1000 | 60.8 | 61.8 | +1.0 | [-2.2, 5.0] | 0.6204 | +1.0 | 67.0 | 0.57 → 0.60 |
| X5IC_FAKE_vs_IMG/pred_new | t0 | 922 | 59.4 | 62.0 | +2.6 | [-0.9, 6.0] | 0.1391 | +2.6 | 73.6 | 0.49 → 0.61 |
| X5IC_FAKE_vs_IMG/pred_new/chart_only | t0 | 515 | 54.2 | 56.5 | +2.3 | [-2.2, 7.1] | 0.3384 | +2.3 | 74.2 | 0.20 → 0.32 |
| X5IC_FAKE_vs_IMG/pred_new/chart_only/all_claims | t0 | 515 | 54.2 | 56.5 | +2.3 | [-2.2, 7.1] | 0.3384 | +2.3 | 74.2 | 0.20 → 0.32 |
| X5IC_FAKE_vs_IMG/pred_new/table+chart | t0 | 188 | 59.6 | 63.8 | +4.3 | [-4.2, 12.0] | 0.3497 | +4.3 | 70.2 | 0.48 → 0.70 |
| X5IC_FAKE_vs_IMG/pred_new/table+chart/all_claims | t0 | 194 | 59.8 | 63.9 | +4.1 | [-3.6, 11.8] | 0.3663 | +4.1 | 69.1 | 0.49 → 0.71 |
| X5IC_FAKE_vs_IMG/pred_new/table_only | t0 | 219 | 71.7 | 73.5 | +1.8 | [-5.0, 7.4] | 0.6835 | +1.8 | 75.3 | 1.17 → 1.24 |
| X5IC_FAKE_vs_IMG/pred_new/table_only/all_claims | t0 | 291 | 72.2 | 72.5 | +0.3 | [-4.9, 5.8] | 1.0000 | +0.3 | 79.0 | 1.19 → 1.18 |
| X5IC_FAKE_vs_IMG/pred_new/label=Entailed | t0 | 468 | 71.6 | 67.3 | -4.3 | [-8.9, 0.4] | 0.0747 | -4.3 | 75.4 | — |
| X5IC_FAKE_vs_IMG/pred_new/label=Refuted | t0 | 454 | 46.9 | 56.6 | +9.7 | [4.9, 14.6] | 0.0001 | +9.7 | 71.8 | — |
| X5IC_FAKE_vs_IMG/pred_new/all_claims | t0 | 1000 | 60.5 | 62.6 | +2.1 | [-1.1, 5.2] | 0.2085 | +2.1 | 74.6 | 0.55 → 0.64 |
| X5IC_FAKE_vs_IMG/pred_old | t0 | 922 | 59.9 | 62.3 | +2.4 | [-1.2, 5.8] | 0.1787 | +2.4 | 73.5 | 0.52 → 0.63 |
| X5IC_FAKE_vs_IMG/pred_old/all_claims | t0 | 1000 | 60.8 | 62.8 | +2.0 | [-1.0, 5.1] | 0.2331 | +2.0 | 74.6 | 0.57 → 0.65 |
| X5IC_ROUND_FAKE_vs_IMG/pred_new | t0 | 922 | 59.4 | 62.6 | +3.1 | [-0.1, 6.8] | 0.0864 | +3.1 | 70.9 | 0.49 → 0.65 |
| X5IC_ROUND_FAKE_vs_IMG/pred_new/chart_only | t0 | 515 | 54.2 | 58.8 | +4.7 | [0.2, 9.3] | 0.0433 | +4.7 | 74.6 | 0.20 → 0.45 |
| X5IC_ROUND_FAKE_vs_IMG/pred_new/chart_only/all_claims | t0 | 515 | 54.2 | 58.8 | +4.7 | [0.2, 9.3] | 0.0433 | +4.7 | 74.6 | 0.20 → 0.45 |
| X5IC_ROUND_FAKE_vs_IMG/pred_new/table+chart | t0 | 188 | 59.6 | 66.5 | +6.9 | [-3.3, 16.7] | 0.1597 | +6.9 | 61.2 | 0.48 → 0.85 |
| X5IC_ROUND_FAKE_vs_IMG/pred_new/table+chart/all_claims | t0 | 194 | 59.8 | 67.0 | +7.2 | [-1.6, 16.1] | 0.1302 | +7.2 | 61.9 | 0.49 → 0.88 |
| X5IC_ROUND_FAKE_vs_IMG/pred_new/table_only | t0 | 219 | 71.7 | 68.0 | -3.7 | [-10.7, 2.8] | 0.3817 | -3.7 | 70.8 | 1.17 → 0.95 |
| X5IC_ROUND_FAKE_vs_IMG/pred_new/table_only/all_claims | t0 | 291 | 72.2 | 68.0 | -4.1 | [-9.7, 1.7] | 0.2007 | -4.1 | 74.6 | 1.19 → 0.94 |
| X5IC_ROUND_FAKE_vs_IMG/pred_new/label=Entailed | t0 | 468 | 71.6 | 71.4 | -0.2 | [-4.5, 4.3] | 1.0000 | -0.2 | 76.1 | — |
| X5IC_ROUND_FAKE_vs_IMG/pred_new/label=Refuted | t0 | 454 | 46.9 | 53.5 | +6.6 | [1.2, 11.8] | 0.0199 | +6.6 | 65.6 | — |
| X5IC_ROUND_FAKE_vs_IMG/pred_new/all_claims | t0 | 1000 | 60.5 | 63.1 | +2.6 | [-0.4, 6.0] | 0.1336 | +2.6 | 72.1 | 0.55 → 0.68 |
| X5IC_ROUND_FAKE_vs_IMG/pred_old | t0 | 922 | 59.9 | 62.7 | +2.8 | [-0.5, 6.4] | 0.1252 | +2.8 | 71.1 | 0.52 → 0.66 |
| X5IC_ROUND_FAKE_vs_IMG/pred_old/all_claims | t0 | 1000 | 60.8 | 63.2 | +2.4 | [-0.6, 5.8] | 0.1661 | +2.4 | 72.4 | 0.57 → 0.69 |
| X5IC_vs_X5IC_FAKE/pred_new | t0 | 922 | 62.0 | 62.6 | +0.5 | [-2.7, 4.0] | 0.7916 | +0.5 | 75.1 | 0.61 → 0.65 |
| X5IC_vs_X5IC_FAKE/pred_new/chart_only | t0 | 515 | 56.5 | 57.9 | +1.4 | [-3.6, 6.7] | 0.6465 | +1.4 | 66.6 | 0.32 → 0.40 |
| X5IC_vs_X5IC_FAKE/pred_new/chart_only/all_claims | t0 | 515 | 56.5 | 57.9 | +1.4 | [-3.6, 6.7] | 0.6465 | +1.4 | 66.6 | 0.32 → 0.40 |
| X5IC_vs_X5IC_FAKE/pred_new/table+chart | t0 | 188 | 63.8 | 62.8 | -1.1 | [-9.3, 7.0] | 0.8957 | -1.1 | 69.1 | 0.70 → 0.64 |
| X5IC_vs_X5IC_FAKE/pred_new/table+chart/all_claims | t0 | 194 | 63.9 | 62.4 | -1.5 | [-9.8, 6.6] | 0.7982 | -1.5 | 68.6 | 0.71 → 0.62 |
| X5IC_vs_X5IC_FAKE/pred_new/table_only | t0 | 219 | 73.5 | 73.5 | +0.0 | [0.0, 0.0] | 1.0000 | +0.0 | 100.0 | 1.24 → 1.24 |
| X5IC_vs_X5IC_FAKE/pred_new/table_only/all_claims | t0 | 291 | 72.5 | 72.5 | +0.0 | [0.0, 0.0] | 1.0000 | +0.0 | 100.0 | 1.18 → 1.18 |
| X5IC_vs_X5IC_FAKE/pred_new/has_chart | t0 | 703 | 58.5 | 59.2 | +0.7 | [-3.5, 5.4] | 0.7916 | +0.7 | 67.3 | 0.42 → 0.47 |
| X5IC_vs_X5IC_FAKE/pred_new/has_chart/label=Entailed | t0 | 361 | 66.2 | 62.0 | -4.2 | [-10.3, 1.1] | 0.1876 | -4.2 | 68.4 | — |
| X5IC_vs_X5IC_FAKE/pred_new/has_chart/label=Refuted | t0 | 342 | 50.3 | 56.1 | +5.8 | [0.0, 12.1] | 0.0773 | +5.8 | 66.1 | — |
| X5IC_vs_X5IC_FAKE/pred_new/label=Entailed | t0 | 468 | 67.3 | 64.1 | -3.2 | [-7.8, 1.3] | 0.1876 | -3.2 | 75.6 | — |
| X5IC_vs_X5IC_FAKE/pred_new/label=Refuted | t0 | 454 | 56.6 | 61.0 | +4.4 | [-0.2, 8.8] | 0.0773 | +4.4 | 74.4 | — |
| X5IC_vs_X5IC_FAKE/pred_new/all_claims | t0 | 1000 | 62.6 | 63.0 | +0.4 | [-2.5, 3.6] | 0.8439 | +0.4 | 76.7 | 0.64 → 0.67 |
| X5IC_vs_X5IC_FAKE/pred_old | t0 | 922 | 62.3 | 62.8 | +0.5 | [-2.6, 4.0] | 0.7907 | +0.5 | 75.4 | 0.63 → 0.65 |
| X5IC_vs_X5IC_FAKE/pred_old/all_claims | t0 | 1000 | 62.8 | 63.2 | +0.4 | [-2.6, 3.5] | 0.8432 | +0.4 | 77.0 | 0.65 → 0.67 |
| X5IC_FIX_vs_X5IC/pred_new | t0 | 922 | 62.6 | 62.4 | -0.2 | [-1.5, 1.0] | 0.8679 | -0.2 | 96.1 | 0.65 → 0.63 |
| X5IC_FIX_vs_X5IC/pred_new/chart_only | t0 | 515 | 57.9 | 57.5 | -0.4 | [-2.4, 1.6] | 0.8506 | -0.4 | 94.6 | 0.40 → 0.37 |
| X5IC_FIX_vs_X5IC/pred_new/chart_only/all_claims | t0 | 515 | 57.9 | 57.5 | -0.4 | [-2.4, 1.6] | 0.8506 | -0.4 | 94.6 | 0.40 → 0.37 |
| X5IC_FIX_vs_X5IC/pred_new/table+chart | t0 | 188 | 62.8 | 62.8 | +0.0 | [-3.1, 3.1] | 1.0000 | +0.0 | 95.7 | 0.64 → 0.64 |
| X5IC_FIX_vs_X5IC/pred_new/table+chart/all_claims | t0 | 194 | 62.4 | 62.4 | +0.0 | [-3.1, 3.0] | 1.0000 | +0.0 | 95.9 | 0.62 → 0.62 |
| X5IC_FIX_vs_X5IC/pred_new/table_only | t0 | 219 | 73.5 | 73.5 | +0.0 | [0.0, 0.0] | 1.0000 | +0.0 | 100.0 | 1.24 → 1.24 |
| X5IC_FIX_vs_X5IC/pred_new/table_only/all_claims | t0 | 291 | 72.5 | 72.5 | +0.0 | [0.0, 0.0] | 1.0000 | +0.0 | 100.0 | 1.18 → 1.18 |
| X5IC_FIX_vs_X5IC/pred_new/has_chart | t0 | 703 | 59.2 | 58.9 | -0.3 | [-2.0, 1.4] | 0.8679 | -0.3 | 94.9 | 0.47 → 0.45 |
| X5IC_FIX_vs_X5IC/pred_new/has_chart/label=Entailed | t0 | 361 | 62.0 | 62.0 | +0.0 | [-2.6, 2.6] | 1.0000 | +0.0 | 93.9 | — |
| X5IC_FIX_vs_X5IC/pred_new/has_chart/label=Refuted | t0 | 342 | 56.1 | 55.6 | -0.6 | [-2.6, 1.5] | 0.7905 | -0.6 | 95.9 | — |
| X5IC_FIX_vs_X5IC/pred_new/label=Entailed | t0 | 468 | 64.1 | 64.1 | +0.0 | [-1.9, 2.0] | 1.0000 | +0.0 | 95.3 | — |
| X5IC_FIX_vs_X5IC/pred_new/label=Refuted | t0 | 454 | 61.0 | 60.6 | -0.4 | [-2.0, 1.1] | 0.7905 | -0.4 | 96.9 | — |
| X5IC_FIX_vs_X5IC/pred_new/all_claims | t0 | 1000 | 63.0 | 62.8 | -0.2 | [-1.4, 1.0] | 0.8679 | -0.2 | 96.4 | 0.67 → 0.65 |
| X5IC_FIX_vs_X5IC/pred_old | t0 | 922 | 62.8 | 62.5 | -0.3 | [-1.6, 0.9] | 0.7359 | -0.3 | 96.2 | 0.65 → 0.63 |
| X5IC_FIX_vs_X5IC/pred_old/all_claims | t0 | 1000 | 63.2 | 62.9 | -0.3 | [-1.4, 0.9] | 0.7359 | -0.3 | 96.5 | 0.67 → 0.66 |
| X5IC_ROUND_vs_X5IC_FIX/pred_new | t0 | 922 | 62.4 | 61.1 | -1.3 | [-4.6, 2.0] | 0.5064 | -1.3 | 70.1 | 0.63 → 0.57 |
| X5IC_ROUND_vs_X5IC_FIX/pred_new/chart_only | t0 | 515 | 57.5 | 56.7 | -0.8 | [-5.4, 3.7] | 0.8126 | -0.8 | 68.7 | 0.37 → 0.34 |
| X5IC_ROUND_vs_X5IC_FIX/pred_new/chart_only/all_claims | t0 | 515 | 57.5 | 56.7 | -0.8 | [-5.4, 3.7] | 0.8126 | -0.8 | 68.7 | 0.37 → 0.34 |
| X5IC_ROUND_vs_X5IC_FIX/pred_new/table+chart | t0 | 188 | 62.8 | 64.9 | +2.1 | [-5.9, 9.7] | 0.6940 | +2.1 | 68.6 | 0.64 → 0.79 |
| X5IC_ROUND_vs_X5IC_FIX/pred_new/table+chart/all_claims | t0 | 194 | 62.4 | 64.9 | +2.6 | [-5.8, 10.1] | 0.6089 | +2.6 | 68.0 | 0.62 → 0.79 |
| X5IC_ROUND_vs_X5IC_FIX/pred_new/table_only | t0 | 219 | 73.5 | 68.0 | -5.5 | [-12.2, 1.0] | 0.1409 | -5.5 | 74.4 | 1.24 → 0.95 |
| X5IC_ROUND_vs_X5IC_FIX/pred_new/table_only/all_claims | t0 | 291 | 72.5 | 68.0 | -4.5 | [-9.4, 0.7] | 0.1360 | -4.5 | 77.7 | 1.18 → 0.94 |
| X5IC_ROUND_vs_X5IC_FIX/pred_new/has_chart | t0 | 703 | 58.9 | 58.9 | +0.0 | [-4.1, 4.1] | 1.0000 | +0.0 | 68.7 | 0.45 → 0.46 |
| X5IC_ROUND_vs_X5IC_FIX/pred_new/has_chart/label=Entailed | t0 | 361 | 62.0 | 57.9 | -4.2 | [-9.5, 1.4] | 0.1837 | -4.2 | 68.7 | — |
| X5IC_ROUND_vs_X5IC_FIX/pred_new/has_chart/label=Refuted | t0 | 342 | 55.6 | 59.9 | +4.4 | [-1.1, 10.1] | 0.1756 | +4.4 | 68.7 | — |
| X5IC_ROUND_vs_X5IC_FIX/pred_new/label=Entailed | t0 | 468 | 64.1 | 61.5 | -2.6 | [-7.4, 2.4] | 0.3560 | -2.6 | 69.2 | — |
| X5IC_ROUND_vs_X5IC_FIX/pred_new/label=Refuted | t0 | 454 | 60.6 | 60.6 | +0.0 | [-4.6, 4.4] | 1.0000 | +0.0 | 70.9 | — |
| X5IC_ROUND_vs_X5IC_FIX/pred_new/all_claims | t0 | 1000 | 62.8 | 61.6 | -1.2 | [-4.3, 2.0] | 0.5155 | -1.2 | 71.2 | 0.65 → 0.59 |
| X5IC_ROUND_vs_X5IC_FIX/pred_old | t0 | 922 | 62.5 | 61.3 | -1.2 | [-4.5, 2.2] | 0.5451 | -1.2 | 70.4 | 0.63 → 0.57 |
| X5IC_ROUND_vs_X5IC_FIX/pred_old/all_claims | t0 | 1000 | 62.9 | 61.8 | -1.1 | [-4.2, 2.1] | 0.5523 | -1.1 | 71.7 | 0.66 → 0.60 |
| X5IC_ROUND_vs_X5IC_ROUND_FAKE/pred_new | t0 | 922 | 62.6 | 61.1 | -1.5 | [-4.9, 1.7] | 0.3934 | -1.5 | 74.8 | 0.65 → 0.57 |
| X5IC_ROUND_vs_X5IC_ROUND_FAKE/pred_new/chart_only | t0 | 515 | 58.8 | 56.7 | -2.1 | [-7.2, 3.0] | 0.4419 | -2.1 | 67.2 | 0.45 → 0.34 |
| X5IC_ROUND_vs_X5IC_ROUND_FAKE/pred_new/chart_only/all_claims | t0 | 515 | 58.8 | 56.7 | -2.1 | [-7.2, 3.0] | 0.4419 | -2.1 | 67.2 | 0.45 → 0.34 |
| X5IC_ROUND_vs_X5IC_ROUND_FAKE/pred_new/table+chart | t0 | 188 | 66.5 | 64.9 | -1.6 | [-9.4, 7.5] | 0.8013 | -1.6 | 66.5 | 0.85 → 0.79 |
| X5IC_ROUND_vs_X5IC_ROUND_FAKE/pred_new/table+chart/all_claims | t0 | 194 | 67.0 | 64.9 | -2.1 | [-10.5, 6.6] | 0.7122 | -2.1 | 66.0 | 0.88 → 0.79 |
| X5IC_ROUND_vs_X5IC_ROUND_FAKE/pred_new/table_only | t0 | 219 | 68.0 | 68.0 | +0.0 | [0.0, 0.0] | 1.0000 | +0.0 | 100.0 | 0.95 → 0.95 |
| X5IC_ROUND_vs_X5IC_ROUND_FAKE/pred_new/table_only/all_claims | t0 | 291 | 68.0 | 68.0 | +0.0 | [0.0, 0.0] | 1.0000 | +0.0 | 100.0 | 0.94 → 0.94 |
| X5IC_ROUND_vs_X5IC_ROUND_FAKE/pred_new/has_chart | t0 | 703 | 60.9 | 58.9 | -2.0 | [-6.0, 2.5] | 0.3934 | -2.0 | 67.0 | 0.56 → 0.46 |
| X5IC_ROUND_vs_X5IC_ROUND_FAKE/pred_new/has_chart/label=Entailed | t0 | 361 | 70.6 | 57.9 | -12.7 | [-17.9, -7.1] | 0.0000 | -12.7 | 69.0 | — |
| X5IC_ROUND_vs_X5IC_ROUND_FAKE/pred_new/has_chart/label=Refuted | t0 | 342 | 50.6 | 59.9 | +9.4 | [3.1, 15.7] | 0.0045 | +9.4 | 64.9 | — |
| X5IC_ROUND_vs_X5IC_ROUND_FAKE/pred_new/label=Entailed | t0 | 468 | 71.4 | 61.5 | -9.8 | [-14.0, -5.7] | 0.0000 | -9.8 | 76.1 | — |
| X5IC_ROUND_vs_X5IC_ROUND_FAKE/pred_new/label=Refuted | t0 | 454 | 53.5 | 60.6 | +7.0 | [2.4, 11.8] | 0.0045 | +7.0 | 73.6 | — |
| X5IC_ROUND_vs_X5IC_ROUND_FAKE/pred_new/all_claims | t0 | 1000 | 63.1 | 61.6 | -1.5 | [-4.4, 1.4] | 0.3611 | -1.5 | 76.5 | 0.68 → 0.59 |
| X5IC_ROUND_vs_X5IC_ROUND_FAKE/pred_old | t0 | 922 | 62.7 | 61.3 | -1.4 | [-4.6, 1.7] | 0.4279 | -1.4 | 75.2 | 0.66 → 0.57 |
| X5IC_ROUND_vs_X5IC_ROUND_FAKE/pred_old/all_claims | t0 | 1000 | 63.2 | 61.8 | -1.4 | [-4.1, 1.5] | 0.3934 | -1.4 | 76.8 | 0.69 → 0.60 |
| X5IC_vs_B0/pred_new | b0~t0 | 922 | 60.6 | 62.6 | +2.0 | [-2.1, 6.0] | 0.3181 | +2.0 | 68.4 | 0.55 → 0.65 |
| X5IC_vs_B0/pred_new/chart_only | b0~t0 | 515 | 55.7 | 57.9 | +2.1 | [-2.6, 7.1] | 0.4336 | +2.1 | 68.2 | 0.29 → 0.40 |
| X5IC_vs_B0/pred_new/chart_only/all_claims | b0~t0 | 515 | 55.7 | 57.9 | +2.1 | [-2.6, 7.1] | 0.4336 | +2.1 | 68.2 | 0.29 → 0.40 |
| X5IC_vs_B0/pred_new/table+chart | b0~t0 | 188 | 56.9 | 62.8 | +5.9 | [-2.6, 15.1] | 0.2416 | +5.9 | 61.2 | 0.35 → 0.64 |
| X5IC_vs_B0/pred_new/table+chart/all_claims | b0~t0 | 194 | 56.7 | 62.4 | +5.7 | [-3.6, 15.5] | 0.2480 | +5.7 | 61.3 | 0.33 → 0.62 |
| X5IC_vs_B0/pred_new/table_only | b0~t0 | 219 | 75.3 | 73.5 | -1.8 | [-8.7, 5.0] | 0.6835 | -1.8 | 75.3 | 1.37 → 1.24 |
| X5IC_vs_B0/pred_new/table_only/all_claims | b0~t0 | 291 | 73.9 | 72.5 | -1.4 | [-6.7, 4.3] | 0.7163 | -1.4 | 76.6 | 1.28 → 1.18 |
| X5IC_vs_B0/pred_new/has_chart | b0~t0 | 703 | 56.0 | 59.2 | +3.1 | [-0.7, 7.7] | 0.1715 | +3.1 | 66.3 | 0.30 → 0.47 |
| X5IC_vs_B0/pred_new/has_chart/label=Entailed | b0~t0 | 361 | 69.3 | 62.0 | -7.2 | [-13.1, -1.1] | 0.0210 | -7.2 | 67.3 | — |
| X5IC_vs_B0/pred_new/has_chart/label=Refuted | b0~t0 | 342 | 42.1 | 56.1 | +14.0 | [7.4, 20.7] | 0.0000 | +14.0 | 65.2 | — |
| X5IC_vs_B0/pred_new/label=Entailed | b0~t0 | 468 | 71.4 | 64.1 | -7.3 | [-12.6, -1.9] | 0.0061 | -7.3 | 68.8 | — |
| X5IC_vs_B0/pred_new/label=Refuted | b0~t0 | 454 | 49.6 | 61.0 | +11.5 | [5.3, 16.9] | 0.0000 | +11.5 | 68.1 | — |
| X5IC_vs_B0/pred_new/all_claims | b0~t0 | 1000 | 61.2 | 63.0 | +1.8 | [-1.4, 5.6] | 0.3311 | +1.8 | 69.3 | 0.58 → 0.67 |
| X5IC_vs_B0/pred_old | b0~t0 | 922 | 60.8 | 62.8 | +2.0 | [-2.1, 5.9] | 0.3181 | +2.0 | 68.5 | 0.56 → 0.65 |
| X5IC_vs_B0/pred_old/all_claims | b0~t0 | 1000 | 61.3 | 63.2 | +1.9 | [-1.4, 5.8] | 0.3027 | +1.9 | 69.5 | 0.59 → 0.67 |
| X5IC_FIX_vs_B0/pred_new | b0~t0 | 922 | 60.6 | 62.4 | +1.7 | [-2.5, 6.0] | 0.3881 | +1.7 | 67.2 | 0.55 → 0.63 |
| X5IC_FIX_vs_B0/pred_new/chart_only | b0~t0 | 515 | 55.7 | 57.5 | +1.7 | [-3.3, 7.2] | 0.5432 | +1.7 | 66.4 | 0.29 → 0.37 |
| X5IC_FIX_vs_B0/pred_new/chart_only/all_claims | b0~t0 | 515 | 55.7 | 57.5 | +1.7 | [-3.3, 7.2] | 0.5432 | +1.7 | 66.4 | 0.29 → 0.37 |
| X5IC_FIX_vs_B0/pred_new/table+chart | b0~t0 | 188 | 56.9 | 62.8 | +5.9 | [-2.1, 15.0] | 0.2480 | +5.9 | 60.1 | 0.35 → 0.64 |
| X5IC_FIX_vs_B0/pred_new/table+chart/all_claims | b0~t0 | 194 | 56.7 | 62.4 | +5.7 | [-3.1, 14.9] | 0.2543 | +5.7 | 60.3 | 0.33 → 0.62 |
| X5IC_FIX_vs_B0/pred_new/table_only | b0~t0 | 219 | 75.3 | 73.5 | -1.8 | [-8.7, 5.0] | 0.6835 | -1.8 | 75.3 | 1.37 → 1.24 |
| X5IC_FIX_vs_B0/pred_new/table_only/all_claims | b0~t0 | 291 | 73.9 | 72.5 | -1.4 | [-6.7, 4.3] | 0.7163 | -1.4 | 76.6 | 1.28 → 1.18 |
| X5IC_FIX_vs_B0/pred_new/has_chart | b0~t0 | 703 | 56.0 | 58.9 | +2.8 | [-1.6, 7.4] | 0.2276 | +2.8 | 64.7 | 0.30 → 0.45 |
| X5IC_FIX_vs_B0/pred_new/has_chart/label=Entailed | b0~t0 | 361 | 69.3 | 62.0 | -7.2 | [-13.5, -1.1] | 0.0244 | -7.2 | 65.7 | — |
| X5IC_FIX_vs_B0/pred_new/has_chart/label=Refuted | b0~t0 | 342 | 42.1 | 55.6 | +13.5 | [6.7, 20.4] | 0.0000 | +13.5 | 63.7 | — |
| X5IC_FIX_vs_B0/pred_new/label=Entailed | b0~t0 | 468 | 71.4 | 64.1 | -7.3 | [-12.8, -1.9] | 0.0072 | -7.3 | 67.5 | — |
| X5IC_FIX_vs_B0/pred_new/label=Refuted | b0~t0 | 454 | 49.6 | 60.6 | +11.0 | [5.0, 16.6] | 0.0001 | +11.0 | 67.0 | — |
| X5IC_FIX_vs_B0/pred_new/all_claims | b0~t0 | 1000 | 61.2 | 62.8 | +1.6 | [-1.8, 5.7] | 0.4003 | +1.6 | 68.2 | 0.58 → 0.65 |
| X5IC_FIX_vs_B0/pred_old | b0~t0 | 922 | 60.8 | 62.5 | +1.6 | [-2.5, 5.7] | 0.4197 | +1.6 | 67.4 | 0.56 → 0.63 |
| X5IC_FIX_vs_B0/pred_old/all_claims | b0~t0 | 1000 | 61.3 | 62.9 | +1.6 | [-1.7, 5.6] | 0.3988 | +1.6 | 68.4 | 0.59 → 0.66 |
| X5IC_ROUND_vs_B0/pred_new | b0~t0 | 922 | 60.6 | 61.1 | +0.4 | [-3.4, 4.5] | 0.8681 | +0.4 | 64.6 | 0.55 → 0.57 |
| X5IC_ROUND_vs_B0/pred_new/chart_only | b0~t0 | 515 | 55.7 | 56.7 | +1.0 | [-4.0, 6.2] | 0.7723 | +1.0 | 62.9 | 0.29 → 0.34 |
| X5IC_ROUND_vs_B0/pred_new/chart_only/all_claims | b0~t0 | 515 | 55.7 | 56.7 | +1.0 | [-4.0, 6.2] | 0.7723 | +1.0 | 62.9 | 0.29 → 0.34 |
| X5IC_ROUND_vs_B0/pred_new/table+chart | b0~t0 | 188 | 56.9 | 64.9 | +8.0 | [0.0, 16.2] | 0.1006 | +8.0 | 61.2 | 0.35 → 0.79 |
| X5IC_ROUND_vs_B0/pred_new/table+chart/all_claims | b0~t0 | 194 | 56.7 | 64.9 | +8.2 | [-0.5, 16.4] | 0.0805 | +8.2 | 61.9 | 0.33 → 0.79 |
| X5IC_ROUND_vs_B0/pred_new/table_only | b0~t0 | 219 | 75.3 | 68.0 | -7.3 | [-14.2, 0.0] | 0.0559 | -7.3 | 71.7 | 1.37 → 0.95 |
| X5IC_ROUND_vs_B0/pred_new/table_only/all_claims | b0~t0 | 291 | 73.9 | 68.0 | -5.8 | [-11.6, 0.3] | 0.0748 | -5.8 | 72.2 | 1.28 → 0.94 |
| X5IC_ROUND_vs_B0/pred_new/has_chart | b0~t0 | 703 | 56.0 | 58.9 | +2.8 | [-1.7, 7.5] | 0.2422 | +2.8 | 62.4 | 0.30 → 0.46 |
| X5IC_ROUND_vs_B0/pred_new/has_chart/label=Entailed | b0~t0 | 361 | 69.3 | 57.9 | -11.4 | [-17.0, -5.4] | 0.0005 | -11.4 | 62.6 | — |
| X5IC_ROUND_vs_B0/pred_new/has_chart/label=Refuted | b0~t0 | 342 | 42.1 | 59.9 | +17.8 | [11.5, 24.6] | 0.0000 | +17.8 | 62.3 | — |
| X5IC_ROUND_vs_B0/pred_new/label=Entailed | b0~t0 | 468 | 71.4 | 61.5 | -9.8 | [-14.9, -5.1] | 0.0004 | -9.8 | 65.4 | — |
| X5IC_ROUND_vs_B0/pred_new/label=Refuted | b0~t0 | 454 | 49.6 | 60.6 | +11.0 | [5.1, 16.9] | 0.0001 | +11.0 | 63.9 | — |
| X5IC_ROUND_vs_B0/pred_new/all_claims | b0~t0 | 1000 | 61.2 | 61.6 | +0.4 | [-3.1, 4.5] | 0.8719 | +0.4 | 65.4 | 0.58 → 0.59 |
| X5IC_ROUND_vs_B0/pred_old | b0~t0 | 922 | 60.8 | 61.3 | +0.4 | [-3.4, 4.5] | 0.8677 | +0.4 | 64.9 | 0.56 → 0.57 |
| X5IC_ROUND_vs_B0/pred_old/all_claims | b0~t0 | 1000 | 61.3 | 61.8 | +0.5 | [-3.0, 4.5] | 0.8290 | +0.5 | 65.7 | 0.59 → 0.60 |
| X5IC_FAKE_vs_B0/pred_new | b0~t0 | 922 | 60.6 | 62.0 | +1.4 | [-2.4, 5.1] | 0.4559 | +1.4 | 71.8 | 0.55 → 0.61 |
| X5IC_FAKE_vs_B0/pred_new/chart_only | b0~t0 | 515 | 55.7 | 56.5 | +0.8 | [-3.6, 5.0] | 0.8013 | +0.8 | 72.2 | 0.29 → 0.32 |
| X5IC_FAKE_vs_B0/pred_new/chart_only/all_claims | b0~t0 | 515 | 55.7 | 56.5 | +0.8 | [-3.6, 5.0] | 0.8013 | +0.8 | 72.2 | 0.29 → 0.32 |
| X5IC_FAKE_vs_B0/pred_new/table+chart | b0~t0 | 188 | 56.9 | 63.8 | +6.9 | [-1.1, 14.9] | 0.1299 | +6.9 | 66.5 | 0.35 → 0.70 |
| X5IC_FAKE_vs_B0/pred_new/table+chart/all_claims | b0~t0 | 194 | 56.7 | 63.9 | +7.2 | [-1.5, 15.3] | 0.1089 | +7.2 | 66.0 | 0.33 → 0.71 |
| X5IC_FAKE_vs_B0/pred_new/table_only | b0~t0 | 219 | 75.3 | 73.5 | -1.8 | [-8.7, 5.0] | 0.6835 | -1.8 | 75.3 | 1.37 → 1.24 |
| X5IC_FAKE_vs_B0/pred_new/table_only/all_claims | b0~t0 | 291 | 73.9 | 72.5 | -1.4 | [-6.7, 4.3] | 0.7163 | -1.4 | 76.6 | 1.28 → 1.18 |
| X5IC_FAKE_vs_B0/pred_new/label=Entailed | b0~t0 | 468 | 71.4 | 67.3 | -4.1 | [-9.7, 1.1] | 0.1182 | -4.1 | 71.4 | — |
| X5IC_FAKE_vs_B0/pred_new/label=Refuted | b0~t0 | 454 | 49.6 | 56.6 | +7.0 | [2.3, 12.0] | 0.0055 | +7.0 | 72.2 | — |
| X5IC_FAKE_vs_B0/pred_new/all_claims | b0~t0 | 1000 | 61.2 | 62.6 | +1.4 | [-1.8, 4.7] | 0.4340 | +1.4 | 72.3 | 0.58 → 0.64 |
| X5IC_FAKE_vs_B0/pred_old | b0~t0 | 922 | 60.8 | 62.3 | +1.4 | [-2.4, 5.1] | 0.4577 | +1.4 | 71.7 | 0.56 → 0.63 |
| X5IC_FAKE_vs_B0/pred_old/all_claims | b0~t0 | 1000 | 61.3 | 62.8 | +1.5 | [-1.7, 4.7] | 0.4003 | +1.5 | 72.3 | 0.59 → 0.65 |
| X5IC_ROUND_FAKE_vs_B0/pred_new | b0~t0 | 922 | 60.6 | 62.6 | +2.0 | [-1.6, 5.7] | 0.3062 | +2.0 | 70.0 | 0.55 → 0.65 |
| X5IC_ROUND_FAKE_vs_B0/pred_new/chart_only | b0~t0 | 515 | 55.7 | 58.8 | +3.1 | [-1.4, 7.8] | 0.2112 | +3.1 | 71.8 | 0.29 → 0.45 |
| X5IC_ROUND_FAKE_vs_B0/pred_new/chart_only/all_claims | b0~t0 | 515 | 55.7 | 58.8 | +3.1 | [-1.4, 7.8] | 0.2112 | +3.1 | 71.8 | 0.29 → 0.45 |
| X5IC_ROUND_FAKE_vs_B0/pred_new/table+chart | b0~t0 | 188 | 56.9 | 66.5 | +9.6 | [0.5, 18.7] | 0.0414 | +9.6 | 62.8 | 0.35 → 0.85 |
| X5IC_ROUND_FAKE_vs_B0/pred_new/table+chart/all_claims | b0~t0 | 194 | 56.7 | 67.0 | +10.3 | [2.0, 19.0] | 0.0245 | +10.3 | 62.9 | 0.33 → 0.88 |
| X5IC_ROUND_FAKE_vs_B0/pred_new/table_only | b0~t0 | 219 | 75.3 | 68.0 | -7.3 | [-14.2, 0.0] | 0.0559 | -7.3 | 71.7 | 1.37 → 0.95 |
| X5IC_ROUND_FAKE_vs_B0/pred_new/table_only/all_claims | b0~t0 | 291 | 73.9 | 68.0 | -5.8 | [-11.6, 0.3] | 0.0748 | -5.8 | 72.2 | 1.28 → 0.94 |
| X5IC_ROUND_FAKE_vs_B0/pred_new/label=Entailed | b0~t0 | 468 | 71.4 | 71.4 | +0.0 | [-4.8, 4.8] | 1.0000 | +0.0 | 72.9 | — |
| X5IC_ROUND_FAKE_vs_B0/pred_new/label=Refuted | b0~t0 | 454 | 49.6 | 53.5 | +4.0 | [-1.8, 9.1] | 0.1649 | +4.0 | 67.0 | — |
| X5IC_ROUND_FAKE_vs_B0/pred_new/all_claims | b0~t0 | 1000 | 61.2 | 63.1 | +1.9 | [-1.3, 5.3] | 0.2963 | +1.9 | 70.2 | 0.58 → 0.68 |
| X5IC_ROUND_FAKE_vs_B0/pred_old | b0~t0 | 922 | 60.8 | 62.7 | +1.8 | [-1.6, 5.6] | 0.3346 | +1.8 | 70.2 | 0.56 → 0.66 |
| X5IC_ROUND_FAKE_vs_B0/pred_old/all_claims | b0~t0 | 1000 | 61.3 | 63.2 | +1.9 | [-1.3, 5.3] | 0.2946 | +1.9 | 70.5 | 0.59 → 0.69 |

Đọc: `A_vs_B`: B là tham chiếu, Δ > 0 nghĩa là A tốt hơn B. Chỉ coi là khác biệt khi CI không chứa 0 và p < 0,05. pred_old là cách chấm của paper; dùng để đối chiếu, không dùng kết luận.
