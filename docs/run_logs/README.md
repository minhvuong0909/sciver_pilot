# Log và kết quả các lượt chạy trên Pod (A40)

Tập validation của SciVer, 1.000 claim, T=0. Đọc [KET_QUA.md](KET_QUA.md) trước: điểm, khoảng tin cậy và p của từng bản.

| Thư mục | Lượt chạy |
|---|---|
| `2026-12-29_x5ic_7b` | PR #35, 6 bản: IMG, X5IC, X5IC_FIX, X5IC_ROUND và hai bản ghi chú giả |
| `2026-12-19_final_x5ic` | X5IC 63,4%, kèm kết quả code gốc SciVer (B0) |
| `2026-12-21_img_strict` | Chỉ ảnh thêm lời dặn kiểm tra kỹ, và log các lượt 17/12 đến 21/12 |
| `2026-12-22_chart_read` | Thử các câu lệnh đọc biểu đồ |
| `2026-12-25_pixtral_internvl3` | Pixtral-12B và InternVL3-8B kết luận, note do Qwen2.5-VL-7B viết |

## File trong mỗi lượt

- `manifest.json`: commit, config và phiên bản đã dùng.
- `<bản>/verifier_outputs.jsonl`: câu trả lời đầy đủ của model cho từng claim, kèm `pred_new`.
- `<bản>/claims_log.jsonl`: tóm tắt từng claim. `timing.jsonl`: thời gian và lỗi từng lô.
- `x5_assist.jsonl`: note bảng. `chart_assist.jsonl`: bảng số đọc từ biểu đồ.
- `eval/verdict_report.md`: báo cáo điểm. Các file `.log`: log màn hình lúc chạy.

## Danh sách claim đã lọc

- `CLAIM_NOTE_LAM_SAI.csv`: 126 claim bản chỉ ảnh đúng nhưng X5IC sai.
- `CLAIM_BI_CAT.csv`: 87 claim có biểu đồ bị cắt khi đọc.

## Không đưa vào đây

- `verifier_requests.jsonl`, `eval/compare/` và ảnh: chứa nguyên văn đoạn bài báo và hình của bài báo, mà repo này công khai. Tạo lại được từ dữ liệu SciVer và config trong `manifest.json`.
- File trùng nội dung:
- `2026-12-21_img_strict/logs/x1_cloud_g1_20261219_175946.log` giống hệt `2026-12-21_img_strict/logs/c1v2_g1_tmux.log`
- `2026-12-21_img_strict/runs/20261221_strict_cloud_t0_validation_ae78ad14/IMG/verifier_outputs.jsonl` giống hệt `2026-12-19_final_x5ic/runs/20261219_final_cloud_t0_validation_92a98c96/IMG/verifier_outputs.jsonl`
- `2026-12-21_img_strict/runs/20261221_strict_cloud_t0_validation_ae78ad14/X5IC/verifier_outputs.jsonl` giống hệt `2026-12-19_final_x5ic/runs/20261219_final_cloud_t0_validation_92a98c96/X5IC/verifier_outputs.jsonl`

Mã volume của Pod đã được thay bằng `<volume-id>`.
