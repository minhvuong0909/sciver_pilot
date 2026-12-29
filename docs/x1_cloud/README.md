# X1 bước 1 trên máy GPU thuê (T=0)

Câu hỏi như X1 bước 1 trên máy Khoa: đưa bảng chuẩn dạng chữ (G1) có giúp Qwen2.5-VL-7B kiểm
chứng đúng hơn đưa ảnh bảng không. Khác: **mọi lượt được so đều chạy trên chính máy thuê**. Kết
quả của máy Khoa (Original T=0 = 75,9% trên 291 claim) không dùng làm mốc, chỉ dùng để kiểm máy
thuê có chạy đúng không.

| Lượt | Code | Số claim | Vai trò |
| --- | --- | --- | --- |
| B0 lượt 1 | SciVer gốc @ `0a97282`, ảnh bảng, T=0 | 291 | Mốc so sánh |
| B0 lượt 2 | như trên | 20 (parity) | Đo code gốc tự lệch bao nhiêu |
| IMG | pipeline, ảnh bảng, T=0 | 20 (parity) | Parity: pipeline tương đương code gốc |
| G1 | pipeline, bảng chữ, T=0 | 291 | Kết quả chính |

## Tham số

Giữ y như lượt Original T=0 của Khoa (`results/table4_qwen7b_t0/original/run_meta.json`):
Qwen2.5-VL-7B-Instruct @ `cc594898`, prompt CoT gốc, temperature 0, `max_tokens` 10240, không
seed ở B0, 291 claim bảng, dữ liệu prep cũ, danh sách loại H2 (72 claim).

Không chép (chỉ để vừa card 16 GB của Khoa): `cpu_offload_gb`, `gpu_memory_utilization`,
`max_num_seqs`, vá WSL/sm_120, vLLM 0.10.2. Máy thuê dùng vLLM 0.9.0.1 như paper.

B0 chạy bằng `scripts/b0_run_sciver.py`: gọi đúng `generate_response` của SciVer (như `main.py`),
một lần cho cả tập, chỉ thêm `temperature=0` (main.py luôn dùng 1.0) và ghim `revision` của model.

## Máy

Linux, GPU NVIDIA từ 40 GB (A100 40/80 GB, L40S 48 GB), ổ đĩa khoảng 100 GB, có Internet.

## Cài đặt (một lần)

```bash
git clone <repo sciver_pilot> && cd sciver_pilot && git checkout <commit đã chốt>
bash scripts/setup_gpu.sh                 # conda env "sciver", vLLM 0.9.0.1, model, repo SciVer gốc
conda activate sciver && pip install -e .
python scripts/download_sciver_val.py --root data/raw/SciVer --images
tar -xzf prep_ketqua.tar.gz data/processed/validation   # dữ liệu prep cũ; KHÔNG chạy lại prep
```

## Chạy

```bash
STEP=check  bash scripts/run_x1_cloud.sh   # in phiên bản, GPU, sha256 dữ liệu prep; kiểm danh sách loại; parity-check CPU
STEP=b0     bash scripts/run_x1_cloud.sh   # code gốc T=0, 291 claim
STEP=parity bash scripts/run_x1_cloud.sh   # code gốc lượt 2 + IMG trên 20 claim; in PASS/FAIL
STEP=g1     bash scripts/run_x1_cloud.sh   # chỉ chạy khi parity PASS
STEP=report bash scripts/run_x1_cloud.sh
```

Kiểm sau từng bước:

- `check`: sha256 của `tables/G1.jsonl` khớp file log H2; parity-check 291/291.
- `b0`: tỉ lệ đúng của B0 trên 291 claim (xem ở `report`) gần 75,9% của máy Khoa; lệch hơn
  khoảng 5 điểm thì dừng lại xem cài đặt.
- `parity`: dòng cuối `PASS`. `FAIL` thì dừng, không chạy G1.
- `report`: `outputs/runs/<run_id>/eval/verdict_report.md`, dòng `G1_vs_B0/pred_new`.
  Config có `X5IC_FIX` thì bước này chạy thêm `compare-log` (CPU): mở `eval/compare/index.html` để xem từng claim và từng
  biểu đồ, `summary.md` để xem số claim đổi kết luận và phần log bị thiếu. Chạy riêng trên một lượt bất kỳ:
  `python -m sciverx compare-log --config <cfg> [--run-dir <thư mục lượt chạy>] [--white-run <lượt img_white_t0>]`.

## Gửi lại

- `outputs/b0_cloud/` (kết quả và `run_meta.json` của B0 hai lượt);
- `outputs/runs/*x1_cloud_g1_t0*/` và `outputs/runs/*x1_cloud_t0_parity*/`;
- `logs/x1_cloud_*.log`.

Sau đó ghi vào `docs/DEVIATIONS.md`: loại GPU, phiên bản vLLM, torch, transformers thật của máy thuê.

## Chạy đủ 1.000 claim validation (`x1_cloud_full_t0.yaml`, sau bước trên)

Cùng máy, cùng môi trường. Ba nhóm claim: chỉ bảng 291, bảng + biểu đồ 194, chỉ biểu đồ 515.
G1 đưa bảng dạng chữ, biểu đồ vẫn là ảnh; claim chỉ biểu đồ nhận đúng prompt và ảnh như IMG
(có test; IMG tương đương code gốc nhờ parity), nên chênh ở nhóm này chỉ là nhiễu. Đọc kết quả theo từng nhóm, không chỉ con số tổng.

1. `CFG=configs/experiments/x1_cloud_full_t0.yaml STEP=prep bash scripts/run_x1_cloud.sh`
   (CPU, ghi vào `data/processed_full/`, không đụng prep 291 claim đã khóa).
2. Danh sách loại đã có: `configs/experiments/x1_cloud_full_t0_exclude.txt` (78 claim = 72 claim H2 + 6
   claim bảng + biểu đồ lọc tự động). Bảng của 194 claim bảng + biểu đồ chưa kiểm tay: nhóm này chỉ là
   thăm dò. Danh sách bị khóa khi mở lượt chạy; muốn sửa thì sửa và commit trước bước 3.
3. Đặt kết quả B0 T=0 đã chạy trên cùng máy (một file JSON, đủ 1.000 claim) vào
   `outputs/b0_cloud/full_t0_run1/Qwen2.5-VL-7B-Instruct.json`, rồi kiểm:
   `python -m sciverx b0-import --config configs/experiments/x1_cloud_full_t0.yaml`. Phải in
   `1000/1000 claim`; claim bị ghép sai nội dung thì lệnh dừng. KHÔNG chạy `STEP=b0` (từng hết RAM).
   Ghi lại môi trường của lượt B0 (GPU, vLLM, torch, transformers, revision, T, số claim mỗi lô): phải
   trùng môi trường của IMG và G1, nếu không thì mọi dòng so với B0 chỉ còn là tham khảo.
   Ở bước `report`, B0 đúng khoảng 61% (máy Khoa: 61,3). Khác 61,3 vài điểm là bình thường (khác máy);
   lệch quá khoảng 5 điểm thì dừng: có thể nhầm file T=1 (khoảng 54) hoặc ghép sai.
4. Cùng config: `STEP=check`, `STEP=g1` (IMG + G1), `STEP=report`. Không chạy lại parity 20 claim.

**Tiêu chí chính (chốt trước khi chạy):** dòng `G1_vs_IMG/pred_new/table_only`, góc nhìn `t0` (219 claim chỉ
bảng sau khi loại). G1 thắng khi McNemar p < 0,05 và CI 95% không chứa 0. Các dòng khác chỉ báo kèm:
`G1_vs_B0/.../all_claims` (đủ 1.000 claim), `/table+chart` (thăm dò), `/<nhóm>/all_claims` (không loại),
`/chart_only` (phải gần 0, chỉ là nhiễu), `IMG_vs_B0` (pipeline bám code gốc). Chi tiết trong đầu file config.
