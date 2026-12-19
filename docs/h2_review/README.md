# Kiểm tay H2: bảng chữ G1 so với ảnh bảng

Trước khi chạy G1, mỗi bảng bằng chứng của 291 claim (315 bảng) phải được người kiểm:
bảng chữ mà model nhận ở điều kiện G1 có khớp ảnh bảng không. Claim có bảng chữ hỏng
được ghi vào danh sách loại (`eval.exclude_claims_file`) và commit **trước** khi chạy G1.

## Tạo trang kiểm

Không cần GPU. Chạy sau `STEP=prep`, trên máy có `data/raw/SciVer` và `data/processed/validation`:

```bash
python scripts/review_g1_tables.py --config configs/experiments/x1_khoa_g1_t0.yaml \
    --out outputs/h2_review/h2_table_review.html
```

Ra ba file:

- `h2_table_review.html`: trang kiểm, ảnh nhúng sẵn nên mở được trên máy khác
  (`--no-embed-images` để trỏ ảnh bằng `file://`, file nhỏ hơn nhưng chỉ mở được trên máy tạo ra nó);
- `h2_table_review_log.md`: log để đối chiếu, gồm:
  - nguồn: thời điểm, commit repo, config, sha256 của `gold.jsonl`, `claims_input.jsonl` và
    `tables/G1.jsonl` (so với lượt prep và lượt chạy G1 để chắc cùng dữ liệu);
  - tổng: số bảng, số claim, số bảng theo từng loại cảnh báo;
  - từng bảng: claim dùng bảng, cảnh báo, số con số trong `table_html` và trong bảng chữ,
    các số bị mất và bị thừa;
- `h2_table_review.json`: như phần từng bảng của log, dạng máy đọc được.

Sau khi kiểm, CSV tải từ trang có cả cột `auto_issues` (máy) và `verdict`, `reason`, `note`
(người), để so máy với người trên cùng một bảng.

## Trang có gì

Mỗi bảng bằng chứng một khối:

- ảnh bảng (bản gốc nhìn thấy) và bảng chữ G1 đúng như model nhận, đặt cạnh nhau;
- các claim dùng bảng đó; số của claim được tô vàng trong bảng chữ. Trang **không** có nhãn của claim;
- cảnh báo tự động:
  - `missing`, `empty`: bảng chữ thiếu hoặc rỗng, đã chọn sẵn "Loại";
  - `status=...`, `no_header`: như `scripts/g1_exclude_candidates.py`;
  - `lost_numbers=N`: có N con số trong `table_html` của dataset mà mất ở bảng chữ (thường do tách ô sai);
  - `multi_part?`: caption có "(a)", "(b)" hoặc table_html có nhiều bảng; kiểm bảng chữ có đủ các phần không.

Thứ tự: bảng chắc chắn loại, bảng có cảnh báo, bảng của claim mà bản gốc T=0 làm sai
(`docs/error_review/original_t0_errors.csv`), rồi các bảng còn lại.

Cảnh báo tự động chỉ giúp xếp thứ tự. Số đúng hay sai so với ảnh thì phải nhìn ảnh.

## Cách kiểm

1. So bảng chữ với ảnh: đúng bảng, đủ hàng và cột, số khớp (dấu, thập phân, ±), tiêu đề đúng chỗ.
2. Chọn "Đạt", "Loại" hoặc "Chưa chắc"; khi "Loại" thì chọn lý do và ghi chú nếu cần.
3. Chỉ xét bảng chữ có dùng được không, không xét claim đúng hay sai.
4. Kết quả tự lưu trong trình duyệt (cùng máy, cùng file). Xong thì bấm:
   - "Tải danh sách loại (.txt)": đúng định dạng `eval.exclude_claims_file`. Một claim bị loại khi
     có ít nhất một bảng bằng chứng bị chọn "Loại"; lý do ghi sau dấu `#`;
   - "Tải CSV kết quả kiểm": toàn bộ kết luận, để lưu làm bằng chứng.
5. Chép file danh sách vào `configs/experiments/x1_khoa_g1_t0_exclude.txt`, commit qua PR, rồi mới chạy G1.
