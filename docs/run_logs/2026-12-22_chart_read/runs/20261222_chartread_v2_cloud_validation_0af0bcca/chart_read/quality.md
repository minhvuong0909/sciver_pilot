# Chất lượng bản đọc biểu đồ (dùng nhãn validation, chỉ báo kèm)

| Bản | Ảnh | Ảnh được chèn | Trạng thái ảnh |
|---|---|---|---|
| v1 | 795 | 673 (84.7%) | {'ok': 673, 'truncated': 76, 'no_number': 46} |
| v2 | 795 | 365 (45.9%) | {'ok': 573, 'no_number': 144, 'truncated': 68, 'no_data': 10} |
| v2b | 795 | 90 (11.3%) | {'unconfirmed': 105, 'ok': 468, 'no_number': 144, 'truncated': 68, 'no_data': 10} |

| Bản | Nhãn | Claim | Có khối | Có khối và có số | Khớp hết số | Khớp ít nhất một số | Thiếu số |
|---|---|---|---|---|---|---|---|
| v1 | Entailed | 361 | 325 | 301 | 73 (24.3%) | 256 | 228 |
| v1 | Refuted | 342 | 314 | 299 | 63 (21.1%) | 248 | 236 |
| v2 | Entailed | 361 | 207 | 203 | 41 (20.2%) | 180 | 162 |
| v2 | Refuted | 342 | 175 | 171 | 37 (21.6%) | 157 | 134 |
| v2b | Entailed | 361 | 51 | 51 | 9 (17.6%) | 49 | 42 |
| v2b | Refuted | 342 | 51 | 50 | 14 (28.0%) | 47 | 36 |

Khớp số: mọi số trong claim có trong bảng của claim (lệch ≤ 5%, xét cả thang phần trăm). Với Refuted, khớp số không có nghĩa bảng đúng: claim sai thường chỉ đổi một số. Không dùng các số này để chọn bản đọc.
