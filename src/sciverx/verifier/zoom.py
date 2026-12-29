"""IMG_ZOOM: ảnh nhỏ được phóng to trước khi đưa verifier, để chữ và số nhỏ chiếm nhiều visual token hơn.

Qwen2.5-VL nhận ảnh gần đúng kích thước thật (giới hạn processor ~12,8 MP), mỗi visual token ứng với ô 28×28
pixel. Ảnh biểu đồ, bảng trong SciVer phần lớn nhỏ (126 claim kiểm tay ngày 29/12: trung vị ~0,53 MP, gần một
nửa có cạnh ngắn < 500 px), nên một con số trên trục cao ~8-10 px chỉ nằm trong chưa tới một token. Phóng to làm
vật cần nhìn to hơn; Zhang et al. (ICLR 2025, arXiv 2502.17422) cho thấy độ đúng của MLLM phụ thuộc nhân quả vào
kích thước vật cần nhìn, và cắt/phóng to không cần huấn luyện cải thiện được.

Chỉ đổi ẢNH (nội suy, không thêm thông tin, không nhìn claim hay nhãn). Prompt, thứ tự và số ảnh giữ nguyên.
Luật chốt trước khi chạy (docs/DEVIATIONS.md, configs/experiments/img_zoom_t0.yaml):
  hệ số = min(ZOOM_FACTOR, sqrt(ZOOM_MAX_PIXELS / số điểm ảnh)); chỉ phóng khi hệ số ≥ ZOOM_MIN_SCALE.
"""

from __future__ import annotations

import math

ZOOM_FACTOR = 2.0            # phóng tối đa 2 lần mỗi cạnh
ZOOM_MAX_PIXELS = 1_600_000  # sau khi phóng không quá ~1,6 MP (~2.040 visual token / ảnh)
ZOOM_MIN_SCALE = 1.25        # hệ số nhỏ hơn thì giữ nguyên ảnh (đổi quá ít, chỉ thêm nhiễu)
ZOOM_TAG = f"x{ZOOM_FACTOR:g}_max{ZOOM_MAX_PIXELS}_min{ZOOM_MIN_SCALE:g}"   # vào hash: đổi luật thì hash đổi


def zoom_scale(width: int, height: int) -> float:
    """Hệ số phóng cho ảnh width×height; 1.0 nghĩa là giữ nguyên."""
    if width <= 0 or height <= 0:
        return 1.0
    s = min(ZOOM_FACTOR, math.sqrt(ZOOM_MAX_PIXELS / (width * height)))
    return s if s >= ZOOM_MIN_SCALE else 1.0


def zoom_image(img):
    """Ảnh PIL đã phóng (LANCZOS) theo zoom_scale; trả nguyên ảnh nếu hệ số 1.0."""
    from PIL import Image
    s = zoom_scale(*img.size)
    if s == 1.0:
        return img
    return img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)


def needs_zoom(path) -> bool:
    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(path) as img:
            return zoom_scale(*img.size) > 1.0
    except (UnidentifiedImageError, FileNotFoundError):   # preprocess_image sẽ báo lỗi như với IMG
        return False
