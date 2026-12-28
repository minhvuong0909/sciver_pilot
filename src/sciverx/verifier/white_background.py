"""IMG_WHITE: ảnh trong suốt đặt lên nền trắng thay vì để thành nền đen.

Code SciVer gốc và `preprocess_image` gọi `convert("RGB")`: điểm trong suốt giữ màu RGB bên dưới, thường là
(0, 0, 0), nên nền thành đen và chữ, số trên trục màu đen biến mất. IMG giữ nguyên cách đó để khớp code gốc.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

# IMG_WHITE: luật chốt trước khi chạy, chỉ nhìn điểm ảnh (không nhìn nhãn hay kết quả), xem docs/DEVIATIONS.md
WHITE_LUMA_DIFF = 64        # một điểm ảnh "đổi" khi độ sáng lệch hơn mức này (thang 0-255)
WHITE_MIN_CHANGED = 0.02    # ảnh được đặt lên nền trắng khi ít nhất 2% điểm ảnh đổi


def on_white(img):
    """Ảnh RGB sau khi ghép phần trong suốt lên nền trắng; None nếu ảnh không có kênh trong suốt."""
    from PIL import Image
    if "A" not in img.getbands() and "transparency" not in img.info:
        return None
    rgba = img.convert("RGBA")
    white = Image.new("RGBA", rgba.size, "white")
    white.alpha_composite(rgba)
    return white.convert("RGB")


@lru_cache(maxsize=None)
def white_changed_share(path: str) -> float:
    """Tỉ lệ điểm ảnh đổi rõ khi dùng nền trắng thay cho `convert("RGB")` của code gốc (0.0 nếu ảnh đục)."""
    from PIL import Image, ImageChops, UnidentifiedImageError
    try:
        img = Image.open(path)
        white = on_white(img)
    except UnidentifiedImageError:   # không phải ảnh: preprocess_image sẽ báo lỗi như với IMG
        return 0.0
    if white is None:
        return 0.0
    hist = ImageChops.difference(img.convert("RGB").convert("L"), white.convert("L")).histogram()
    return sum(hist[WHITE_LUMA_DIFF + 1:]) / (white.width * white.height)


def needs_white_background(path: str | Path) -> bool:
    return white_changed_share(str(path)) >= WHITE_MIN_CHANGED
