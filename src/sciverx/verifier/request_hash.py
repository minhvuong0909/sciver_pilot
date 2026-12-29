"""Hash request gửi tới model (SPEC 8.2): SHA-256 của (prompt_id, văn bản, sha256 từng ảnh).

Dùng để kiểm chống rò rỉ: xáo trộn GoldInfo không được làm đổi request_hash ở
các thiết lập truy xuất (SPEC 12.4).
"""

from __future__ import annotations

from pathlib import Path

from sciverx.schemas import VerifierRequest
from sciverx.utils.hashing import sha256_file, sha256_obj


def request_hash(prompt_id: str, text: str, image_sha256: list[str]) -> str:
    return sha256_obj({"prompt_id": prompt_id, "text": text, "images": list(image_sha256)})


def make_request(claim_id: str, prompt_id: str, text: str, images: list[str | Path],
                 white: set[str] | None = None, zoom: set[str] | None = None) -> VerifierRequest:
    """`white`: đường dẫn các ảnh được đặt lên nền trắng (IMG_WHITE). File gốc không đổi nhưng ảnh model
    thấy thì đổi, nên hash của ảnh đó phải khác; nếu không, câu trả lời của IMG sẽ bị chép nhầm."""
    shas = [_image_sha(p, str(p) in (white or ()), str(p) in (zoom or ())) for p in images]
    return VerifierRequest(claim_id=claim_id, prompt_id=prompt_id, text=text, image_sha256=shas,
                           request_hash=request_hash(prompt_id, text, shas))


def _image_sha(path, white: bool, zoom: bool) -> str:
    """Hash ảnh model thấy. Ảnh không đổi giữ sha256 của file; IMG_WHITE giữ đúng hash cũ; IMG_ZOOM thêm luật phóng."""
    if not white and not zoom:
        return sha256_file(path)
    from sciverx.verifier.zoom import ZOOM_TAG
    obj = {"file": sha256_file(path)}
    if white:
        obj["background"] = "white"
    if zoom:
        obj["zoom"] = ZOOM_TAG
    return sha256_obj(obj)
