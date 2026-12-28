"""IMG_WHITE: ảnh trong suốt bị nền đen được đặt lên nền trắng. Kiểm:
- luật chọn ảnh: chỉ ảnh thật sự đổi; ảnh đục, ảnh trong suốt nhưng nền bên dưới trắng thì không;
- IMG giữ nguyên cách xử lý của code gốc; IMG_WHITE làm chữ đen đọc được;
- request: cùng prompt và ảnh, chỉ hash của ảnh nền trắng khác; claim khác chép câu trả lời IMG;
- selection.black_background_only và config."""

import argparse
import io
from pathlib import Path

import pytest

from sciverx.config import load_config
from sciverx.llm import ScriptedLLM
from sciverx.schemas import ClaimInput, VerifierOutput, VerifierRequest
from sciverx.utils.io import read_jsonl
from sciverx.verifier import stage
from sciverx.verifier.run_vllm import preprocess_image, preprocess_image_white
from sciverx.verifier.white_background import needs_white_background, white_changed_share
from test_c1 import _cfg

Image = pytest.importorskip("PIL.Image")
BLACK_CHART, PLAIN_CHART = "2409.00001v1_figure_1.png", "2409.00002v2_figure_1.png"


def _chart(path, mode="RGBA", hidden=(0, 0, 0), alpha=0):
    """Nền trong suốt (màu ẩn `hidden`) với một "chữ" đen đục ở giữa."""
    img = Image.new("RGBA", (300, 300), (*hidden, alpha))
    img.paste((0, 0, 0, 255), (100, 100, 200, 200))
    img.convert(mode).save(path)
    return path


def _px(jpeg, xy):
    return Image.open(io.BytesIO(jpeg)).convert("L").getpixel(xy)


@pytest.mark.parametrize("mode", ["RGBA", "LA"])
def test_black_background_is_detected_and_text_becomes_visible(tmp_path, mode):
    p = _chart(tmp_path / "a.png", mode)
    assert needs_white_background(p) and white_changed_share(str(p)) == pytest.approx(8 / 9, abs=0.01)
    old, new = preprocess_image(p), preprocess_image_white(p)
    assert _px(old, (20, 20)) < 10 and _px(old, (150, 150)) < 10      # chữ đen trên nền đen
    assert _px(new, (20, 20)) > 245 and _px(new, (150, 150)) < 10     # chữ đen trên nền trắng


def test_palette_transparency_is_detected(tmp_path):
    img = Image.new("P", (300, 300), 0)
    img.putpalette([0, 0, 0, 255, 0, 0])
    img.save(tmp_path / "p.png", transparency=0)
    assert needs_white_background(tmp_path / "p.png")


def test_opaque_and_hidden_white_images_are_left_alone(tmp_path):
    opaque = _chart(tmp_path / "o.png", "RGB")
    hidden_white = _chart(tmp_path / "w.png", hidden=(255, 255, 255))
    for p in (opaque, hidden_white):
        assert not needs_white_background(p)
        assert preprocess_image_white(p) == preprocess_image(p)


def test_small_image_is_upscaled_like_img(tmp_path):
    Image.new("RGBA", (100, 50), (0, 0, 0, 0)).save(tmp_path / "s.png")
    sizes = {Image.open(io.BytesIO(f(tmp_path / "s.png"))).size for f in (preprocess_image, preprocess_image_white)}
    assert sizes == {(448, 224)}


@pytest.fixture
def cfg(mini_sciver, tmp_path):
    c = _cfg(mini_sciver, tmp_path, "S-oracle", ["IMG", "IMG_WHITE"])
    _chart(mini_sciver / "images" / BLACK_CHART)
    _chart(mini_sciver / "images" / PLAIN_CHART, "RGB")
    for p in (mini_sciver / "images").glob("*-Table*"):
        _chart(p, "RGB")
    c["verifier"]["reuse_identical"] = {"IMG_WHITE": "IMG"}
    c["verifier"]["samples"] = [{"name": "t0", "temperature": 0.0, "seed": 0}]
    white_changed_share.cache_clear()
    return c


def _run(cfg):
    calls = []

    def answer(req):
        calls.append(req)
        return "Therefore, the final answer is: Yes."
    llm = ScriptedLLM(responder=answer)
    args = argparse.Namespace(stage="verify", conditions=None, dry_run=False)
    assert stage.run_verify(cfg, args, llm=llm, count=lambda s: len(s.split())) == 0
    (run_dir,) = Path(cfg["paths"]["outputs"]).iterdir()
    get = lambda c, f, t: {r.claim_id: r for r in read_jsonl(run_dir / c / f, t)}  # noqa: E731
    return calls, {c: (get(c, "verifier_requests.jsonl", VerifierRequest),
                       get(c, "verifier_outputs.jsonl", VerifierOutput)) for c in ("IMG", "IMG_WHITE")}


def test_stage_reruns_only_changed_claims_on_white(cfg):
    calls, res = _run(cfg)
    (img_req, _), (white_req, white_out) = res["IMG"], res["IMG_WHITE"]
    assert set(img_req) == set(white_req) and len(img_req) > 1
    changed = [c for c in img_req if img_req[c].request_hash != white_req[c].request_hash]
    assert len(changed) == 1
    assert all(img_req[c].text == white_req[c].text and img_req[c].prompt_id == white_req[c].prompt_id for c in img_req)
    assert {c for c, o in white_out.items() if o.reused_from is None} == set(changed)
    assert len(calls) == len(img_req) + 1
    texts = {r.text: r for r in img_req.values()}
    before = [r for r in calls[:-1] if texts[r.prompt].claim_id == changed[0]]
    assert _px(before[0].images[0], (20, 20)) < 10      # IMG vẫn như code gốc
    assert _px(calls[-1].images[0], (20, 20)) > 245     # IMG_WHITE: model nhận nền trắng


def test_black_background_only_keeps_affected_claims(cfg):
    claims = read_jsonl(stage.work_dir(cfg) / "claims_input.jsonl", ClaimInput)
    assert stage.filter_evidence_kinds(claims, cfg) == claims
    cfg["selection"]["black_background_only"] = True
    (kept,) = stage.filter_evidence_kinds(claims, cfg)
    assert kept.paper_id == "2409.00001v1"
    cfg["selection"]["evidence_kinds"] = ["table_only"]     # hai bộ lọc cùng áp dụng
    assert stage.filter_evidence_kinds(claims, cfg) == []


def test_config():
    c = load_config("configs/experiments/img_white_t0.yaml")
    v = c["verifier"]
    assert v["table_conditions"] == ["IMG", "IMG_WHITE"] and v["reuse_identical"] == {"IMG_WHITE": "IMG"}
    assert v["sample_names"] == ["t0"] and v["setting"] == "S-oracle" and c["eval"]["reference"] == "IMG"
    assert c["selection"]["black_background_only"] is True and str(c["paths"]["work"]).endswith("processed_full")
    assert c["eval"]["exclude_claims_file"].endswith("x1_cloud_full_t0_exclude.txt")
