"""IMG_ZOOM: ảnh nhỏ phóng to (sau khi đặt nền trắng nếu cần). Kiểm:
- luật hệ số: tối đa 2 lần, không quá ZOOM_MAX_PIXELS, bỏ qua khi hệ số < 1,25;
- ảnh lớn, đục giữ đúng byte như IMG; ảnh nền đen vừa nền trắng vừa phóng;
- request: cùng prompt, chỉ hash ảnh khác; claim không đổi ảnh chép từ IMG_WHITE/IMG;
- count-tokens đếm ảnh đã phóng; config và báo cáo có dòng tiêu chí chính."""

import argparse
import io
from pathlib import Path

import pytest

from sciverx.config import load_config
from sciverx.llm import ScriptedLLM
from sciverx.schemas import VerifierOutput, VerifierRequest
from sciverx.utils.io import read_jsonl
from sciverx.verifier import stage
from sciverx.verifier.request_hash import make_request
from sciverx.verifier.run_vllm import preprocess_image, preprocess_image_white, preprocess_image_zoom
from sciverx.verifier.white_background import white_changed_share
from sciverx.verifier.zoom import ZOOM_MAX_PIXELS, needs_zoom, zoom_scale
from test_c1 import _cfg
from test_img_white import BLACK_CHART, _chart, _px

Image = pytest.importorskip("PIL.Image")
CONDS = ("IMG", "IMG_WHITE", "IMG_ZOOM")


def _size(jpeg):
    return Image.open(io.BytesIO(jpeg)).size


@pytest.mark.parametrize("wh,want", [((300, 300), 2.0), ((800, 600), (ZOOM_MAX_PIXELS / 480000) ** 0.5),
                                     ((1000, 1000), 1.2649), ((1100, 1000), 1.0), ((2000, 1500), 1.0)])
def test_scale_rule(wh, want):
    if want == 1.0:
        assert zoom_scale(*wh) == 1.0
    else:
        assert zoom_scale(*wh) == pytest.approx(want, abs=1e-3)
        assert wh[0] * wh[1] * zoom_scale(*wh) ** 2 <= ZOOM_MAX_PIXELS * 1.0001


def test_small_image_is_zoomed_large_image_is_untouched(tmp_path):
    small = _chart(tmp_path / "s.png", "RGB")                     # 300×300 → 600×600
    big = tmp_path / "b.png"
    Image.new("RGB", (1400, 1000), (255, 255, 255)).save(big)
    assert needs_zoom(small) and not needs_zoom(big)
    assert _size(preprocess_image(small)) == (300, 300) and _size(preprocess_image_zoom(small)) == (600, 600)
    assert preprocess_image_zoom(big) == preprocess_image(big)


def test_black_background_is_whitened_then_zoomed(tmp_path):
    p = _chart(tmp_path / "a.png")
    z = preprocess_image_zoom(p)
    assert _size(z) == (600, 600)
    assert _px(z, (40, 40)) > 245 and _px(z, (300, 300)) < 10      # nền trắng, "chữ" đen vẫn ở giữa
    assert _px(preprocess_image_white(p), (20, 20)) > 245


def test_hash_differs_only_for_zoomed_images(tmp_path):
    a, b = _chart(tmp_path / "a.png", "RGB"), _chart(tmp_path / "b.png", "RGB")
    plain = make_request("c", "p", "t", [a, b])
    white = make_request("c", "p", "t", [a, b], white={str(a)})
    zoom = make_request("c", "p", "t", [a, b], zoom={str(a)})
    both = make_request("c", "p", "t", [a, b], white={str(a)}, zoom={str(a)})
    assert len({plain.request_hash, white.request_hash, zoom.request_hash, both.request_hash}) == 4
    assert make_request("c", "p", "t", [a, b], zoom=set()).request_hash == plain.request_hash


@pytest.fixture
def cfg(mini_sciver, tmp_path):
    c = _cfg(mini_sciver, tmp_path, "S-oracle", list(CONDS))
    imgs = sorted((mini_sciver / "images").iterdir())
    for p in imgs:                                    # mọi ảnh lớn, đục: không đổi
        Image.new("RGB", (1400, 1000), (255, 255, 255)).save(p)
    _chart(mini_sciver / "images" / BLACK_CHART)      # một ảnh nhỏ nền đen: đổi cả ba
    c["verifier"]["reuse_identical"] = {"IMG_WHITE": "IMG", "IMG_ZOOM": ["IMG_WHITE", "IMG"]}
    c["verifier"]["samples"] = [{"name": "t0", "temperature": 0.0, "seed": 0}]
    white_changed_share.cache_clear()
    return c


def test_stage_reruns_only_zoomed_claims(cfg):
    calls = []

    def answer(req):
        calls.append(req)
        return "Therefore, the final answer is: Yes."
    args = argparse.Namespace(stage="verify", conditions=None, dry_run=False)
    assert stage.run_verify(cfg, args, llm=ScriptedLLM(responder=answer), count=lambda s: len(s.split())) == 0
    (run_dir,) = Path(cfg["paths"]["outputs"]).iterdir()
    get = lambda c, f, t: {r.claim_id: r for r in read_jsonl(run_dir / c / f, t)}  # noqa: E731
    req = {c: get(c, "verifier_requests.jsonl", VerifierRequest) for c in CONDS}
    out = {c: get(c, "verifier_outputs.jsonl", VerifierOutput) for c in CONDS}
    img, white, zoom = (req[c] for c in CONDS)
    assert set(img) == set(white) == set(zoom) and len(img) > 1
    assert all(img[c].text == zoom[c].text and img[c].prompt_id == zoom[c].prompt_id for c in img)
    changed = [c for c in img if zoom[c].request_hash != white[c].request_hash]
    assert len(changed) == 1 and white[changed[0]].request_hash != img[changed[0]].request_hash
    assert {c for c, o in out["IMG_ZOOM"].items() if o.reused_from is None} == set(changed)
    assert len(calls) == len(img) + 2                 # IMG đủ, IMG_WHITE 1, IMG_ZOOM 1
    assert _size(calls[-1].images[0]) == (600, 600) and _px(calls[-1].images[0], (40, 40)) > 245
    assert _size(calls[-2].images[0]) == (300, 300)


def test_count_tokens_sees_zoomed_size(cfg):
    from sciverx.verifier import token_count
    args = argparse.Namespace()
    assert token_count.run(cfg, args, count=lambda s: len(s.split())) == 0
    out = stage.work_dir(cfg) / "token_counts"
    rows = {c: {r["claim_id"]: r for r in read_jsonl(next(out.glob(f"*_{c}.jsonl")))} for c in ("IMG", "IMG_ZOOM")}
    grew = [c for c in rows["IMG"] if rows["IMG_ZOOM"][c]["visual_tokens_est"] > rows["IMG"][c]["visual_tokens_est"]]
    assert len(grew) == 1 and [600, 600] in rows["IMG_ZOOM"][grew[0]]["image_sizes"]


def test_config_and_report_rows():
    c = load_config("configs/experiments/img_zoom_t0.yaml")
    v = c["verifier"]
    assert v["table_conditions"] == list(CONDS) and v["reuse_identical"]["IMG_ZOOM"] == ["IMG_WHITE", "IMG"]
    assert v["sample_names"] == ["t0"] and v["setting"] == "S-oracle" and c["eval"]["reference"] == "IMG"
    assert not c["selection"].get("black_background_only") and str(c["paths"]["work"]).endswith("processed_full")
    assert c["eval"]["exclude_claims_file"].endswith("x1_cloud_full_t0_exclude.txt")
    assert v["max_model_len"] - v["max_tokens"] > 35470 + 2 * 1600_000 // 784
    import inspect
    from sciverx.evaluation import verdict_report
    assert '("IMG_ZOOM", "IMG_WHITE")' in inspect.getsource(verdict_report.build_report)
