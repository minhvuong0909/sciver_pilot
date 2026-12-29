"""Chạy verifier Qwen2.5-VL-7B qua vLLM — SPEC 8.1.

Bốn lượt sinh: t1_s1, t1_s2, t1_s3 (temperature 1.0, seed 1/2/3, seed được
truyền THẬT vào SamplingParams — khác code gốc) và t0 (temperature 0).
Ảnh tiền xử lý như code gốc: RGB, phóng ảnh có cạnh < 224 (giữ tỉ lệ), JPEG.
[CẦN KIỂM] max_model_len và bộ nhớ trên GPU thật (ghi vào VERIFICATION_LOG).

Retry (hyper_parameter.md mục 9.1): mỗi lượt gửi cả lô một lần; nếu lô lỗi thì
gửi lại TỪNG request, mỗi request được thử thêm tối đa `max_retries` lần, cùng
cấu hình. Số lần gọi của mỗi request ghi vào `VerifierOutput.attempts`.
"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Sequence

from sciverx.llm import LLMRequest, LLMResponse
from sciverx.schemas import VerifierOutput
from sciverx.verifier.build_inputs import BuiltInput
from sciverx.verifier.scoring import pred_new, pred_old, verifier_status
from sciverx.verifier.white_background import needs_white_background, on_white
from sciverx.verifier.zoom import zoom_image


def preprocess_image(path: str | Path, min_size: int = 224) -> bytes:
    """Giống SciVer với Qwen2.5-VL: RGB; cạnh nào < min_size thì phóng giữ tỉ lệ; JPEG."""
    from PIL import Image
    return _to_jpeg(Image.open(path).convert("RGB"), min_size)


def preprocess_image_white(path: str | Path, min_size: int = 224) -> bytes:
    """Như preprocess_image nhưng phần trong suốt thành nền trắng (IMG_WHITE)."""
    from PIL import Image
    img = Image.open(path)
    white = on_white(img)
    return _to_jpeg(img.convert("RGB") if white is None else white, min_size)


def preprocess_image_zoom(path: str | Path, min_size: int = 224) -> bytes:
    """IMG_ZOOM: như IMG_WHITE (ảnh bị nền đen đặt lên nền trắng theo cùng luật), rồi phóng ảnh nhỏ theo
    sciverx.verifier.zoom. Ảnh đủ lớn và không bị nền đen ra đúng byte như preprocess_image."""
    from PIL import Image
    img = Image.open(path)
    white = on_white(img) if needs_white_background(path) else None
    base = img.convert("RGB") if white is None else white
    return _to_jpeg(zoom_image(base), min_size)


def _to_jpeg(img, min_size: int) -> bytes:
    from PIL import Image
    if img.width < min_size or img.height < min_size:
        r = max(min_size / img.width, min_size / img.height)
        img = img.resize((int(img.width * r), int(img.height * r)), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def image_size(data: bytes) -> list[int] | None:
    """[rộng, cao] của ảnh đã tiền xử lý; None nếu không đọc được (vd ảnh giả trong test)."""
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as img:
            return [img.width, img.height]
    except Exception:  # noqa: BLE001 - thiếu PIL hoặc bytes không phải ảnh
        return None


class EngineFatal(RuntimeError):
    """Engine vLLM chết (lỗi CUDA/driver, OOM, engine dead): không gửi tiếp được trong tiến trình
    này. `keys` = các (claim_id, sample_name) đang chạy lúc sập, để lần sau chạy riêng từng claim."""

    def __init__(self, message: str, keys: list[tuple[str, str]] | None = None):
        super().__init__(message)
        self.keys = keys or []


_FATAL_MARKERS = ("device not ready", "cuda error", "cuda driver error", "enginedead", "engine dead",
                  "acceleratorerror", "out of memory", "cudaerror", "illegal memory access",
                  "engine core", "nccl error")
_INPUT_MARKERS = ("longer than the maximum model length", "is longer than the maximum",
                  "prompt length", "exceeds the maximum")


def is_input_error(exc: BaseException) -> bool:
    """Lỗi do một request (vd prompt quá dài): engine vẫn khỏe, chỉ ghi lỗi request đó."""
    return any(m in f"{type(exc).__name__}: {exc}".lower() for m in _INPUT_MARKERS)


def is_engine_fatal(exc: BaseException) -> bool:
    """Lỗi làm engine chết: phải thoát tiến trình và khởi động lại (cách Khoa xử lý ở run_full.py)."""
    if isinstance(exc, EngineFatal):
        return True
    if is_input_error(exc):
        return False
    return any(m in f"{type(exc).__name__}: {exc}".lower() for m in _FATAL_MARKERS)


def apply_wsl_patches(patches: dict) -> list[str]:  # pragma: no cover - cần vllm 0.10.x
    """Bản vá môi trường cho WSL2 + GPU Blackwell (sm_120), lấy từ run_full.py của Khoa:
    - force_pin_memory: vLLM tự tắt pinned memory trong WSL, nhưng cpu-offload của V1 cần nó;
    - vit_attn: "sdpa": phần mã hóa ảnh dùng torch SDPA (xFormers gọi kernel FA3 của Hopper, lỗi
      trên sm_120). Cùng phép tính, khác kernel.
    Chỉ có hiệu lực khi VLLM_ENABLE_V1_MULTIPROCESSING=0 (engine chạy cùng tiến trình)."""
    applied = []
    if not patches:
        return applied
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from vllm.platforms import current_platform as _cp
    from vllm.platforms import interface as _pi
    if patches.get("force_pin_memory"):
        _pi.Platform.is_pin_memory_available = classmethod(lambda cls: True)
        type(_cp).is_pin_memory_available = classmethod(lambda cls: True)
        applied.append("force_pin_memory")
    if patches.get("vit_attn") == "sdpa":
        from vllm.platforms.interface import _Backend
        type(_cp).get_vit_attn_backend = classmethod(lambda cls, support_fa=False: _Backend.TORCH_SDPA)
        applied.append("vit_attn=sdpa")
    return applied


class VllmClient:  # pragma: no cover - cần GPU và vllm
    def __init__(self, model: str, max_model_len: int = 32768, limit_mm_per_prompt: dict | None = None,
                 tensor_parallel_size: int = 1, gpu_memory_utilization: float = 0.9,
                 revision: str | None = None, engine: dict | None = None, patches: dict | None = None,
                 answer_logprobs: int = 0):
        """`engine`: tham số thêm cho LLM(...) theo máy, vd máy 16 GB của Khoa:
        {cpu_offload_gb: 7, gpu_memory_utilization: 0.86, max_num_seqs: 16}. Khóa trong `engine`
        thắng tham số mặc định. `patches`: xem apply_wsl_patches."""
        if patches:
            os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # phải đặt trước khi import vllm
        applied = apply_wsl_patches(patches or {})
        from vllm import LLM
        self.model_name = model
        self.answer_logprobs = int(answer_logprobs or 0)   # > 0: xin top-k logprobs để hiệu chỉnh (calibration.py)
        kw = {"model": model, "max_model_len": max_model_len,
              "limit_mm_per_prompt": limit_mm_per_prompt or {"image": 2},
              "tensor_parallel_size": tensor_parallel_size,
              "gpu_memory_utilization": gpu_memory_utilization, "revision": revision, **(engine or {})}
        self.llm = LLM(**kw)
        self.runtime = {**{k: v for k, v in kw.items() if k != "model"}, "patches": applied,
                        "env_VLLM_ENABLE_V1_MULTIPROCESSING": os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING"),
                        "env_PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                        **_engine_info(self.llm)}

    def generate(self, requests: Sequence[LLMRequest]) -> list[LLMResponse]:
        """Gửi CẢ LÔ trong một lần llm.chat để vLLM xử lý song song (nhanh hơn nhiều so với
        từng câu). Mỗi request có SamplingParams riêng (seed riêng), nên kết quả của một
        request không phụ thuộc request khác trong lô. vLLM trả đúng thứ tự đầu vào.
        [CẦN KIỂM trên GPU] llm.chat nhận danh sách SamplingParams; so vài claim với cách gửi
        từng câu trước khi chạy thật."""
        from vllm import SamplingParams
        if not requests:
            return []
        convs, sps = [], []
        for req in requests:
            content = [{"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64," + base64.b64encode(img).decode()}} for img in req.images]
            content.append({"type": "text", "text": req.prompt})
            convs.append([{"role": "user", "content": content}])
            sps.append(SamplingParams(temperature=req.temperature, max_tokens=req.max_tokens, seed=req.seed,
                                      logprobs=self.answer_logprobs or None))
        outs = self.llm.chat(convs, sps, use_tqdm=True)
        return [LLMResponse(text=o.outputs[0].text, finish_reason=o.outputs[0].finish_reason,
                            prompt_tokens=len(o.prompt_token_ids or []),
                            output_tokens=len(o.outputs[0].token_ids),
                            answer_logprobs=_answer_logprobs(o.outputs[0]) if self.answer_logprobs else None)
                for o in outs]


def _answer_logprobs(comp) -> dict | None:  # pragma: no cover - cần vllm
    """Từ CompletionOutput của vLLM: token đã chọn và top-k ở mỗi vị trí → calibration.answer_logprobs."""
    from sciverx.verifier.calibration import answer_logprobs, bpe_to_text
    if not comp.logprobs:
        return None
    # vLLM 0.9.0.1 trả decoded_token ở dạng BPE thô ("ĠYes"): đổi về chữ thật trước khi tìm kết luận.
    # Hai token thô ra cùng chữ (chỉ xảy ra với mảnh UTF-8 dở → U+FFFD): giữ logprob lớn hơn.
    tokens, tops = [], []
    for tid, d in zip(comp.token_ids, comp.logprobs):
        tokens.append(bpe_to_text(d[tid].decoded_token) if tid in d and d[tid].decoded_token is not None else "")
        top: dict[str, float] = {}
        for lp in d.values():
            k = bpe_to_text(lp.decoded_token or "")
            top[k] = max(top[k], lp.logprob) if k in top else lp.logprob
        tops.append(top)
    return answer_logprobs(tokens, tops)


def _engine_info(llm) -> dict:  # pragma: no cover - cần vllm
    """Engine V0/V1 và dtype thực tế. Đọc được gì ghi nấy; không đọc được thì None."""
    info: dict = {"env_VLLM_USE_V1": os.environ.get("VLLM_USE_V1")}
    try:
        import vllm.envs as envs
        info["vllm_use_v1"] = bool(envs.VLLM_USE_V1)
    except Exception:  # noqa: BLE001
        info["vllm_use_v1"] = None
    try:
        info["dtype"] = str(llm.llm_engine.model_config.dtype)
    except Exception:  # noqa: BLE001
        info["dtype"] = None
    try:
        info["engine_class"] = type(llm.llm_engine).__module__ + "." + type(llm.llm_engine).__name__
    except Exception:  # noqa: BLE001
        info["engine_class"] = None
    return info


def _generate_with_retry(llm, reqs: list[LLMRequest], max_retries: int
                         ) -> tuple[list[LLMResponse], list[str | None], list[int]]:
    """Trả (responses, errors, attempts) cùng thứ tự với reqs.
    Lỗi làm chết engine (is_engine_fatal) KHÔNG được thử lại ở đây: ném EngineFatal để tiến
    trình thoát và được khởi động lại, tránh ghi lỗi hàng loạt cho mọi claim phía sau."""
    try:
        resps = llm.generate(reqs)
        return list(resps), [None] * len(resps), [1] * len(resps)
    except Exception as exc:  # noqa: BLE001 - lô lỗi → gửi lại từng request
        if is_engine_fatal(exc):
            raise EngineFatal(f"{type(exc).__name__}: {exc}") from exc
    resps, errors, attempts = [], [], []
    for r in reqs:
        last_err: str | None = None
        resp = LLMResponse(text="", finish_reason="error")
        n = 1                                   # lần gửi cả lô đã tính là lần 1
        for _ in range(max_retries):
            n += 1
            try:
                resp = llm.generate([r])[0]
                last_err = None
                break
            except Exception as exc:  # noqa: BLE001
                if is_engine_fatal(exc):
                    raise EngineFatal(f"{type(exc).__name__}: {exc}") from exc
                last_err = f"{type(exc).__name__}: {exc}"
        else:
            if max_retries == 0:
                last_err = "batch_failed_no_retry"
        resps.append(resp if last_err is None else LLMResponse(text="", finish_reason="error"))
        errors.append(last_err)
        attempts.append(n)
    return resps, errors, attempts


def run_samples(llm, inputs: list[BuiltInput], samples: list[dict], max_tokens: int, *, run_id: str,
                system: str, setting: str, table_condition: str, load_image=preprocess_image,
                max_retries: int = 1, done: dict[tuple[str, str], str] | None = None,
                chunk_size: int = 0, on_chunk=None, isolate: set[tuple[str, str]] | None = None,
                give_up: dict[tuple[str, str], str] | None = None) -> list[VerifierOutput]:
    """Gửi input cho từng lượt sinh theo lô; một mẫu lỗi không làm dừng cả lượt.

    Chạy tiếp được (resume): `done` = {(claim_id, sample_name): request_hash} của các đầu ra
    đã có và không lỗi; request nào khớp cả ba thì bỏ qua. `chunk_size` > 0 chia mỗi lượt
    thành lô nhỏ; sau mỗi lô gọi `on_chunk(outputs_của_lô)` để ghi ngay ra đĩa, nên GPU
    ngắt giữa chừng chỉ mất tối đa một lô. Trả về các đầu ra MỚI sinh trong lần gọi này.

    Chịu sập (kế hoạch X1, bước 1c): `isolate` = các (claim, lượt) từng nằm trong lô làm sập
    engine → chạy RIÊNG từng cái, sau các lô thường. `give_up` = {(claim, lượt): lý do} đã sập 2
    lần khi chạy riêng → không gọi model, ghi đầu ra status=error. Engine sập → ném EngineFatal
    kèm các (claim, lượt) của lô đang chạy, để stage ghi lại và thoát với mã 3."""
    done = done or {}
    isolate = isolate or set()
    give_up = give_up or {}
    outs: list[VerifierOutput] = []
    img_cache: dict[int, tuple[list[bytes], list[list[int]]]] = {}

    def imgs_of(i: int):
        if i not in img_cache:
            imgs = [load_image(p) for p in inputs[i].images]
            img_cache[i] = (imgs, [s for s in (image_size(x) for x in imgs) if s is not None])
        return img_cache[i]

    def emit(chunk_outs):
        outs.extend(chunk_outs)
        if on_chunk is not None and chunk_outs:
            on_chunk(chunk_outs)

    for s in samples:
        key = lambda i: (inputs[i].request.claim_id, s["name"])  # noqa: E731
        todo = [i for i, b in enumerate(inputs)
                if done.get((b.request.claim_id, s["name"])) != b.request.request_hash]
        skipped = [i for i in todo if key(i) in give_up]
        alone = [i for i in todo if key(i) in isolate and key(i) not in give_up]
        normal = [i for i in todo if key(i) not in isolate and key(i) not in give_up]
        if skipped:
            emit([_error_output(inputs[i], s, give_up[key(i)], run_id=run_id, system=system, setting=setting,
                                table_condition=table_condition) for i in skipped])
        step = chunk_size if chunk_size > 0 else max(1, len(normal))
        groups = [normal[c0:c0 + step] for c0 in range(0, len(normal), step)] + [[i] for i in alone]
        for idx in groups:
            try:
                chunk_outs = _run_chunk(llm, [inputs[i] for i in idx], [imgs_of(i) for i in idx], s, max_tokens,
                                        max_retries, run_id=run_id, system=system, setting=setting,
                                        table_condition=table_condition)
            except EngineFatal as exc:
                raise EngineFatal(str(exc), [key(i) for i in idx]) from exc
            emit(chunk_outs)
    return outs


def _table_status(b: BuiltInput) -> dict[str, str]:
    """item_id → status của bảng đưa dạng chữ (vd gold_unavailable → prompt có [EMPTY TABLE])."""
    return {str(m["item"]): m["status"] for m in b.meta if m.get("as") == "text" and "status" in m}


def _error_output(b: BuiltInput, s: dict, reason: str, *, run_id: str, system: str, setting: str,
                  table_condition: str) -> VerifierOutput:
    return VerifierOutput(
        claim_id=b.request.claim_id, run_id=run_id, system=system, evidence_setting=setting,
        table_condition=table_condition, prompt_id=b.request.prompt_id, request_hash=b.request.request_hash,
        sample_name=s["name"], temperature=s["temperature"], seed=s["seed"], response="",
        finish_reason="error", n_images=len(b.images), error=reason, status="error", attempts=0,
        table_status=_table_status(b))


def _run_chunk(llm, inputs: list[BuiltInput], imgs: list[tuple[list[bytes], list[list[int]]]], s: dict,
               max_tokens: int, max_retries: int, *, run_id: str, system: str, setting: str,
               table_condition: str) -> list[VerifierOutput]:
    outs: list[VerifierOutput] = []
    reqs = [LLMRequest(prompt=b.request.text, images=im[0], temperature=s["temperature"],
                       seed=s["seed"], max_tokens=max_tokens) for b, im in zip(inputs, imgs)]
    resps, errors, attempts = _generate_with_retry(llm, reqs, max_retries)
    for b, r, err, n, (_, sz) in zip(inputs, resps, errors, attempts, imgs):
        outs.append(VerifierOutput(
            claim_id=b.request.claim_id, run_id=run_id, system=system, evidence_setting=setting,
            table_condition=table_condition, prompt_id=b.request.prompt_id,
            request_hash=b.request.request_hash, sample_name=s["name"],
            temperature=s["temperature"], seed=s["seed"], response=r.text,
            finish_reason=r.finish_reason, prompt_tokens=r.prompt_tokens,
            output_tokens=r.output_tokens, n_images=len(b.images),
            pred_old=pred_old(r.text) if not err else None,
            pred_new=pred_new(r.text) if not err else None, error=err,
            status=verifier_status(r.text, err), attempts=n, image_sizes=sz,
            table_status=_table_status(b), answer_logprobs=None if err else r.answer_logprobs))
    return outs
