import sys
import types

from sciverx.llm import LLMRequest
from sciverx.verifier.run_vllm import VllmClient


def fake_vllm(monkeypatch):
    calls = []

    class LLM:
        def __init__(self, **kw):
            self.kw = kw

        def chat(self, convs, sps, **kw):
            calls.append(kw)
            done = types.SimpleNamespace(text="ok", finish_reason="stop", token_ids=[1])
            return [types.SimpleNamespace(outputs=[done], prompt_token_ids=[1, 2]) for _ in convs]

    mod = types.ModuleType("vllm")
    mod.LLM, mod.SamplingParams = LLM, lambda **kw: kw
    monkeypatch.setitem(sys.modules, "vllm", mod)
    return calls


def test_default_call_is_unchanged_and_switch_reaches_chat(monkeypatch):
    calls = fake_vllm(monkeypatch)
    VllmClient("m").generate([LLMRequest(prompt="p")])
    client = VllmClient("m", chat_template_kwargs={"enable_thinking": False})
    client.generate([LLMRequest(prompt="p")])
    assert calls == [{"use_tqdm": True}, {"use_tqdm": True, "chat_template_kwargs": {"enable_thinking": False}}]
    assert client.runtime["chat_template_kwargs"] == {"enable_thinking": False}
