"""Tests for live NVIDIA chat model discovery and automatic failover."""

from types import SimpleNamespace

from langchain_core.messages import AIMessage

from app.agent import nodes
from app.services import llm_service


def test_fetch_live_chat_models_filters_non_chat(monkeypatch):
    llm_service.fetch_live_chat_models.cache_clear()
    fake_models = [
        SimpleNamespace(id="nvidia/nv-embedqa-e5-v5", model_type="embedding"),
        SimpleNamespace(id="nvidia/neva-22b", model_type="vlm"),
        SimpleNamespace(id="meta/llama-3.1-70b-instruct", model_type="chat"),
        SimpleNamespace(id="qwen/qwen2.5-coder-32b-instruct", model_type="chat"),
        SimpleNamespace(id="ibm/granite-3.0-8b-instruct", model_type="chat"),
        SimpleNamespace(id="nvidia/nemotron-3.5-bolt-e4b", model_type="chat"),
        SimpleNamespace(id="meta/llama-3.3-70b-instruct", model_type="chat"),
        SimpleNamespace(id="mistralai/mistral-large-2-instruct", model_type="chat"),
    ]
    monkeypatch.setattr(
        llm_service.ChatNVIDIA,
        "get_available_models",
        classmethod(lambda cls, api_key=None: fake_models),
    )

    models = llm_service.fetch_live_chat_models("test-key")
    assert models == (
        "meta/llama-3.3-70b-instruct",
        "mistralai/mistral-large-2-instruct",
    )


def test_invoke_llm_switches_to_next_live_chat_model_on_400(monkeypatch):
    llm_service.set_active_nvidia_model(None)

    class _DegradedClient:
        def invoke(self, messages):
            raise RuntimeError("[400] Bad Request: DEGRADED function cannot be invoked")

    class _HealthyClient:
        def invoke(self, messages):
            return AIMessage(content="Working via next live chat model.")

    def _fake_get_nvidia_llm(model=None):
        if model == "qwen/qwen2.5-72b-instruct":
            return _HealthyClient()
        return _DegradedClient()

    monkeypatch.setattr(llm_service, "get_nvidia_llm", _fake_get_nvidia_llm)
    monkeypatch.setattr(nodes, "get_nvidia_llm", _fake_get_nvidia_llm)
    monkeypatch.setattr(
        llm_service,
        "get_candidate_chat_models",
        lambda: ["nvidia/nemotron-3.5-bolt-e4b", "qwen/qwen2.5-72b-instruct"],
    )

    reply = nodes._invoke_llm([])
    assert reply.content == "Working via next live chat model."
    assert llm_service.get_candidate_chat_models()[0] == "nvidia/nemotron-3.5-bolt-e4b"
    llm_service.set_active_nvidia_model(None)
