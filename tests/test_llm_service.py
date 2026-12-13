"""Tests for NVIDIA LLM factory configuration."""

from types import SimpleNamespace

import pytest

from app.services import llm_service


def test_get_nvidia_llm_requires_api_key(monkeypatch):
    llm_service.get_nvidia_llm.cache_clear()
    monkeypatch.setattr(
        llm_service,
        "get_settings",
        lambda: SimpleNamespace(
            NVIDIA_API_KEY="",
            NVIDIA_MODEL="minimaxai/minimax-m3.1-flash",
            LLM_TEMPERATURE=0.2,
            LLM_MAX_TOKENS=1536,
        ),
    )

    with pytest.raises(llm_service.LLMConfigurationError):
        llm_service.get_nvidia_llm()
    llm_service.get_nvidia_llm.cache_clear()
