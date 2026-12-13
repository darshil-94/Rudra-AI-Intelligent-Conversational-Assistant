"""LangChain NVIDIA LLM factory with live chat model discovery and failover."""

from __future__ import annotations

from functools import lru_cache

from langchain_nvidia_ai_endpoints import ChatNVIDIA

from app.core.config import get_settings
from app.core.logging import logger

_active_model: str | None = None

_PREFERRED_CHAT_PREFIXES = (
    "meta/llama-3.3",
    "meta/llama-4",
    "mistralai/mistral-large",
    "google/gemma-3",
    "deepseek-ai/",
)

_EXCLUDED_CHAT_KEYWORDS = (
    "llama-3.1",
    "qwen2.5-coder",
    "glm-5.1",
    "nemotron-3.5-bolt",
    "granite",
    "marin",
    "colosseum",
    "eurollm",
    "mamba-codestral",
)


class LLMConfigurationError(RuntimeError):
    """Raised when NVIDIA API credentials are missing or invalid."""


def set_active_nvidia_model(model: str | None) -> None:
    """Remember a working model for subsequent calls in this process."""
    global _active_model
    _active_model = model


@lru_cache(maxsize=4)
def fetch_live_chat_models(api_key: str) -> tuple[str, ...]:
    """Fetch live NVIDIA models via LangChain, skipping retired/broken models."""
    try:
        available_models = ChatNVIDIA.get_available_models(api_key=api_key)
    except Exception as exc:
        logger.warning("Failed to fetch live NVIDIA models: %s", exc)
        return ()

    preferred: list[str] = []
    structured_capable: list[str] = []
    others: list[str] = []

    for model in available_models:
        if getattr(model, "model_type", None) != "chat" or not getattr(model, "id", None):
            continue
        model_id = str(model.id).strip()
        if not model_id:
            continue

        lowered = model_id.lower()
        if any(keyword in lowered for keyword in _EXCLUDED_CHAT_KEYWORDS):
            continue

        if any(lowered.startswith(prefix) for prefix in _PREFERRED_CHAT_PREFIXES):
            if model_id not in preferred:
                preferred.append(model_id)
        elif getattr(model, "supports_structured_output", False) or getattr(model, "supports_tools", False):
            if model_id not in structured_capable:
                structured_capable.append(model_id)
        else:
            if model_id not in others:
                others.append(model_id)

    return tuple(preferred + structured_capable + others)


def get_candidate_chat_models() -> list[str]:
    """Return ordered list of live chat models followed by configured NVIDIA_MODEL."""
    settings = get_settings()
    candidates: list[str] = []

    if _active_model:
        candidates.append(_active_model)

    if settings.NVIDIA_API_KEY:
        for model_id in fetch_live_chat_models(settings.NVIDIA_API_KEY)[:12]:
            if model_id not in candidates:
                candidates.append(model_id)

    if settings.NVIDIA_MODEL and settings.NVIDIA_MODEL not in candidates:
        candidates.append(settings.NVIDIA_MODEL)

    return candidates


@lru_cache(maxsize=16)
def _build_nvidia_llm(model: str, api_key: str, temperature: float, max_tokens: int) -> ChatNVIDIA:
    """Create and cache a ChatNVIDIA client for a specific model."""
    return ChatNVIDIA(
        model=model,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def get_nvidia_llm(model: str | None = None) -> ChatNVIDIA:
    """Create and cache a ChatNVIDIA client using the active or first live chat model."""
    settings = get_settings()
    if not settings.NVIDIA_API_KEY:
        raise LLMConfigurationError(
            "NVIDIA_API_KEY is not set. Add it to your .env file or Vercel environment variables."
        )

    candidates = get_candidate_chat_models()
    selected_model = model or (candidates[0] if candidates else settings.NVIDIA_MODEL)

    return _build_nvidia_llm(
        model=selected_model,
        api_key=settings.NVIDIA_API_KEY,
        temperature=settings.LLM_TEMPERATURE,
        max_tokens=settings.LLM_MAX_TOKENS,
    )
