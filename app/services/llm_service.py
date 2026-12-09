"""LangChain NVIDIA LLM factory with configuration and validation."""

from functools import lru_cache

from langchain_nvidia_ai_endpoints import ChatNVIDIA

from app.core.config import get_settings


class LLMConfigurationError(RuntimeError):
    """Raised when NVIDIA API credentials are missing or invalid."""


@lru_cache(maxsize=1)
def get_nvidia_llm() -> ChatNVIDIA:
    """Create and cache a ChatNVIDIA client using environment settings."""
    settings = get_settings()
    if not settings.NVIDIA_API_KEY:
        raise LLMConfigurationError(
            "NVIDIA_API_KEY is not set. Add it to your .env file or Vercel environment variables."
        )

    return ChatNVIDIA(
        model=settings.NVIDIA_MODEL,
        api_key=settings.NVIDIA_API_KEY,
        temperature=settings.LLM_TEMPERATURE,
        max_tokens=settings.LLM_MAX_TOKENS,
        timeout=settings.LLM_TIMEOUT_SECONDS,
        max_retries=settings.LLM_MAX_RETRIES,
    )
