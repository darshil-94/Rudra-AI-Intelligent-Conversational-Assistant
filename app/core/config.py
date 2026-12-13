"""Application settings loaded from environment variables."""

from functools import lru_cache
import os
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for Rudra AI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "Rudra AI"
    APP_VERSION: str = "2.0.0"
    ENVIRONMENT: str = "development"
    LOG_LEVEL: str = "INFO"

    # NVIDIA NIM / LangChain NVIDIA
    NVIDIA_API_KEY: str = ""
    NVIDIA_MODEL: str = "nvidia/nemotron-3.5-bolt-e4b"
    LLM_TEMPERATURE: float = 0.2
    LLM_MAX_TOKENS: int = 1536
    LLM_TIMEOUT_SECONDS: int = 30
    LLM_MAX_RETRIES: int = 2

    # Free Web Search (DuckDuckGo)
    MAX_SEARCH_RESULTS: int = 5
    SEARCH_TIMEOUT_SECONDS: int = 10
    SEARCH_REGION: str = "us-en"

    # SQLite Persistence (auto-uses /tmp on Vercel serverless)
    SQLITE_DB_PATH: str = ""

    # CORS
    ALLOWED_ORIGINS: str = "*"

    # Support / Fallback
    SUPPORT_EMAIL: str = "darshilpatel.ds9472@gmail.com"
    TECHNICAL_FALLBACK_MESSAGE: str = ""

    @property
    def resolved_fallback_message(self) -> str:
        """Return configured technical fallback message with support contact email."""
        if self.TECHNICAL_FALLBACK_MESSAGE.strip():
            return self.TECHNICAL_FALLBACK_MESSAGE.strip()
        return (
            "I am having some technical issue right now. "
            f"You can directly contact {self.SUPPORT_EMAIL} if you have any query."
        )

    @property
    def is_vercel(self) -> bool:
        """Return True when running inside Vercel serverless runtime."""
        return bool(
            os.getenv("VERCEL")
            or os.getenv("VERCEL_ENV")
            or os.getenv("AWS_LAMBDA_FUNCTION_NAME")
        )

    @property
    def resolved_sqlite_path(self) -> Path:
        """Resolve writable SQLite database path for local or Vercel environments."""
        if self.is_vercel:
            candidate = (
                Path(self.SQLITE_DB_PATH)
                if self.SQLITE_DB_PATH.startswith("/tmp")
                else Path("/tmp/rudra_memory.sqlite")
            )
        elif self.SQLITE_DB_PATH:
            candidate = Path(self.SQLITE_DB_PATH)
        else:
            candidate = Path("data/rudra_memory.sqlite")

        try:
            candidate.parent.mkdir(parents=True, exist_ok=True)
            return candidate
        except OSError:
            fallback = Path("/tmp/rudra_memory.sqlite")
            fallback.parent.mkdir(parents=True, exist_ok=True)
            return fallback

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins."""
        if self.ALLOWED_ORIGINS.strip() == "*":
            return ["*"]
        return [o.strip() for o in self.ALLOWED_ORIGINS.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
