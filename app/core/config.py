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

    @property
    def is_vercel(self) -> bool:
        """Return True when running inside Vercel serverless runtime."""
        return os.getenv("VERCEL", "") == "1"

    @property
    def resolved_sqlite_path(self) -> Path:
        """Resolve writable SQLite database path for local or Vercel environments."""
        if self.SQLITE_DB_PATH:
            path = Path(self.SQLITE_DB_PATH)
        elif self.is_vercel:
            path = Path("/tmp/rudra_memory.sqlite")
        else:
            path = Path("data/rudra_memory.sqlite")
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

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
