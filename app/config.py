"""Application configuration loaded via pydantic-settings."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for cvforge."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "cvforge"
    app_env: str = "development"
    log_level: str = "INFO"

    database_url: str = "sqlite+aiosqlite:///./data/cvforge.db"

    llm_provider: Literal["local", "mock", "gemini"] = "local"
    embedding_provider: Literal["local", "gemini"] = "local"

    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "text-embedding-004"

    embedding_dim: int = 64
    max_cv_attempts: int = 3

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")

    @property
    def effective_llm_provider(self) -> Literal["local", "gemini"]:
        if self.llm_provider == "gemini" and self.gemini_api_key:
            return "gemini"
        return "local"

    @property
    def effective_embedding_provider(self) -> Literal["local", "gemini"]:
        if self.embedding_provider == "gemini" and self.gemini_api_key:
            return "gemini"
        return "local"


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
