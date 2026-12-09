"""Application configuration loaded via pydantic-settings."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

LlmProviderKind = Literal["local", "mock", "gemini", "nvidia", "cerebras", "groq", "openai_compat"]
LlmReasoningEffort = Literal["low", "medium", "high", "none"]


def _parse_model_chain(primary: str, fallbacks: str) -> list[str]:
    raw = [primary, *(fallbacks or "").split(",")]
    seen: set[str] = set()
    chain: list[str] = []
    for item in raw:
        name = item.strip()
        if name and name not in seen:
            seen.add(name)
            chain.append(name)
    return chain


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

    llm_provider: LlmProviderKind = "local"
    embedding_provider: Literal["local", "gemini"] = "local"

    # Google Gemini
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-4-hydrogen"
    gemini_fallback_models: str = "gemini-3.8-flash,gemini-3.6-flash"
    gemini_embedding_model: str = "text-embedding-004"
    gemini_timeout_seconds: float = 14.0

    # NVIDIA NIM (https://integrate.api.nvidia.com/v1)
    nvidia_api_key: str | None = None
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    nvidia_fallback_models: str = "minimaxai/minimax-m3.1-flash,nvidia/nemotron-3-ultra-550b-a55b"

    # Cerebras (https://api.cerebras.ai/v1)
    cerebras_api_key: str | None = None
    cerebras_base_url: str = "https://api.cerebras.ai/v1"
    cerebras_model: str = "gpt-oss-120b"
    cerebras_fallback_models: str = "qwen-3-32b,llama-3.3-70b"

    # Groq (https://api.groq.com/openai/v1)
    groq_api_key: str | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "openai/gpt-oss-120b"
    groq_fallback_models: str = "qwen/qwen3.8-27b,openai/gpt-oss-20b"
    groq_max_tokens: int = 6400
    groq_timeout_seconds: float = 35.0

    # Generic OpenAI-compatible override & reasoning controls
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None
    llm_fallback_models: str = ""
    llm_reasoning_effort: LlmReasoningEffort = "high"
    llm_max_tokens: int = 8192
    llm_timeout_seconds: float = 90.0

    embedding_dim: int = 64
    max_cv_attempts: int = 3
    demo_profile_path: str | None = None

    # Scheduled offer sync (czyjesteldorado.pl)
    sync_token: str | None = None
    sync_sitemap_url: str = "https://czyjesteldorado.pl/sitemap.xml"
    sync_delay_seconds: float = 0.15

    # Public deployment hardening (set 0 to disable in tests)
    rate_limit_per_minute: int = 10
    cv_run_retention_days: int = 30
    trust_proxy_mode: Literal["envoy", "xff", "none"] = "envoy"

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith(("postgresql", "postgres://"))

    @property
    def effective_llm_provider(self) -> Literal["local", "gemini", "nvidia", "cerebras", "groq", "openai_compat"]:
        if self.llm_provider == "nvidia" and self.nvidia_api_key:
            return "nvidia"
        if self.llm_provider == "cerebras" and self.cerebras_api_key:
            return "cerebras"
        if self.llm_provider == "groq" and self.groq_api_key:
            return "groq"
        if self.llm_provider == "openai_compat" and self.llm_api_key and self.llm_base_url and self.llm_model:
            return "openai_compat"
        if self.llm_provider == "gemini" and self.gemini_api_key:
            return "gemini"
        return "local"

    @property
    def gemini_model_chain(self) -> list[str]:
        """Ordered, deduplicated Gemini model chain (primary + fallbacks)."""
        return _parse_model_chain(self.gemini_model, self.gemini_fallback_models)

    @property
    def nvidia_model_chain(self) -> list[str]:
        return _parse_model_chain(self.nvidia_model, self.nvidia_fallback_models)

    @property
    def cerebras_model_chain(self) -> list[str]:
        return _parse_model_chain(self.cerebras_model, self.cerebras_fallback_models)

    @property
    def groq_model_chain(self) -> list[str]:
        return _parse_model_chain(self.groq_model, self.groq_fallback_models)

    @property
    def active_llm_models(self) -> list[str]:
        eff = self.effective_llm_provider
        if eff == "nvidia":
            return self.nvidia_model_chain
        if eff == "cerebras":
            return self.cerebras_model_chain
        if eff == "groq":
            return self.groq_model_chain
        if eff == "openai_compat" and self.llm_model:
            return _parse_model_chain(self.llm_model, self.llm_fallback_models)
        if eff == "gemini":
            return self.gemini_model_chain
        return ["local"]

    @property
    def effective_embedding_provider(self) -> Literal["local", "gemini"]:
        if self.embedding_provider == "gemini" and self.gemini_api_key:
            return "gemini"
        return "local"


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
