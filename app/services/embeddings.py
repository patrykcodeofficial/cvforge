"""Embedding providers (local deterministic 64-d hash vectors + optional Gemini embeddings)."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import math
import re
from typing import Protocol

from app.config import Settings, get_settings
from app.services.skills import extract_skills_from_text, skill_key, strip_diacritics

DEFAULT_EMBEDDING_DIM = 64


class EmbeddingProvider(Protocol):
    """Protocol for computing normalized semantic embedding vectors."""

    @property
    def dim(self) -> int: ...

    async def embed(self, text: str) -> list[float]: ...


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return [0.0] * len(vec)
    return [round(v / norm, 6) for v in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity in [0.0, 1.0] clamped for ranking stability."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    raw = dot / (norm_a * norm_b)
    return max(0.0, min(1.0, raw))


class LocalHashEmbeddingProvider:
    """Deterministic local n-gram + canonical-skill feature-hashing embedder (zero network).

    Maps canonical tech skills (heavily weighted), word unigrams/bigrams, and character 3-grams
    into a fixed L2-normalized dense vector via signed feature hashing (Weinberger et al.).
    Works identically on SQLite and pgvector, enabling offline dev, CI, and reproducible evals.
    """

    def __init__(self, dim: int = DEFAULT_EMBEDDING_DIM) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed_sync(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        if not text or not text.strip():
            return vec

        cleaned = strip_diacritics(text).lower()
        tokens = re.findall(r"[a-z0-9][a-z0-9+#.-]*", cleaned)

        # 1. Canonical IT skills carry strongest semantic signal
        for canonical in extract_skills_from_text(text):
            self._add_feature(vec, f"skill:{skill_key(canonical)}", weight=3.2)

        # 2. Word unigrams & bigrams
        for idx, tok in enumerate(tokens):
            if len(tok) < 2:
                continue
            self._add_feature(vec, f"tok:{tok}", weight=1.0)
            if idx + 1 < len(tokens):
                self._add_feature(vec, f"bi:{tok}_{tokens[idx + 1]}", weight=0.7)
            # 3. Character 3-grams for morphological / fuzzy matching
            if len(tok) >= 4:
                for start in range(len(tok) - 2):
                    self._add_feature(vec, f"tri:{tok[start:start + 3]}", weight=0.25)

        return _l2_normalize(vec)

    def _add_feature(self, vec: list[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % self._dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    async def embed(self, text: str) -> list[float]:
        return self.embed_sync(text)


class GeminiEmbeddingProvider:
    """Google Gemini text-embedding-004 provider with graceful fallback to local hashing."""

    def __init__(self, api_key: str, model: str = "text-embedding-004", dim: int = DEFAULT_EMBEDDING_DIM) -> None:
        self._api_key = api_key
        self._model = model
        self._dim = dim
        self._fallback = LocalHashEmbeddingProvider(dim=dim)

    @property
    def dim(self) -> int:
        return self._dim

    async def embed(self, text: str) -> list[float]:
        client = None
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(
                    timeout=8000,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
            response = await asyncio.wait_for(
                client.aio.models.embed_content(
                    model=self._model,
                    contents=text,
                    config=types.EmbedContentConfig(output_dimensionality=self._dim),
                ),
                timeout=8.0,
            )
            if response.embeddings and response.embeddings[0].values:
                return _l2_normalize(list(response.embeddings[0].values[: self._dim]))
        except Exception:
            # Never fail matching if network/quota hiccups; fall back deterministically
            pass
        finally:
            aio_client = getattr(client, "aio", None) if client is not None else None
            aclose = getattr(aio_client, "aclose", None)
            if callable(aclose):
                with contextlib.suppress(Exception):
                    await aclose()
        return self._fallback.embed_sync(text)


def get_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    """Factory returning the configured embedding provider."""
    cfg = settings or get_settings()
    if cfg.effective_embedding_provider == "gemini" and cfg.gemini_api_key:
        return GeminiEmbeddingProvider(
            api_key=cfg.gemini_api_key,
            model=cfg.gemini_embedding_model,
            dim=cfg.embedding_dim,
        )
    return LocalHashEmbeddingProvider(dim=cfg.embedding_dim)
