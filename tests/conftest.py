"""Pytest fixtures for isolated async SQLite DB and FastAPI httpx AsyncClient."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.api.rate_limit import get_rate_limiter
from app.config import get_settings
from app.db.seed import seed_offers_if_empty
from app.db.session import DatabaseManager, set_db_manager
from app.main import create_app
from app.services.embeddings import LocalHashEmbeddingProvider
from app.services.matching import clear_match_cache


@pytest.fixture(autouse=True)
def _reset_test_settings(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None] | None:
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "0")
    monkeypatch.delenv("SYNC_TOKEN", raising=False)
    get_settings.cache_clear()
    get_rate_limiter().clear()
    clear_match_cache()
    yield
    get_settings.cache_clear()
    get_rate_limiter().clear()
    clear_match_cache()


@pytest.fixture
async def db_manager(tmp_path: Path) -> AsyncIterator[DatabaseManager]:
    db_file = tmp_path / "test_cvforge.db"
    manager = DatabaseManager(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    await manager.init_schema()
    async with manager.session_factory() as session:
        await seed_offers_if_empty(session, embedder=LocalHashEmbeddingProvider())
    set_db_manager(manager)
    yield manager
    set_db_manager(None)
    await manager.dispose()


@pytest.fixture
async def client(db_manager: DatabaseManager) -> AsyncIterator[AsyncClient]:
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as async_client:
        yield async_client
