"""Async SQLAlchemy engine & session management (Neon/PostgreSQL + SQLite)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import Settings, get_settings
from app.db.models import Base

_SSL_REQUIRE_MODES = frozenset({"require", "verify-ca", "verify-full", "prefer"})
_ASYNCPG_UNSUPPORTED_PARAMS = frozenset({"sslmode", "channel_binding"})


def normalize_database_url(database_url: str) -> tuple[str, dict[str, Any]]:
    """Normalize PostgreSQL/Neon/Supabase URLs for asyncpg and return (url, connect_args).

    - Rewrites `postgres://`, `postgresql://`, `postgresql+psycopg2://`, `postgresql+psycopg://`
      into `postgresql+asyncpg://`.
    - Translates `sslmode=require` (and verify-ca/verify-full/prefer) into `connect_args["ssl"] = "require"`.
    - Strips `channel_binding` (sent by Neon.tech by default, rejected by asyncpg).
    - Leaves SQLite URLs intact with `check_same_thread=False`.
    """
    raw = (database_url or "").strip()
    if raw.startswith("sqlite"):
        return raw, {"check_same_thread": False}

    rewritten = raw
    for prefix in (
        "postgres://",
        "postgresql://",
        "postgresql+psycopg2://",
        "postgresql+psycopg://",
    ):
        if rewritten.startswith(prefix):
            rewritten = "postgresql+asyncpg://" + rewritten[len(prefix) :]
            break

    connect_args: dict[str, Any] = {}
    if rewritten.startswith("postgresql+asyncpg://"):
        parts = urlsplit(rewritten)
        kept_params: list[tuple[str, str]] = []
        for key, value in parse_qsl(parts.query, keep_blank_values=True):
            lower_key = key.lower()
            if lower_key == "sslmode":
                lower_val = value.lower()
                if lower_val in _SSL_REQUIRE_MODES:
                    connect_args["ssl"] = "require"
                elif lower_val == "disable":
                    connect_args["ssl"] = False
                continue
            if lower_key in _ASYNCPG_UNSUPPORTED_PARAMS:
                continue
            kept_params.append((key, value))

        new_query = urlencode(kept_params)
        rewritten = urlunsplit((parts.scheme, parts.netloc, parts.path, new_query, parts.fragment))

    return rewritten, connect_args


def _ensure_sqlite_dir(database_url: str) -> None:
    """Create parent directory for local file-based SQLite URLs if needed."""
    prefix = "sqlite+aiosqlite:///"
    if not database_url.startswith(prefix):
        return
    raw_path = database_url[len(prefix) :]
    if not raw_path or raw_path == ":memory:":
        return
    db_path = Path(raw_path)
    if db_path.parent and str(db_path.parent) not in ("", "."):
        db_path.parent.mkdir(parents=True, exist_ok=True)


def build_engine(database_url: str) -> AsyncEngine:
    """Construct an async SQLAlchemy engine for PostgreSQL (Neon/local) or SQLite."""
    normalized_url, connect_args = normalize_database_url(database_url)
    _ensure_sqlite_dir(normalized_url)
    return create_async_engine(
        normalized_url,
        echo=False,
        pool_pre_ping=True,
        connect_args=connect_args,
    )


class DatabaseManager:
    """Holds async engine and sessionmaker for runtime or tests."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        self.engine = build_engine(database_url)
        self.session_factory = async_sessionmaker(
            bind=self.engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )

    async def init_schema(self) -> None:
        """Create tables if they do not exist (and pgvector extension on PostgreSQL)."""
        async with self.engine.begin() as conn:
            if conn.dialect.name == "postgresql":
                await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await conn.run_sync(Base.metadata.create_all)

    async def dispose(self) -> None:
        await self.engine.dispose()

    async def session(self) -> AsyncIterator[AsyncSession]:
        async with self.session_factory() as sess:
            yield sess


_default_manager: DatabaseManager | None = None


def get_db_manager(settings: Settings | None = None) -> DatabaseManager:
    """Return process-wide DatabaseManager instance."""
    global _default_manager
    if _default_manager is None:
        cfg = settings or get_settings()
        _default_manager = DatabaseManager(cfg.database_url)
    return _default_manager


def set_db_manager(manager: DatabaseManager | None) -> None:
    """Override process-wide DatabaseManager (used in tests)."""
    global _default_manager
    _default_manager = manager


async def get_db_session() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency yielding an AsyncSession."""
    manager = get_db_manager()
    async with manager.session_factory() as session:
        yield session
