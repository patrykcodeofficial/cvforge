"""Async SQLAlchemy engine & session management (PostgreSQL + SQLite)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import Settings, get_settings
from app.db.models import Base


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
    """Construct an async SQLAlchemy engine for PostgreSQL or SQLite."""
    _ensure_sqlite_dir(database_url)
    connect_args: dict[str, object] = {}
    if database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    return create_async_engine(
        database_url,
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
