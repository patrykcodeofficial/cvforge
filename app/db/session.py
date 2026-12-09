"""Async SQLAlchemy engine & session management (Neon/PostgreSQL + SQLite)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from sqlalchemy import delete, text
from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import Settings, get_settings
from app.db.models import Base, CandidateProfileModel, CvRunModel

logger = logging.getLogger(__name__)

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
        if "-pooler." in rewritten:
            connect_args.setdefault("statement_cache_size", 0)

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
    engine_kwargs: dict[str, Any] = {
        "echo": False,
        "pool_pre_ping": True,
        "connect_args": connect_args,
    }
    if normalized_url.startswith("postgresql+asyncpg://"):
        connect_args.setdefault("timeout", 10.0)
        connect_args.setdefault("command_timeout", 30.0)
        if "-pooler." in normalized_url:
            connect_args.setdefault("statement_cache_size", 0)
        engine_kwargs.update(
            {
                "pool_size": 5,
                "max_overflow": 5,
                "pool_recycle": 240,
            }
        )
    return create_async_engine(normalized_url, **engine_kwargs)


async def ensure_postgres_keywords_jsonb(conn: AsyncConnection) -> None:
    """Convert `job_offers.keywords` from JSON to JSONB on PostgreSQL if needed (idempotent)."""
    if conn.dialect.name != "postgresql":
        return
    data_type = await conn.scalar(
        text(
            "SELECT data_type FROM information_schema.columns "
            "WHERE table_schema = current_schema() "
            "AND table_name = 'job_offers' "
            "AND column_name = 'keywords'"
        )
    )
    if data_type and str(data_type).lower() != "jsonb":
        await conn.execute(
            text(
                "ALTER TABLE job_offers "
                "ALTER COLUMN keywords TYPE jsonb USING keywords::jsonb"
            )
        )


async def ensure_offer_extra_columns(conn: AsyncConnection) -> None:
    """Idempotently add `apply_url`, `source`, and `posted_at` columns to `job_offers` on existing DBs."""
    if conn.dialect.name == "postgresql":
        await conn.execute(
            text("ALTER TABLE job_offers ADD COLUMN IF NOT EXISTS apply_url VARCHAR(300)")
        )
        await conn.execute(
            text("ALTER TABLE job_offers ADD COLUMN IF NOT EXISTS source VARCHAR(120)")
        )
        await conn.execute(
            text("ALTER TABLE job_offers ADD COLUMN IF NOT EXISTS posted_at TIMESTAMPTZ")
        )
        await conn.execute(
            text("CREATE INDEX IF NOT EXISTS ix_job_offers_posted_at ON job_offers (posted_at)")
        )
        return

    cols_rows = (await conn.execute(text("PRAGMA table_info(job_offers)"))).all()
    existing_cols = {str(r[1]).lower() for r in cols_rows}
    if "apply_url" not in existing_cols:
        await conn.execute(text("ALTER TABLE job_offers ADD COLUMN apply_url VARCHAR(300)"))
    if "source" not in existing_cols:
        await conn.execute(text("ALTER TABLE job_offers ADD COLUMN source VARCHAR(120)"))
    if "posted_at" not in existing_cols:
        await conn.execute(text("ALTER TABLE job_offers ADD COLUMN posted_at DATETIME"))


async def ensure_postgres_search_indexes(conn: AsyncConnection) -> None:
    """Ensure JSONB column type, pgvector HNSW index, and JSONB GIN index exist on PostgreSQL."""
    if conn.dialect.name != "postgresql":
        return

    try:
        async with conn.begin_nested():
            await ensure_postgres_keywords_jsonb(conn)
    except Exception as exc:  # pragma: no cover - defensive guard for restricted PG roles
        logger.warning("Could not ensure JSONB type on job_offers.keywords: %s", exc)

    try:
        async with conn.begin_nested():
            await conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_job_offers_embedding_hnsw "
                    "ON job_offers USING hnsw (embedding vector_cosine_ops)"
                )
            )
    except Exception as exc:  # pragma: no cover - defensive guard if pgvector lacks HNSW
        logger.warning("Could not create HNSW index on job_offers.embedding: %s", exc)

    try:
        async with conn.begin_nested():
            await conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_job_offers_keywords_gin "
                    "ON job_offers USING gin (keywords)"
                )
            )
    except Exception as exc:  # pragma: no cover - defensive guard
        logger.warning("Could not create GIN index on job_offers.keywords: %s", exc)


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

    async def init_schema(self, create_search_indexes: bool = True) -> None:
        """Create tables if they do not exist (plus pgvector extension & search indexes on PG)."""
        async with self.engine.begin() as conn:
            if conn.dialect.name == "postgresql":
                # Fast-path on already-provisioned DBs to keep Azure scale-from-zero cold starts fast
                if create_search_indexes:
                    ready_row = (
                        await conn.execute(
                            text(
                                "SELECT "
                                "to_regclass(current_schema() || '.job_offers') IS NOT NULL "
                                "AND to_regclass(current_schema() || '.candidate_profiles') IS NOT NULL "
                                "AND to_regclass(current_schema() || '.cv_runs') IS NOT NULL "
                                "AND to_regclass(current_schema() || '.ix_job_offers_embedding_hnsw') IS NOT NULL "
                                "AND to_regclass(current_schema() || '.ix_job_offers_keywords_gin') IS NOT NULL "
                                "AND EXISTS ("
                                "  SELECT 1 FROM information_schema.columns "
                                "  WHERE table_schema = current_schema() "
                                "  AND table_name = 'job_offers' AND column_name = 'apply_url'"
                                ") "
                                "AND EXISTS ("
                                "  SELECT 1 FROM information_schema.columns "
                                "  WHERE table_schema = current_schema() "
                                "  AND table_name = 'job_offers' AND column_name = 'source'"
                                ") "
                                "AND EXISTS ("
                                "  SELECT 1 FROM information_schema.columns "
                                "  WHERE table_schema = current_schema() "
                                "  AND table_name = 'job_offers' AND column_name = 'posted_at'"
                                ")"
                            )
                        )
                    ).scalar()
                    if ready_row:
                        return
                await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await conn.run_sync(Base.metadata.create_all)
            await ensure_offer_extra_columns(conn)
            if conn.dialect.name == "postgresql":
                if create_search_indexes:
                    await ensure_postgres_search_indexes(conn)
                else:
                    await ensure_postgres_keywords_jsonb(conn)

    async def ensure_search_indexes(self, analyze: bool = False) -> None:
        """Idempotently create HNSW + GIN indexes on PostgreSQL (and optionally ANALYZE)."""
        async with self.engine.begin() as conn:
            if conn.dialect.name != "postgresql":
                return
            await ensure_postgres_search_indexes(conn)
            if analyze:
                await conn.execute(text("ANALYZE job_offers"))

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


async def cleanup_expired_pii(session: AsyncSession, retention_days: int) -> int:
    """Purge stored CV runs and candidate profile PII older than `retention_days`."""
    if retention_days <= 0:
        return 0
    cutoff = datetime.now(UTC) - timedelta(days=retention_days)
    runs_del = await session.execute(
        delete(CvRunModel).where(CvRunModel.created_at < cutoff)
    )
    prof_del = await session.execute(
        delete(CandidateProfileModel).where(CandidateProfileModel.created_at < cutoff)
    )
    removed = int(runs_del.rowcount or 0) + int(prof_del.rowcount or 0)
    if removed > 0:
        await session.commit()
    return removed


async def get_db_session() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency yielding an AsyncSession."""
    manager = get_db_manager()
    async with manager.session_factory() as session:
        yield session
