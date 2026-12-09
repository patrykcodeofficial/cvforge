"""One-time / repeatable bulk importer from JobNow SQLite (~16k offers) into cvforge PostgreSQL/SQLite.

Usage:
    python scripts/import_jobnow.py --database-url "postgresql://..."
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Allow running directly via `python scripts/import_jobnow.py` without PYTHONPATH tweaks
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sqlalchemy import delete, func, select  # noqa: E402
from sqlalchemy.dialects.postgresql import insert as pg_insert  # noqa: E402
from sqlalchemy.dialects.sqlite import insert as sqlite_insert  # noqa: E402
from sqlalchemy.ext.asyncio import AsyncSession  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.db.models import JobOfferModel  # noqa: E402
from app.db.seed import SEED_SLUGS  # noqa: E402
from app.db.session import DatabaseManager  # noqa: E402
from app.services.embeddings import LocalHashEmbeddingProvider  # noqa: E402
from app.services.skills import detect_language  # noqa: E402
from app.services.sync import (  # noqa: E402
    _format_salaries,
    _format_work_mode,
    _normalize_keywords,
    _parse_posted_at_value,
)

DEFAULT_SOURCE_PATH = r"C:\WebSeoProjects\JobNow\mcp\.data\jobnow.sqlite"


@dataclass(frozen=True)
class ImportStats:
    source_rows: int
    upserted: int
    purged_seeds: int
    total_offers_in_db: int
    elapsed_seconds: float


def _safe_json_list(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def _transform_source_row(
    row: sqlite3.Row,
    embedder: LocalHashEmbeddingProvider,
) -> dict[str, Any]:
    offer_id = int(row["id"])
    raw_slug = str(row["slug"] or f"{offer_id}-offer").strip()[:120]
    url_str = str(row["url"] or "").strip()[:300] or None
    title = (str(row["title"] or "").strip() or raw_slug)[:200]
    company = (str(row["company"] or "").strip() or "Unknown Company")[:140]

    raw_cities = [c.strip() for c in _safe_json_list(row["cities"]) if isinstance(c, str) and c.strip()]
    city = (raw_cities[0] if raw_cities else "Polska")[:100]

    work_mode = _format_work_mode(
        [m for m in _safe_json_list(row["work_modes"]) if isinstance(m, str)]
    )[:60]
    salary = _format_salaries(
        [s for s in _safe_json_list(row["salaries"]) if isinstance(s, dict)]
    )[:100]
    seniority = (str(row["seniority"] or "mid").strip().lower() or "mid")[:40]

    raw_desc = str(row["description"] or "").strip()
    description = raw_desc if raw_desc else f"{title} — {company} ({city}, {work_mode})."

    raw_keywords = [k for k in _safe_json_list(row["keywords"]) if isinstance(k, str)]
    keywords = _normalize_keywords(raw_keywords, f"{title}\n{description}")
    language = detect_language(f"{title}\n{description}")

    embed_text = (
        f"{title} {company} {seniority} "
        f"{' '.join(keywords)} {description[:1200]}"
    )
    embedding = embedder.embed_sync(embed_text)

    raw_source = str(row["source"] or "").strip()[:120] or None
    row_cols = set(row.keys())
    posted_at = _parse_posted_at_value(row["posted_at"]) if "posted_at" in row_cols else None
    return {
        "slug": raw_slug,
        "title": title,
        "company": company,
        "city": city,
        "work_mode": work_mode,
        "salary": salary,
        "seniority": seniority,
        "language": language,
        "keywords": keywords,
        "description": description,
        "url": url_str,
        "source": raw_source,
        "posted_at": posted_at,
        "embedding": embedding,
    }


async def _bulk_upsert_batch(
    session: AsyncSession,
    dialect_name: str,
    batch: list[dict[str, Any]],
) -> int:
    if not batch:
        return 0

    # Deduplicate by slug within batch so ON CONFLICT DO UPDATE never hits the same key twice
    deduped: list[dict[str, Any]] = []
    seen_slugs: set[str] = set()
    for item in batch:
        slug = item["slug"]
        if slug in seen_slugs:
            continue
        seen_slugs.add(slug)
        deduped.append(item)

    if dialect_name == "postgresql":
        stmt = pg_insert(JobOfferModel).values(deduped)
    else:
        stmt = sqlite_insert(JobOfferModel).values(deduped)

    stmt = stmt.on_conflict_do_update(
        index_elements=["slug"],
        set_={
            "title": stmt.excluded.title,
            "company": stmt.excluded.company,
            "city": stmt.excluded.city,
            "work_mode": stmt.excluded.work_mode,
            "salary": stmt.excluded.salary,
            "seniority": stmt.excluded.seniority,
            "language": stmt.excluded.language,
            "keywords": stmt.excluded.keywords,
            "description": stmt.excluded.description,
            "url": stmt.excluded.url,
            "source": stmt.excluded.source,
            "posted_at": stmt.excluded.posted_at,
            "embedding": stmt.excluded.embedding,
        },
    )
    await session.execute(stmt)
    return len(deduped)


async def import_jobnow_offers(
    source_path: str | Path = DEFAULT_SOURCE_PATH,
    database_url: str | None = None,
    batch_size: int = 500,
    limit: int | None = None,
    purge_seeds: bool = True,
    db_manager: DatabaseManager | None = None,
    verbose: bool = True,
) -> ImportStats:
    """Stream active offers from JobNow SQLite and bulk-upsert with embeddings into cvforge DB."""
    src_file = Path(source_path).resolve()
    if not src_file.exists():
        raise FileNotFoundError(f"Source SQLite database not found: {src_file}")

    started = time.perf_counter()
    embedder = LocalHashEmbeddingProvider()

    owns_manager = db_manager is None
    target_url = database_url or os.getenv("DATABASE_URL") or get_settings().database_url
    manager = db_manager or DatabaseManager(target_url)

    src_uri = f"file:{src_file.as_posix()}?mode=ro"
    src_conn = sqlite3.connect(src_uri, uri=True)
    src_conn.row_factory = sqlite3.Row

    try:
        # Ensure base schema + JSONB column type before loading; build HNSW/GIN AFTER bulk load
        await manager.init_schema(create_search_indexes=False)

        total_active = int(
            src_conn.execute("SELECT COUNT(*) FROM offers WHERE is_expired = 0").fetchone()[0]
        )
        planned_total = min(total_active, limit) if limit is not None else total_active

        query = (
            "SELECT id, slug, url, title, company, seniority, work_modes, "
            "cities, keywords, salaries, description, source, posted_at "
            "FROM offers WHERE is_expired = 0 ORDER BY id DESC"
        )
        params: tuple[Any, ...] = ()
        if limit is not None:
            query += " LIMIT ?"
            params = (limit,)

        cursor = src_conn.execute(query, params)

        source_rows = 0
        upserted = 0
        purged_seeds = 0

        async with manager.session_factory() as session:
            dialect_name = session.bind.dialect.name if session.bind is not None else "sqlite"
            effective_batch = max(1, min(batch_size, 250) if dialect_name == "sqlite" else batch_size)

            while True:
                raw_chunk = cursor.fetchmany(effective_batch)
                if not raw_chunk:
                    break
                source_rows += len(raw_chunk)
                payload = [_transform_source_row(row, embedder) for row in raw_chunk]
                written = await _bulk_upsert_batch(session, dialect_name, payload)
                await session.commit()
                upserted += written

                if verbose:
                    elapsed = time.perf_counter() - started
                    pct = (source_rows / planned_total * 100.0) if planned_total else 100.0
                    print(
                        f"Imported {source_rows:,}/{planned_total:,} ({pct:5.1f}%) "
                        f"[{elapsed:.1f}s]",
                        flush=True,
                    )

            if purge_seeds and upserted > 0 and SEED_SLUGS:
                del_res = await session.execute(
                    delete(JobOfferModel).where(JobOfferModel.slug.in_(SEED_SLUGS))
                )
                purged_seeds = int(del_res.rowcount or 0)
                if purged_seeds > 0:
                    await session.commit()

            total_in_db = int(
                (await session.scalar(select(func.count()).select_from(JobOfferModel))) or 0
            )

        # Build HNSW + GIN indexes and run ANALYZE after bulk load for fast query planning
        await manager.ensure_search_indexes(analyze=True)

        elapsed_total = round(time.perf_counter() - started, 2)
        if verbose:
            print(
                f"Done: upserted={upserted:,}, purged_seeds={purged_seeds}, "
                f"total_offers_in_db={total_in_db:,} in {elapsed_total:.2f}s",
                flush=True,
            )

        return ImportStats(
            source_rows=source_rows,
            upserted=upserted,
            purged_seeds=purged_seeds,
            total_offers_in_db=total_in_db,
            elapsed_seconds=elapsed_total,
        )
    finally:
        src_conn.close()
        if owns_manager:
            await manager.dispose()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bulk import active offers from JobNow SQLite into cvforge database."
    )
    parser.add_argument(
        "--source",
        default=DEFAULT_SOURCE_PATH,
        help=f"Path to source jobnow.sqlite (default: {DEFAULT_SOURCE_PATH})",
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="Target DATABASE_URL (defaults to DATABASE_URL env var or app settings)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="Rows per upsert batch (default: 500)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max rows to import (for dry runs / tests)",
    )
    parser.add_argument(
        "--purge-seeds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Remove initial demo seed offers after import (default: True)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    asyncio.run(
        import_jobnow_offers(
            source_path=args.source,
            database_url=args.database_url,
            batch_size=args.batch_size,
            limit=args.limit,
            purge_seeds=args.purge_seeds,
            verbose=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
