"""Unit tests for the JobNow SQLite -> cvforge bulk importer (`scripts/import_jobnow.py`)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from sqlalchemy import select

from app.db.models import JobOfferModel
from app.db.seed import SEED_SLUGS
from app.db.session import DatabaseManager
from scripts.import_jobnow import import_jobnow_offers

_JOBNOW_OFFERS_DDL = """
CREATE TABLE offers (
    id              INTEGER PRIMARY KEY,
    slug            TEXT    NOT NULL,
    url             TEXT    NOT NULL,
    title           TEXT    NOT NULL,
    company         TEXT    NOT NULL,
    seniority       TEXT,
    work_modes      TEXT    NOT NULL,
    workload_types  TEXT    NOT NULL,
    contract_types  TEXT    NOT NULL,
    cities          TEXT    NOT NULL,
    keywords        TEXT    NOT NULL,
    roles           TEXT    NOT NULL,
    categories      TEXT    NOT NULL,
    salaries        TEXT    NOT NULL,
    posted_at       TEXT,
    is_expired      INTEGER NOT NULL,
    source          TEXT,
    description     TEXT,
    details_source  TEXT    NOT NULL,
    sitemap_lastmod TEXT,
    fetched_at      TEXT    NOT NULL,
    search_tokens   TEXT    NOT NULL
)
"""


def _create_sample_jobnow_sqlite(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.execute(_JOBNOW_OFFERS_DDL)

    long_prefix = "990003-" + ("a" * 120)
    rows = [
        (
            990001,
            "990001-python-ai-novalab",
            "https://czyjesteldorado.pl/praca/990001-python-ai-novalab",
            "Junior Python & React Developer",
            "NovaLab Sp. z o.o.",
            "junior",
            json.dumps(["remote"]),
            json.dumps(["full_time"]),
            json.dumps(["b2b"]),
            json.dumps(["Warszawa", "Kraków"]),
            json.dumps(["postgres", "ts", "React.js", "FastAPI"]),
            json.dumps(["Fullstack"]),
            json.dumps(["Python"]),
            json.dumps(
                [{"contractType": "b2b", "period": "hour", "currency": "PLN", "min": 180, "max": 220}]
            ),
            "2026-12-08",
            0,
            "justjoin.it",
            "Wymagania: Python, FastAPI, PostgreSQL, React, TypeScript. Praca zdalna.",
            "next_flight",
            "2026-12-08T10:00:00Z",
            "2026-12-08T10:05:00Z",
            " python fastapi react ",
        ),
        (
            990002,
            "990002-cloud-data-deloitte",
            "https://czyjesteldorado.pl/praca/990002-cloud-data-deloitte",
            "Senior Data Engineer (Python)",
            "DataHub",
            "senior",
            json.dumps(["hybrid"]),
            json.dumps(["full_time"]),
            json.dumps(["b2b"]),
            json.dumps(["Gdańsk"]),
            json.dumps(["Python", "SQL", "Docker"]),
            json.dumps(["Data"]),
            json.dumps(["Data"]),
            json.dumps(
                [{"contractType": "b2b", "period": "day", "currency": "PLN", "min": 1000, "max": 1200}]
            ),
            "2026-12-08",
            0,
            "nofluffjobs",
            None,  # NULL description must cleanly fall back to synthetic summary
            "json_ld",
            "2026-12-08T09:00:00Z",
            "2026-12-08T09:05:00Z",
            " python sql docker ",
        ),
        # Two rows that collide when slug is truncated to 120 chars (tests intra-batch dedupe)
        (
            990003,
            long_prefix + "-v1",
            "https://czyjesteldorado.pl/praca/990003-v1",
            "Backend Developer (Go)",
            "MeshCo",
            "mid",
            json.dumps(["office"]),
            json.dumps(["full_time"]),
            json.dumps(["uop"]),
            json.dumps([]),
            json.dumps(["Go", "Docker"]),
            json.dumps(["Backend"]),
            json.dumps(["Go"]),
            json.dumps([]),
            "2026-12-08",
            0,
            "justjoin.it",
            "Requirements: production Go services and Docker.",
            "next_flight",
            "2026-12-08T08:00:00Z",
            "2026-12-08T08:05:00Z",
            " go docker ",
        ),
        (
            990004,
            long_prefix + "-v2",
            "https://czyjesteldorado.pl/praca/990004-v2",
            "Backend Developer (Go) Duplicate",
            "MeshCo",
            "mid",
            json.dumps(["remote"]),
            json.dumps(["full_time"]),
            json.dumps(["b2b"]),
            json.dumps(["Wrocław"]),
            json.dumps(["Go", "Kubernetes"]),
            json.dumps(["Backend"]),
            json.dumps(["Go"]),
            json.dumps([]),
            "2026-12-08",
            0,
            "justjoin.it",
            "Requirements: Go and Kubernetes.",
            "next_flight",
            "2026-12-08T08:30:00Z",
            "2026-12-08T08:35:00Z",
            " go kubernetes ",
        ),
        # Expired offer must be excluded
        (
            990005,
            "990005-expired-offer",
            "https://czyjesteldorado.pl/praca/990005-expired-offer",
            "Expired Role",
            "OldCo",
            "mid",
            json.dumps(["remote"]),
            json.dumps(["full_time"]),
            json.dumps(["b2b"]),
            json.dumps(["Warszawa"]),
            json.dumps(["Java"]),
            json.dumps(["Backend"]),
            json.dumps(["Java"]),
            json.dumps([]),
            "2025-01-01",
            1,
            "justjoin.it",
            "Expired listing.",
            "next_flight",
            "2025-01-01T00:00:00Z",
            "2025-01-01T00:05:00Z",
            " java ",
        ),
    ]
    conn.executemany(
        "INSERT INTO offers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    conn.commit()
    conn.close()


async def test_import_jobnow_offers_normalizes_dedupes_purges_seeds_and_is_idempotent(
    tmp_path: Path,
    db_manager: DatabaseManager,
) -> None:
    source_db = tmp_path / "jobnow.sqlite"
    _create_sample_jobnow_sqlite(source_db)

    stats1 = await import_jobnow_offers(
        source_path=source_db,
        batch_size=10,
        purge_seeds=True,
        db_manager=db_manager,
        verbose=False,
    )
    assert stats1.source_rows == 4  # 5th row is expired
    assert stats1.upserted == 3  # 2 truncated-slug duplicates collapse cleanly to 1
    assert stats1.purged_seeds == len(SEED_SLUGS)
    assert stats1.total_offers_in_db == 3

    async with db_manager.session_factory() as session:
        offers = {
            o.slug: o for o in (await session.scalars(select(JobOfferModel))).all()
        }
        assert len(offers) == 3
        assert not (set(offers.keys()) & SEED_SLUGS)

        first = offers["990001-python-ai-novalab"]
        assert first.work_mode == "Zdalnie"
        assert first.city == "Warszawa"
        assert first.salary == "180 – 220 PLN/h"
        assert first.language == "pl"
        assert set(first.keywords) == {"PostgreSQL", "TypeScript", "React", "FastAPI"}
        assert first.embedding is not None
        assert len(first.embedding) == 64

        second = offers["990002-cloud-data-deloitte"]
        assert second.work_mode == "Hybryda"
        assert second.salary == "1 000 – 1 200 PLN/d"
        assert "Senior Data Engineer (Python)" in second.description
        assert second.embedding is not None and len(second.embedding) == 64

    # Re-running the import is idempotent (upsert updates existing slugs without duplicating rows)
    stats2 = await import_jobnow_offers(
        source_path=source_db,
        batch_size=10,
        purge_seeds=True,
        db_manager=db_manager,
        verbose=False,
    )
    assert stats2.purged_seeds == 0
    assert stats2.total_offers_in_db == 3
