"""Regression tests for pgvector cosine_distance, 2-stage PG retrieval (GIN+HNSW), and pagination."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.dialects import postgresql

from app.db.models import EmbeddingVector, JobOfferModel
from app.schemas.offer import OfferMatchRequest
from app.services.matching import (
    MAX_MATCH_RESULTS,
    build_pg_fallback_candidate_stmt,
    build_pg_lexical_candidate_stmt,
    build_pg_vector_candidate_stmt,
    match_job_offers,
)


def test_embedding_vector_cosine_distance_compiles_for_asyncpg() -> None:
    dialect = postgresql.asyncpg.dialect()
    query_vec = [0.25, 0.5, 0.75, 0.0]

    distance_expr = JobOfferModel.embedding.cosine_distance(query_vec).label("distance")
    stmt = select(JobOfferModel, distance_expr).order_by(distance_expr)
    compiled = stmt.compile(dialect=dialect)

    sql = str(compiled)
    assert "job_offers.embedding <=> $1 AS distance" in sql
    assert "ORDER BY distance" in sql

    bind_param = next(iter(compiled.binds.values()))
    bound_type = bind_param.type.dialect_impl(dialect)
    processor = bound_type.bind_processor(dialect)
    assert processor is not None
    assert processor(query_vec) == "[0.25,0.5,0.75,0.0]"


def test_pg_two_stage_queries_compile_gin_and_hnsw_without_description() -> None:
    dialect = postgresql.asyncpg.dialect()
    query_vec = [0.25, 0.5, 0.75, 0.0]

    # Channel A: JSONB GIN `?|` lexical query ordered by exact skill overlap count
    stmt_lex = build_pg_lexical_candidate_stmt(
        skill_terms=["Python", "PostgreSQL", "SQL"],
        query_vec=query_vec,
        limit=250,
    )
    sql_lex = str(stmt_lex.compile(dialect=dialect))
    assert "job_offers.keywords ?|" in sql_lex
    assert "TEXT[]" in sql_lex
    assert "jsonb_array_elements_text" in sql_lex
    assert "job_offers.embedding <=>" in sql_lex
    assert "LIMIT" in sql_lex
    assert "job_offers.description" not in sql_lex

    # Channel B: pgvector HNSW `<=>` vector query
    stmt_vec = build_pg_vector_candidate_stmt(query_vec=query_vec, limit=250)
    sql_vec = str(stmt_vec.compile(dialect=dialect))
    assert "job_offers.embedding IS NOT NULL" in sql_vec
    assert "ORDER BY job_offers.embedding <=> $1" in sql_vec
    assert "LIMIT" in sql_vec
    assert "job_offers.description" not in sql_vec

    # Fallback query (no skills, no query text)
    stmt_fb = build_pg_fallback_candidate_stmt(limit=250)
    sql_fb = str(stmt_fb.compile(dialect=dialect))
    assert "ORDER BY job_offers.id DESC" in sql_fb
    assert "job_offers.description" not in sql_fb


def test_embedding_vector_result_processor_handles_pgvector_text_and_lists() -> None:
    dialect = postgresql.asyncpg.dialect()
    ev = EmbeddingVector(4)
    dialect_impl = ev.dialect_impl(dialect)

    res_proc = dialect_impl.result_processor(dialect, None)
    assert res_proc is not None
    assert res_proc("[0.1,0.2,0.3,0.4]") == pytest.approx([0.1, 0.2, 0.3, 0.4])

    # Defensive parsing directly in process_result_value
    assert ev.process_result_value("[0.5, 1.0]", dialect) == [0.5, 1.0]
    assert ev.process_result_value([], dialect) == []
    assert ev.process_result_value(None, dialect) is None


def _to_lightweight_row(offer: JobOfferModel, dist: float | None) -> tuple[Any, ...]:
    return (
        offer.id,
        offer.slug,
        offer.title,
        offer.company,
        offer.city,
        offer.work_mode,
        offer.salary,
        offer.seniority,
        offer.language,
        list(offer.keywords or []),
        offer.url,
        dist,
    )


class _FakePgResult:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def all(self) -> list[tuple[Any, ...]]:
        return self._rows


class _FakePgSession:
    """Simulates PostgreSQL 2-stage retrieval: COUNT(*), GIN Channel A, HNSW Channel B, desc lookup."""

    def __init__(
        self,
        *,
        total_count: int,
        lexical_rows: list[tuple[JobOfferModel, float | None]],
        vector_rows: list[tuple[JobOfferModel, float | None]],
    ) -> None:
        self.bind = SimpleNamespace(dialect=postgresql.asyncpg.dialect())
        self._total_count = total_count
        self._lexical_rows = [_to_lightweight_row(o, d) for o, d in lexical_rows]
        self._vector_rows = [_to_lightweight_row(o, d) for o, d in vector_rows]
        self._desc_by_id: dict[int, str] = {
            o.id: o.description for o, _ in [*lexical_rows, *vector_rows]
        }
        self.executed_sql: list[str] = []
        self.hydrated_id_batches: list[list[int]] = []

    async def scalar(self, stmt: Any) -> int:
        sql = str(stmt.compile(dialect=self.bind.dialect))
        self.executed_sql.append(sql)
        return self._total_count

    async def execute(self, stmt: Any) -> _FakePgResult:
        compiled = stmt.compile(dialect=self.bind.dialect)
        sql = str(compiled)
        self.executed_sql.append(sql)

        if "job_offers.description" in sql:
            requested_ids: list[int] = []
            for val in compiled.params.values():
                if isinstance(val, (list, tuple)):
                    requested_ids.extend(int(v) for v in val)
                elif isinstance(val, int):
                    requested_ids.append(val)
            self.hydrated_id_batches.append(requested_ids)
            return _FakePgResult(
                [(oid, self._desc_by_id[oid]) for oid in requested_ids if oid in self._desc_by_id]
            )

        if "?|" in sql:
            return _FakePgResult(self._lexical_rows)

        return _FakePgResult(self._vector_rows)


@pytest.mark.asyncio
async def test_match_job_offers_postgresql_path_handles_normal_null_and_nan_distances() -> None:
    offer_good = JobOfferModel(
        id=1,
        slug="python-ai-1",
        title="Python AI Engineer",
        company="Acme",
        city="Warszawa",
        work_mode="Zdalnie",
        salary="15 000 - 20 000 PLN",
        seniority="mid",
        language="en",
        keywords=["Python", "FastAPI", "PostgreSQL"],
        description="Build FastAPI + PostgreSQL services.",
        url="https://example.com/1",
    )
    offer_nan = JobOfferModel(
        id=2,
        slug="python-ai-2",
        title="Backend Developer",
        company="Beta",
        city="Kraków",
        work_mode="Hybryda",
        salary="Widełki niepodane",
        seniority="junior",
        language="pl",
        keywords=["Python"],
        description="Backend Python.",
        url="https://example.com/2",
    )
    offer_null = JobOfferModel(
        id=3,
        slug="python-ai-3",
        title="Frontend Dev",
        company="Gamma",
        city="Gdańsk",
        work_mode="Zdalnie",
        salary="Widełki niepodane",
        seniority="junior",
        language="pl",
        keywords=["React"],
        description="React app.",
        url="https://example.com/3",
    )

    fake_session = _FakePgSession(
        total_count=16052,
        lexical_rows=[(offer_good, 0.2), (offer_nan, float("nan"))],
        vector_rows=[(offer_good, 0.2), (offer_null, None)],
    )

    resp = await match_job_offers(
        session=fake_session,  # type: ignore[arg-type]
        request=OfferMatchRequest(
            role="Python AI Engineer",
            skills=["Python", "FastAPI", "PostgreSQL"],
            limit=5,
            offset=0,
        ),
    )

    # Queries: COUNT(*), GIN direct Channel A (+ sparse implied fallback), HNSW Channel B, desc lookup
    assert len(fake_session.executed_sql) in (4, 5)
    assert any("?|" in sql for sql in fake_session.executed_sql)
    assert any("embedding IS NOT NULL" in sql for sql in fake_session.executed_sql)
    assert resp.total_offers == 16052
    assert resp.has_more is False
    assert resp.max_results == MAX_MATCH_RESULTS
    assert len(resp.matches) == 3
    assert resp.matches[0].offer.slug == "python-ai-1"
    assert resp.matches[0].match_pct == 100
    assert resp.matches[0].semantic_score == pytest.approx(0.8)
    assert resp.matches[0].offer.description == "Build FastAPI + PostgreSQL services."
    for item in resp.matches:
        assert 0 <= item.match_pct <= 100
        assert 0.0 <= item.semantic_score <= 1.0
        assert item.offer.description != ""


@pytest.mark.asyncio
async def test_pg_two_stage_pagination_and_top_50_cap() -> None:
    """Infinite scroll pages return 10 items each, hydrate only those 10 descriptions, and cap at 50."""
    candidates: list[tuple[JobOfferModel, float]] = []
    for idx in range(1, 65):
        offer = JobOfferModel(
            id=idx,
            slug=f"offer-{idx:03d}",
            title=f"Python Backend Developer #{idx}",
            company=f"Company {idx}",
            city="Warszawa",
            work_mode="Zdalnie",
            salary="12 000 - 16 000 PLN",
            seniority="mid",
            language="en",
            keywords=["Python", "FastAPI", "PostgreSQL", "Docker"],
            description=f"Full detailed description for offer #{idx}.",
            url=f"https://example.com/{idx}",
        )
        candidates.append((offer, round(0.05 + idx * 0.01, 4)))

    fake_session = _FakePgSession(
        total_count=16052,
        lexical_rows=candidates[:45],
        vector_rows=candidates[25:],
    )

    seen_ids: set[int] = set()
    all_pcts: list[int] = []
    for page_idx in range(5):
        offset = page_idx * 10
        resp = await match_job_offers(
            session=fake_session,  # type: ignore[arg-type]
            request=OfferMatchRequest(
                role="Python Backend Developer",
                skills=["Python", "FastAPI", "PostgreSQL"],
                limit=10,
                offset=offset,
            ),
        )
        assert resp.total_offers == 16052
        assert resp.offset == offset
        assert resp.limit == 10
        assert resp.max_results == 50
        assert len(resp.matches) == 10
        assert resp.has_more is (page_idx < 4)

        # Deferred description fetch only hydrated the 10 returned IDs for this page
        assert len(fake_session.hydrated_id_batches[-1]) == 10
        for item in resp.matches:
            assert item.offer.id not in seen_ids
            seen_ids.add(item.offer.id)
            assert item.offer.description == f"Full detailed description for offer #{item.offer.id}."
            all_pcts.append(item.match_pct)

    assert len(seen_ids) == 50
    assert all_pcts == sorted(all_pcts, reverse=True)
    # Top-50 cache: Page 0 ran Stage 1 (4-5 SQL queries), pages 1..4 ran only 1 description lookup each!
    assert len(fake_session.executed_sql) <= 9

    # Partial final slice clamped to MAX_MATCH_RESULTS=50
    tail_resp = await match_job_offers(
        session=fake_session,  # type: ignore[arg-type]
        request=OfferMatchRequest(
            role="Python Backend Developer",
            skills=["Python", "FastAPI", "PostgreSQL"],
            limit=10,
            offset=45,
        ),
    )
    assert len(tail_resp.matches) == 5
    assert tail_resp.has_more is False
