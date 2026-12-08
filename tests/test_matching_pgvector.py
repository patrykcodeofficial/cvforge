"""Regression tests for pgvector cosine_distance comparator and PostgreSQL matching path."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.dialects import postgresql

from app.db.models import EmbeddingVector, JobOfferModel
from app.schemas.offer import OfferMatchRequest
from app.services.matching import match_job_offers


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


class _FakePgResult:
    def __init__(self, rows: list[tuple[JobOfferModel, float | None]]) -> None:
        self._rows = rows

    def all(self) -> list[tuple[JobOfferModel, float | None]]:
        return self._rows


class _FakePgSession:
    def __init__(self, rows: list[tuple[JobOfferModel, float | None]]) -> None:
        self.bind = SimpleNamespace(dialect=postgresql.asyncpg.dialect())
        self._rows = rows
        self.executed_stmts: list[Any] = []

    async def execute(self, stmt: Any) -> _FakePgResult:
        self.executed_stmts.append(stmt)
        return _FakePgResult(self._rows)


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
        [
            (offer_good, 0.2),
            (offer_nan, float("nan")),
            (offer_null, None),
        ]
    )

    resp = await match_job_offers(
        session=fake_session,  # type: ignore[arg-type]
        request=OfferMatchRequest(
            role="Python AI Engineer",
            skills=["Python", "FastAPI", "PostgreSQL"],
            limit=5,
        ),
    )

    assert len(fake_session.executed_stmts) == 1
    assert resp.total_offers == 3
    assert resp.matches[0].offer.slug == "python-ai-1"
    assert resp.matches[0].match_pct == 100
    assert resp.matches[0].semantic_score == pytest.approx(0.8)
    for item in resp.matches:
        assert 0 <= item.match_pct <= 100
        assert 0.0 <= item.semantic_score <= 1.0
