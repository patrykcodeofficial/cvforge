"""SQLAlchemy 2.0 async ORM models for job offers, candidate profiles, and CV runs."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.dialects import postgresql
from sqlalchemy.engine.interfaces import Dialect
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import TypeDecorator

from app.services.embeddings import DEFAULT_EMBEDDING_DIM


class EmbeddingVector(TypeDecorator[list[float]]):
    """Cross-database embedding column: pgvector Vector(dim) on PostgreSQL, JSON on SQLite."""

    impl = JSON
    cache_ok = True

    class Comparator(TypeDecorator.Comparator[list[float]]):
        """Expose pgvector distance operators (`<=>`, `<->`, `<#>`, `<+>`) through TypeDecorator."""

        def l2_distance(self, other: Any) -> Any:
            return self.op("<->", return_type=Float)(other)

        def max_inner_product(self, other: Any) -> Any:
            return self.op("<#>", return_type=Float)(other)

        def cosine_distance(self, other: Any) -> Any:
            return self.op("<=>", return_type=Float)(other)

        def l1_distance(self, other: Any) -> Any:
            return self.op("<+>", return_type=Float)(other)

    comparator_factory = Comparator

    def __init__(self, dim: int = DEFAULT_EMBEDDING_DIM) -> None:
        super().__init__()
        self.dim = dim

    def load_dialect_impl(self, dialect: Dialect) -> Any:
        if dialect.name == "postgresql":
            return dialect.type_descriptor(Vector(self.dim))
        return dialect.type_descriptor(JSON())

    def process_bind_param(self, value: list[float] | None, dialect: Dialect) -> Any:
        if value is None:
            return None
        return [float(x) for x in value]

    def process_result_value(self, value: Any, dialect: Dialect) -> list[float] | None:
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip().strip("[]")
            if not stripped:
                return []
            return [float(x) for x in stripped.split(",") if x.strip()]
        return [float(x) for x in value]


class Base(DeclarativeBase):
    """Declarative base for cvforge ORM models."""


class JobOfferModel(Base):
    """Indexed IT job offer with normalized keywords and semantic vector embedding."""

    __tablename__ = "job_offers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    slug: Mapped[str] = mapped_column(String(120), unique=True, index=True, nullable=False)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    company: Mapped[str] = mapped_column(String(140), nullable=False)
    city: Mapped[str] = mapped_column(String(100), nullable=False)
    work_mode: Mapped[str] = mapped_column(String(60), nullable=False)
    salary: Mapped[str] = mapped_column(String(100), nullable=False)
    seniority: Mapped[str] = mapped_column(String(40), nullable=False)
    language: Mapped[str] = mapped_column(String(8), nullable=False, default="pl")
    keywords: Mapped[list[str]] = mapped_column(
        JSON().with_variant(postgresql.JSONB(), "postgresql"),
        nullable=False,
        default=list,
    )
    description: Mapped[str] = mapped_column(Text, nullable=False)
    url: Mapped[str | None] = mapped_column(String(300), nullable=True)
    apply_url: Mapped[str | None] = mapped_column(String(300), nullable=True)
    source: Mapped[str | None] = mapped_column(String(120), nullable=True)
    posted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        index=True,
    )
    embedding: Mapped[list[float] | None] = mapped_column(
        EmbeddingVector(DEFAULT_EMBEDDING_DIM),
        nullable=True,
    )


class CandidateProfileModel(Base):
    """Persisted candidate profile snapshot."""

    __tablename__ = "candidate_profiles"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    email: Mapped[str] = mapped_column(String(160), nullable=False, default="")
    location: Mapped[str | None] = mapped_column(String(120), nullable=True)
    role: Mapped[str] = mapped_column(String(160), nullable=False, default="")
    links: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    skills: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    experience: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    projects: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    education: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    languages: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
    )


class CvRunModel(Base):
    """Recorded CV generation run with verification metadata and rendered ATS HTML."""

    __tablename__ = "cv_runs"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
    )
    profile_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("candidate_profiles.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    offer_title: Mapped[str] = mapped_column(String(200), nullable=False, default="")
    offer_company: Mapped[str] = mapped_column(String(140), nullable=False, default="")
    language: Mapped[str] = mapped_column(String(8), nullable=False, default="pl")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="verified")
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    hallucination_violations: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    fits_one_page: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    provider: Mapped[str] = mapped_column(String(40), nullable=False, default="local")
    cv_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    rendered_html: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
    )
