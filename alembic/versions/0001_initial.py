"""Initial cvforge schema (job_offers, candidate_profiles, cv_runs).

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-08
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from pgvector.sqlalchemy import Vector

from alembic import op

revision: str = "0001_initial"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    is_pg = bind.dialect.name == "postgresql"

    if is_pg:
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    embedding_type = Vector(64) if is_pg else sa.JSON()

    op.create_table(
        "job_offers",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("slug", sa.String(length=120), nullable=False, unique=True),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("company", sa.String(length=140), nullable=False),
        sa.Column("city", sa.String(length=100), nullable=False),
        sa.Column("work_mode", sa.String(length=60), nullable=False),
        sa.Column("salary", sa.String(length=100), nullable=False),
        sa.Column("seniority", sa.String(length=40), nullable=False),
        sa.Column("language", sa.String(length=8), nullable=False, server_default="pl"),
        sa.Column("keywords", sa.JSON(), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("url", sa.String(length=300), nullable=True),
        sa.Column("embedding", embedding_type, nullable=True),
    )
    op.create_index("ix_job_offers_slug", "job_offers", ["slug"], unique=True)

    op.create_table(
        "candidate_profiles",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("name", sa.String(length=160), nullable=False),
        sa.Column("email", sa.String(length=160), nullable=False, server_default=""),
        sa.Column("location", sa.String(length=120), nullable=True),
        sa.Column("role", sa.String(length=160), nullable=False, server_default=""),
        sa.Column("links", sa.JSON(), nullable=False),
        sa.Column("skills", sa.JSON(), nullable=False),
        sa.Column("experience", sa.JSON(), nullable=False),
        sa.Column("projects", sa.JSON(), nullable=False),
        sa.Column("education", sa.JSON(), nullable=False),
        sa.Column("languages", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "cv_runs",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column(
            "profile_id",
            sa.String(length=36),
            sa.ForeignKey("candidate_profiles.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("offer_title", sa.String(length=200), nullable=False, server_default=""),
        sa.Column("offer_company", sa.String(length=140), nullable=False, server_default=""),
        sa.Column("language", sa.String(length=8), nullable=False, server_default="pl"),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="verified"),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("hallucination_violations", sa.JSON(), nullable=False),
        sa.Column("fits_one_page", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("latency_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("provider", sa.String(length=40), nullable=False, server_default="local"),
        sa.Column("cv_json", sa.JSON(), nullable=False),
        sa.Column("rendered_html", sa.Text(), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_cv_runs_profile_id", "cv_runs", ["profile_id"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_cv_runs_profile_id", table_name="cv_runs")
    op.drop_table("cv_runs")
    op.drop_table("candidate_profiles")
    op.drop_index("ix_job_offers_slug", table_name="job_offers")
    op.drop_table("job_offers")
