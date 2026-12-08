"""Add PostgreSQL JSONB GIN + pgvector HNSW search indexes for 16k+ job offers.

Revision ID: 0002_search_indexes
Revises: 0001_initial
Create Date: 2026-12-08
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0002_search_indexes"
down_revision: str | Sequence[str] | None = "0001_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return

    data_type = bind.execute(
        sa.text(
            "SELECT data_type FROM information_schema.columns "
            "WHERE table_schema = current_schema() "
            "AND table_name = 'job_offers' "
            "AND column_name = 'keywords'"
        )
    ).scalar()
    if data_type and str(data_type).lower() != "jsonb":
        op.execute(
            "ALTER TABLE job_offers "
            "ALTER COLUMN keywords TYPE jsonb USING keywords::jsonb"
        )

    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_job_offers_embedding_hnsw "
        "ON job_offers USING hnsw (embedding vector_cosine_ops)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_job_offers_keywords_gin "
        "ON job_offers USING gin (keywords)"
    )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return

    op.execute("DROP INDEX IF EXISTS ix_job_offers_keywords_gin")
    op.execute("DROP INDEX IF EXISTS ix_job_offers_embedding_hnsw")
