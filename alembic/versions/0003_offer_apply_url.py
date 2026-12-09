"""Add apply_url and source columns to job_offers for direct portal redirects.

Revision ID: 0003_offer_apply_url
Revises: 0002_search_indexes
Create Date: 2026-12-09
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0003_offer_apply_url"
down_revision: str | Sequence[str] | None = "0002_search_indexes"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("ALTER TABLE job_offers ADD COLUMN IF NOT EXISTS apply_url VARCHAR(300)")
        op.execute("ALTER TABLE job_offers ADD COLUMN IF NOT EXISTS source VARCHAR(120)")
        return

    inspector = sa.inspect(bind)
    existing = {col["name"] for col in inspector.get_columns("job_offers")}
    if "apply_url" not in existing:
        op.add_column("job_offers", sa.Column("apply_url", sa.String(length=300), nullable=True))
    if "source" not in existing:
        op.add_column("job_offers", sa.Column("source", sa.String(length=120), nullable=True))


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("ALTER TABLE job_offers DROP COLUMN IF EXISTS source")
        op.execute("ALTER TABLE job_offers DROP COLUMN IF EXISTS apply_url")
        return

    inspector = sa.inspect(bind)
    existing = {col["name"] for col in inspector.get_columns("job_offers")}
    if "source" in existing:
        op.drop_column("job_offers", "source")
    if "apply_url" in existing:
        op.drop_column("job_offers", "apply_url")
