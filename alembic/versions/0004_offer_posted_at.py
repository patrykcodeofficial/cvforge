"""Add posted_at timestamp column and index to job_offers for date sorting.

Revision ID: 0004_offer_posted_at
Revises: 0003_offer_apply_url
Create Date: 2026-12-09
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0004_offer_posted_at"
down_revision: str | Sequence[str] | None = "0003_offer_apply_url"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("ALTER TABLE job_offers ADD COLUMN IF NOT EXISTS posted_at TIMESTAMPTZ")
        op.execute("CREATE INDEX IF NOT EXISTS ix_job_offers_posted_at ON job_offers (posted_at)")
        return

    inspector = sa.inspect(bind)
    existing = {col["name"] for col in inspector.get_columns("job_offers")}
    if "posted_at" not in existing:
        op.add_column("job_offers", sa.Column("posted_at", sa.DateTime(timezone=True), nullable=True))
    existing_idx = {idx["name"] for idx in inspector.get_indexes("job_offers")}
    if "ix_job_offers_posted_at" not in existing_idx:
        op.create_index("ix_job_offers_posted_at", "job_offers", ["posted_at"])


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("DROP INDEX IF EXISTS ix_job_offers_posted_at")
        op.execute("ALTER TABLE job_offers DROP COLUMN IF EXISTS posted_at")
        return

    inspector = sa.inspect(bind)
    existing_idx = {idx["name"] for idx in inspector.get_indexes("job_offers")}
    if "ix_job_offers_posted_at" in existing_idx:
        op.drop_index("ix_job_offers_posted_at", table_name="job_offers")
    existing = {col["name"] for col in inspector.get_columns("job_offers")}
    if "posted_at" in existing:
        op.drop_column("job_offers", "posted_at")
