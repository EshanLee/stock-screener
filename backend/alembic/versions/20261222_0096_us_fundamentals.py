"""Store SEC EDGAR XBRL frame facts, US growth derived from them, and Finnhub metrics.

Additive: four new tables no existing reader touches.
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "20261222_0096"
down_revision = "20261222_0095"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "us_sec_facts",
        sa.Column("cik", sa.Integer(), primary_key=True),
        sa.Column("concept", sa.String(128), primary_key=True),
        sa.Column("period_start", sa.Date(), primary_key=True),
        sa.Column("period_end", sa.Date(), primary_key=True),
        sa.Column("value", sa.Float(), nullable=False),
        sa.Column("accn", sa.String(32)),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "us_sec_frame_fetches",
        sa.Column("concept", sa.String(128), primary_key=True),
        sa.Column("period", sa.String(10), primary_key=True),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("rows", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_error", sa.String(500)),
    )
    op.create_table(
        "us_derived_growth",
        sa.Column("symbol", sa.String(20), primary_key=True),
        sa.Column("cik", sa.Integer(), nullable=False),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("quarter_end", sa.Date(), nullable=False),
        sa.Column(
            "metrics",
            sa.JSON().with_variant(postgresql.JSONB(), "postgresql"),
            nullable=False,
        ),
        sa.Column("computed_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "us_finnhub_metrics",
        sa.Column("symbol", sa.String(20), primary_key=True),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("metrics", sa.JSON().with_variant(postgresql.JSONB(), "postgresql")),
        sa.Column("last_error", sa.String(500)),
    )


def downgrade() -> None:
    op.drop_table("us_finnhub_metrics")
    op.drop_table("us_derived_growth")
    op.drop_table("us_sec_frame_fetches")
    op.drop_table("us_sec_facts")
