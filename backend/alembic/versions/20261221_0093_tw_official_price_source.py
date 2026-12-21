"""Record each price bar's source and TW official price reconciliations.

Additive: ``stock_prices.source`` is nullable with no default, so PostgreSQL
adds it without rewriting the table and every existing bar reads as the
default provider path (NULL). The reconciliation table is new and no existing
reader touches it.
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "20261221_0093"
down_revision = "20261216_0092"
branch_labels = None
depends_on = None

_TABLE = "tw_official_price_reconciliations"


def upgrade() -> None:
    op.add_column("stock_prices", sa.Column("source", sa.String(32), nullable=True))
    op.create_table(
        _TABLE,
        sa.Column("source", sa.String(32), primary_key=True),
        sa.Column("session_date", sa.Date(), primary_key=True),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("endpoint", sa.String(255), nullable=False),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("official_rows", sa.Integer(), nullable=False),
        sa.Column("universe_symbols", sa.Integer(), nullable=False),
        sa.Column("matched", sa.Integer(), nullable=False),
        sa.Column("inserted", sa.Integer(), nullable=False),
        sa.Column("price_corrected", sa.Integer(), nullable=False),
        sa.Column("volume_corrected", sa.Integer(), nullable=False),
        sa.Column("invalid_official", sa.Integer(), nullable=False),
        sa.Column("missing_official", sa.Integer(), nullable=False),
        sa.Column(
            "diffs",
            sa.JSON().with_variant(postgresql.JSONB(), "postgresql"),
            nullable=False,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table(_TABLE)
    with op.batch_alter_table("stock_prices") as batch:
        batch.drop_column("source")
