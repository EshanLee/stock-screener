"""Track per-stock TW provider fetches and store derived growth fields.

Additive: two new tables no existing reader touches.
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "20261222_0095"
down_revision = "20261222_0094"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "tw_provider_fetch_states",
        sa.Column("symbol", sa.String(20), primary_key=True),
        sa.Column("dataset", sa.String(64), primary_key=True),
        sa.Column("last_attempt_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_success_at", sa.DateTime(timezone=True)),
        sa.Column("last_status", sa.String(32), nullable=False),
        sa.Column("last_error", sa.String(500)),
        sa.Column("latest_period", sa.Date()),
    )
    op.create_table(
        "tw_derived_growth",
        sa.Column("symbol", sa.String(20), primary_key=True),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("quarter_end", sa.Date(), nullable=False),
        sa.Column(
            "metrics",
            sa.JSON().with_variant(postgresql.JSONB(), "postgresql"),
            nullable=False,
        ),
        sa.Column("computed_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("tw_derived_growth")
    op.drop_table("tw_provider_fetch_states")
