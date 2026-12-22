"""Create tw_trading_restrictions for TWSE / TPEx disposition and altered-trading lists."""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "20261223_0099"
down_revision = "20261223_0098"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "tw_trading_restrictions",
        sa.Column("symbol", sa.String(20), primary_key=True),
        sa.Column("kind", sa.String(32), primary_key=True),
        sa.Column("effective_date", sa.Date(), primary_key=True),
        sa.Column("end_date", sa.Date(), nullable=True),
        sa.Column("reason", sa.String(200), nullable=True),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("tw_trading_restrictions")
