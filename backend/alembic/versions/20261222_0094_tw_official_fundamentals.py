"""Store TW official valuations, monthly revenue and quarterly financials.

Additive: three new tables no existing reader touches.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "20261222_0094"
down_revision = "20261221_0093"
branch_labels = None
depends_on = None


def _fetched_at() -> sa.Column:
    return sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False)


def upgrade() -> None:
    op.create_table(
        "tw_official_valuations",
        sa.Column("symbol", sa.String(20), primary_key=True),
        sa.Column("date", sa.Date(), primary_key=True),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("pe_ratio", sa.Float()),
        sa.Column("pb_ratio", sa.Float()),
        sa.Column("dividend_yield", sa.Float()),
        sa.Column("dividend_per_share", sa.Float()),
        _fetched_at(),
    )
    op.create_table(
        "tw_official_monthly_revenues",
        sa.Column("symbol", sa.String(20), primary_key=True),
        sa.Column("period_month", sa.Date(), primary_key=True),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("revenue", sa.BigInteger()),
        sa.Column("revenue_prev_month", sa.BigInteger()),
        sa.Column("revenue_last_year", sa.BigInteger()),
        sa.Column("mom_pct", sa.Float()),
        sa.Column("yoy_pct", sa.Float()),
        sa.Column("ytd_revenue", sa.BigInteger()),
        sa.Column("ytd_revenue_last_year", sa.BigInteger()),
        sa.Column("ytd_yoy_pct", sa.Float()),
        sa.Column("note", sa.String(500)),
        sa.Column("published_date", sa.Date()),
        _fetched_at(),
    )
    op.create_table(
        "tw_official_quarterly_financials",
        sa.Column("symbol", sa.String(20), primary_key=True),
        sa.Column("fiscal_year", sa.Integer(), primary_key=True),
        sa.Column("quarter", sa.Integer(), primary_key=True),
        sa.Column("basis", sa.String(16), primary_key=True),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("revenue", sa.BigInteger()),
        sa.Column("gross_profit", sa.BigInteger()),
        sa.Column("operating_income", sa.BigInteger()),
        sa.Column("non_operating_income", sa.BigInteger()),
        sa.Column("net_income", sa.BigInteger()),
        sa.Column("net_income_parent", sa.BigInteger()),
        sa.Column("eps_basic", sa.Float()),
        sa.Column("published_date", sa.Date()),
        _fetched_at(),
    )


def downgrade() -> None:
    op.drop_table("tw_official_quarterly_financials")
    op.drop_table("tw_official_monthly_revenues")
    op.drop_table("tw_official_valuations")
