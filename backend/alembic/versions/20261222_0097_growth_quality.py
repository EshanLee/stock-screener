"""Store per-field growth quality on stock_fundamentals.

Additive and nullable: rows read None until the next growth refresh fills it.
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "20261222_0097"
down_revision = "20261222_0096"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "stock_fundamentals",
        sa.Column(
            "growth_quality",
            sa.JSON().with_variant(postgresql.JSONB(), "postgresql"),
            nullable=True,
        ),
    )


def downgrade() -> None:
    op.drop_column("stock_fundamentals", "growth_quality")
