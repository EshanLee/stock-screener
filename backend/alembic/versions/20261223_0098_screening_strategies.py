"""Create screening_strategies for editable strategy definitions.

The built-in strategies are seeded by the application on first read, not
here, so a later release can add one without a migration.
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "20261223_0098"
down_revision = "20261222_0097"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "screening_strategies",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("key", sa.String(64), nullable=False),
        sa.Column("name", sa.String(100), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("market", sa.String(8), nullable=True),
        sa.Column("is_builtin", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column(
            "definition",
            sa.JSON().with_variant(postgresql.JSONB(), "postgresql"),
            nullable=False,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    op.create_index(
        "ix_screening_strategies_key", "screening_strategies", ["key"], unique=True
    )


def downgrade() -> None:
    op.drop_index("ix_screening_strategies_key", table_name="screening_strategies")
    op.drop_table("screening_strategies")
