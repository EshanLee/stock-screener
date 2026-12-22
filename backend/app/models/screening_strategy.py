"""Editable screening strategies (see app.domain.strategies.model)."""

from sqlalchemy import Boolean, Column, DateTime, Integer, String, Text
from sqlalchemy.sql import func

from ..database import Base
from .types import JsonColumn


class ScreeningStrategy(Base):
    """One named strategy: its conditions live in ``definition``."""

    __tablename__ = "screening_strategies"

    id = Column(Integer, primary_key=True)
    key = Column(String(64), nullable=False, unique=True, index=True)
    name = Column(String(100), nullable=False)
    description = Column(Text, nullable=True)
    # None: any market. Otherwise the one market the strategy is tuned for.
    market = Column(String(8), nullable=True)
    is_builtin = Column(Boolean, nullable=False, default=False)
    definition = Column(JsonColumn, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
