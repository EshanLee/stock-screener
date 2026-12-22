"""TWSE / TPEx trading restrictions: disposition, altered trading and suspension."""

from sqlalchemy import Column, Date, DateTime, String

from ..database import Base


class TwTradingRestriction(Base):
    """One restriction on one stock (see app.services.tw_trading_restriction_service)."""

    __tablename__ = "tw_trading_restrictions"

    symbol = Column(String(20), primary_key=True)
    kind = Column(String(32), primary_key=True)
    # First day of a disposition; for the standing lists, the list's own date.
    effective_date = Column(Date, primary_key=True)
    end_date = Column(Date)  # last day of a disposition; null on standing lists
    reason = Column(String(200))
    source = Column(String(32), nullable=False)
    fetched_at = Column(DateTime(timezone=True), nullable=False)
