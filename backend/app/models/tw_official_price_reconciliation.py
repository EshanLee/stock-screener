"""One reconciliation of stored TW price bars against an exchange's official close."""

from sqlalchemy import Column, Date, DateTime, Integer, String

from ..database import Base
from .types import JsonColumn


class TwOfficialPriceReconciliation(Base):
    """Summary and per-symbol differences of one exchange session's reconciliation.

    ``source`` is the official dataset (``twse_openapi`` or ``tpex_openapi``);
    one row per source and session, rewritten when a forced rerun repeats it.
    """

    __tablename__ = "tw_official_price_reconciliations"

    source = Column(String(32), primary_key=True)
    session_date = Column(Date, primary_key=True)
    status = Column(String(32), nullable=False)
    endpoint = Column(String(255), nullable=False)
    fetched_at = Column(DateTime(timezone=True), nullable=False)
    official_rows = Column(Integer, nullable=False, default=0)
    universe_symbols = Column(Integer, nullable=False, default=0)
    matched = Column(Integer, nullable=False, default=0)
    inserted = Column(Integer, nullable=False, default=0)
    price_corrected = Column(Integer, nullable=False, default=0)
    volume_corrected = Column(Integer, nullable=False, default=0)
    invalid_official = Column(Integer, nullable=False, default=0)
    missing_official = Column(Integer, nullable=False, default=0)
    # {"price": [...], "volume": [...], "inserted": [...], "invalid": [...],
    #  "missing_official": [...]}: stored and official values per symbol.
    diffs = Column(JsonColumn, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False)
