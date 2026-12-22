"""US fundamentals from SEC EDGAR XBRL frames.

A frame (``/api/xbrl/frames/us-gaap/<concept>/<unit>/<period>.json``) holds
one reported value per company for one calendar period, so a single request
covers every filer. ``UsSecFact`` keeps those values by company, concept and
reported period; ``UsSecFrameFetch`` records which frames were fetched and
when; ``UsDerivedGrowth`` holds the growth and EPS-rating fields derived
from the facts, in the same shape as ``TwDerivedGrowth``. ``UsFinnhubMetrics``
keeps Finnhub's per-symbol ratios, which fill fields the provider left empty.
"""

from sqlalchemy import Column, Date, DateTime, Float, Integer, String

from ..database import Base
from .types import JsonColumn


class UsSecFact(Base):
    __tablename__ = "us_sec_facts"

    cik = Column(Integer, primary_key=True)
    concept = Column(String(128), primary_key=True)
    period_start = Column(Date, primary_key=True)
    period_end = Column(Date, primary_key=True)
    value = Column(Float, nullable=False)
    accn = Column(String(32))
    fetched_at = Column(DateTime(timezone=True), nullable=False)


class UsSecFrameFetch(Base):
    __tablename__ = "us_sec_frame_fetches"

    concept = Column(String(128), primary_key=True)
    # Frame period as SEC names it: CY2026Q3 (a quarter) or CY2025 (a year).
    period = Column(String(10), primary_key=True)
    fetched_at = Column(DateTime(timezone=True), nullable=False)
    status = Column(String(16), nullable=False)  # ok | empty | error
    rows = Column(Integer, nullable=False, default=0)
    last_error = Column(String(500))


class UsDerivedGrowth(Base):
    """Growth and EPS-rating fields derived from SEC quarterly facts.

    ``metrics`` holds payload field names exactly as fundamentals payloads
    carry them, like ``TwDerivedGrowth``.
    """

    __tablename__ = "us_derived_growth"

    symbol = Column(String(20), primary_key=True)
    cik = Column(Integer, nullable=False)
    source = Column(String(32), nullable=False)
    quarter_end = Column(Date, nullable=False)
    metrics = Column(JsonColumn, nullable=False)
    computed_at = Column(DateTime(timezone=True), nullable=False)


class UsFinnhubMetrics(Base):
    """Finnhub ``/stock/metric`` figures per symbol, already in payload field names and units."""

    __tablename__ = "us_finnhub_metrics"

    symbol = Column(String(20), primary_key=True)
    fetched_at = Column(DateTime(timezone=True), nullable=False)
    status = Column(String(16), nullable=False)  # ok | empty | error
    metrics = Column(JsonColumn)
    last_error = Column(String(500))
