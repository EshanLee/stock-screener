"""TW fundamentals published by TWSE / TPEx (and later backfilled from FinMind).

Each table is keyed by symbol and period, so daily refreshes accumulate
history; ``source`` records which provider wrote the row. Money amounts are
in New Taiwan dollars (the exchanges publish thousands; the importer scales).
"""

from sqlalchemy import BigInteger, Column, Date, DateTime, Float, Integer, String

from ..database import Base
from .types import JsonColumn


class TwOfficialValuation(Base):
    """Daily P/E, P/B and dividend yield (BWIBBU_ALL / TPEx P/E analysis)."""

    __tablename__ = "tw_official_valuations"

    symbol = Column(String(20), primary_key=True)
    date = Column(Date, primary_key=True)
    source = Column(String(32), nullable=False)
    pe_ratio = Column(Float)
    pb_ratio = Column(Float)
    dividend_yield = Column(Float)  # percent
    dividend_per_share = Column(Float)  # TPEx only
    fetched_at = Column(DateTime(timezone=True), nullable=False)


class TwOfficialMonthlyRevenue(Base):
    """One company's monthly revenue report (t187ap05)."""

    __tablename__ = "tw_official_monthly_revenues"

    symbol = Column(String(20), primary_key=True)
    period_month = Column(Date, primary_key=True)  # first day of the revenue month
    source = Column(String(32), nullable=False)
    revenue = Column(BigInteger)
    revenue_prev_month = Column(BigInteger)
    revenue_last_year = Column(BigInteger)
    mom_pct = Column(Float)
    yoy_pct = Column(Float)
    ytd_revenue = Column(BigInteger)
    ytd_revenue_last_year = Column(BigInteger)
    ytd_yoy_pct = Column(Float)
    note = Column(String(500))
    published_date = Column(Date)
    fetched_at = Column(DateTime(timezone=True), nullable=False)


class TwOfficialQuarterlyFinancial(Base):
    """Year-to-date income statement figures through one fiscal quarter.

    The exchanges publish cumulative figures (Q3 covers January to September);
    single-quarter values need the prior quarter's row (``basis`` says which).
    """

    __tablename__ = "tw_official_quarterly_financials"

    symbol = Column(String(20), primary_key=True)
    fiscal_year = Column(Integer, primary_key=True)  # Gregorian
    quarter = Column(Integer, primary_key=True)
    basis = Column(String(16), primary_key=True)  # "ytd" | "quarter"
    source = Column(String(32), nullable=False)
    revenue = Column(BigInteger)
    gross_profit = Column(BigInteger)
    operating_income = Column(BigInteger)
    non_operating_income = Column(BigInteger)
    net_income = Column(BigInteger)
    net_income_parent = Column(BigInteger)
    eps_basic = Column(Float)
    published_date = Column(Date)
    fetched_at = Column(DateTime(timezone=True), nullable=False)


class TwProviderFetchState(Base):
    """When each symbol's per-stock provider dataset was last fetched, and how it went."""

    __tablename__ = "tw_provider_fetch_states"

    symbol = Column(String(20), primary_key=True)
    dataset = Column(String(64), primary_key=True)  # e.g. "finmind_financial_statements"
    last_attempt_at = Column(DateTime(timezone=True), nullable=False)
    last_success_at = Column(DateTime(timezone=True))
    last_status = Column(String(32), nullable=False)  # ok | empty | error
    last_error = Column(String(500))
    latest_period = Column(Date)  # newest period end the provider returned


class TwDerivedGrowth(Base):
    """Growth and EPS-rating fields derived from single-quarter history.

    ``metrics`` holds payload field names (``eps_growth_qq``, ``sales_growth_yy``,
    ``eps_raw_score``, ``eps_rating``...) exactly as fundamentals payloads carry
    them, so the fundamentals overlay can copy them as they are.
    """

    __tablename__ = "tw_derived_growth"

    symbol = Column(String(20), primary_key=True)
    source = Column(String(32), nullable=False)
    quarter_end = Column(Date, nullable=False)
    metrics = Column(JsonColumn, nullable=False)
    computed_at = Column(DateTime(timezone=True), nullable=False)
