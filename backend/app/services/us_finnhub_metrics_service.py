"""Fetch Finnhub company ratios for US common stocks.

Finnhub answers one symbol per request (free tier 60 a minute), so each run
takes a batch: symbols never fetched first, then the oldest past
``REFRESH_AFTER``, then failures due for a retry. The figures are stored in
``us_finnhub_metrics`` under payload field names and units (percentages in
percentage points, debt/equity as a ratio, as ``percentage_units`` defines)
and fill only fields the provider left empty (``official_fundamentals_overlay``).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from sqlalchemy.orm import Session

from app.models.stock import StockFundamental
from app.models.stock_universe import StockUniverse
from app.models.us_sec_fundamentals import UsFinnhubMetrics
from app.services.finnhub_client import (
    FinnhubClient,
    FinnhubError,
    FinnhubQuotaError,
)
from app.services.official_fundamentals_overlay import (
    apply_official_provenance,
    fill_missing_metrics,
)

logger = logging.getLogger(__name__)

REFRESH_AFTER = timedelta(days=7)
RETRY_ERROR_AFTER = timedelta(hours=6)
RETRY_EMPTY_AFTER = timedelta(days=30)

# payload field -> Finnhub metric key. Finnhub reports these percentages in
# percentage points and debt/equity as a ratio, the store's own units.
FINNHUB_FIELDS = {
    "pe_ratio": "peTTM",
    "price_to_book": "pbQuarterly",
    "price_to_sales": "psTTM",
    "price_to_fcf": "pfcfShareTTM",
    "roe": "roeTTM",
    "roa": "roaTTM",
    "roic": "roiTTM",
    "gross_margin": "grossMarginTTM",
    "operating_margin": "operatingMarginTTM",
    "profit_margin": "netProfitMarginTTM",
    "current_ratio": "currentRatioQuarterly",
    "quick_ratio": "quickRatioQuarterly",
    "debt_to_equity": "totalDebt/totalEquityQuarterly",
    "lt_debt_to_equity": "longTermDebt/equityQuarterly",
    "dividend_yield": "currentDividendYieldTTM",
    "beta": "beta",
    "week_52_high": "52WeekHigh",
    "week_52_low": "52WeekLow",
}


@dataclass
class FinnhubRunResult:
    status: str = "ok"
    requested: int = 0
    fetched: int = 0
    empty: int = 0
    failed: int = 0
    quota_exhausted: bool = False
    changed_symbols: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "status": self.status, "requested": self.requested, "fetched": self.fetched,
            "empty": self.empty, "failed": self.failed,
            "quota_exhausted": self.quota_exhausted, "changed": len(self.changed_symbols),
        }


def map_metrics(raw: dict[str, Any]) -> dict[str, float]:
    mapped = {}
    for payload_field, key in FINNHUB_FIELDS.items():
        try:
            value = float(raw.get(key))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            mapped[payload_field] = round(value, 4)
    return mapped


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


class UsFinnhubMetricsService:
    def __init__(self, client: FinnhubClient, *, clock: Callable[[], datetime] | None = None) -> None:
        self._client = client
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def select_symbols(self, db: Session, limit: int) -> list[str]:
        if limit <= 0:
            return []
        now = self._clock()
        symbols = sorted(
            symbol for (symbol,) in db.query(StockUniverse.symbol).filter(
                StockUniverse.market == "US",
                StockUniverse.is_active.is_(True),
                StockUniverse.is_common_stock.is_(True),
            )
        )
        states = {row.symbol: row for row in db.query(UsFinnhubMetrics)}
        never, due = [], []
        for symbol in symbols:
            state = states.get(symbol)
            if state is None:
                never.append(symbol)
                continue
            wait = {"error": RETRY_ERROR_AFTER, "empty": RETRY_EMPTY_AFTER}.get(
                state.status, REFRESH_AFTER)
            if now - _aware(state.fetched_at) >= wait:
                due.append((_aware(state.fetched_at), symbol))
        return (never + [symbol for _, symbol in sorted(due)])[:limit]

    def run(self, db: Session, max_requests: int) -> FinnhubRunResult:
        """Fetch up to ``max_requests`` symbols and fill the empty fields of their stored fundamentals."""
        result = FinnhubRunResult()
        symbols = self.select_symbols(db, max_requests)
        result.requested = len(symbols)
        fetched: dict[str, dict[str, float]] = {}
        for symbol in symbols:
            now = self._clock()
            row = db.get(UsFinnhubMetrics, symbol) or UsFinnhubMetrics(symbol=symbol)
            try:
                raw = self._client.metrics(symbol)
            except FinnhubQuotaError as exc:
                logger.info("Finnhub quota reached after %d symbols: %s", result.fetched, exc)
                result.quota_exhausted = True
                break
            except FinnhubError as exc:
                result.failed += 1
                row.fetched_at, row.status, row.last_error = now, "error", str(exc)[:500]
                db.merge(row)
                db.commit()
                continue
            metrics = map_metrics(raw)
            row.fetched_at, row.last_error = now, None
            row.status = "ok" if metrics else "empty"
            row.metrics = metrics or None
            db.merge(row)
            db.commit()
            if metrics:
                result.fetched += 1
                fetched[symbol] = metrics
            else:
                result.empty += 1
        result.changed_symbols = self._apply(db, fetched)
        db.commit()
        if result.quota_exhausted:
            result.status = "quota_exhausted"
        return result

    def _apply(self, db: Session, fetched: dict[str, dict[str, float]]) -> list[str]:
        if not fetched:
            return []
        changed = []
        for record in db.query(StockFundamental).filter(StockFundamental.symbol.in_(list(fetched))):
            payload: dict[str, Any] = {f: getattr(record, f) for f in FINNHUB_FIELDS}
            payload["field_provenance"] = dict(record.field_provenance or {})
            row = UsFinnhubMetrics(symbol=record.symbol, fetched_at=self._clock(),
                                   status="ok", metrics=fetched[record.symbol])
            if not fill_missing_metrics(payload, row):
                continue
            apply_official_provenance(payload)
            for column in FINNHUB_FIELDS:
                setattr(record, column, payload[column])
            record.field_provenance = payload["field_provenance"]
            changed.append(record.symbol)
        return changed
