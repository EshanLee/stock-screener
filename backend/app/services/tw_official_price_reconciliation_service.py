"""Reconcile stored TW daily bars with the exchanges' official closing data.

TWSE (``STOCK_DAY_ALL``, listed ``.TW``) and TPEx (mainboard close quotes,
OTC ``.TWO``) each publish one whole-market dataset for their latest session.
TPEx posts it around 16:00 Taipei the same day; TWSE has posted the previous
session around 05:20 the next morning. Each dataset is reconciled on its own,
for whatever completed session it holds:

* a bar that matches the official one is marked with the official source, so
  routine refetches no longer overwrite it (``stock_price_persistence``);
* a bar whose prices or volume differ takes the official OHLCV, keeping the
  stored adjusted-close ratio;
* a missing bar is inserted from the official data;
* a bar whose close differs by more than ``BASIS_MISMATCH_RATIO`` is left
  alone and reported, since that is a different price basis (a split Yahoo
  back-adjusted), not a correction.

Every applied run stores one ``tw_official_price_reconciliations`` row with
the counts and per-symbol stored/official values. Official data covers
completed sessions only, so a run never writes a partial bar; a session the
calendar does not show as completed is skipped.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Callable, Iterable, Mapping

from sqlalchemy.orm import Session

from app.models.stock import StockPrice
from app.models.stock_universe import StockUniverse
from app.models.tw_official_price_reconciliation import TwOfficialPriceReconciliation
from app.services.price_value_policy import is_usable_adjusted_close
from app.services.tw_official_openapi_client import (
    SOURCE_TPEX,
    SOURCE_TWSE,
    OfficialFetchResult,
    TwOfficialOpenApiClient,
    parse_number,
)

logger = logging.getLogger(__name__)

MARKET = "TW"
# A close this far from the stored one is a different price basis, not a fix.
BASIS_MISMATCH_RATIO = 0.25
_PRICE_ABS_TOLERANCE = 1e-4
_QUERY_CHUNK = 500

STATUS_APPLIED = "applied"
STATUS_ALREADY_RECONCILED = "already_reconciled"
STATUS_SESSION_NOT_COMPLETED = "session_not_completed"
STATUS_NOT_TRADING_DAY = "not_trading_day"
STATUS_NO_SINGLE_SESSION = "no_single_session"


@dataclass(frozen=True)
class OfficialPriceDataset:
    source: str
    path: str
    suffix: str
    code_field: str
    open_field: str
    high_field: str
    low_field: str
    close_field: str
    volume_field: str


DATASETS: dict[str, OfficialPriceDataset] = {
    SOURCE_TWSE: OfficialPriceDataset(
        source=SOURCE_TWSE,
        path="/exchangeReport/STOCK_DAY_ALL",
        suffix=".TW",
        code_field="Code",
        open_field="OpeningPrice",
        high_field="HighestPrice",
        low_field="LowestPrice",
        close_field="ClosingPrice",
        volume_field="TradeVolume",
    ),
    SOURCE_TPEX: OfficialPriceDataset(
        source=SOURCE_TPEX,
        path="/tpex_mainboard_daily_close_quotes",
        suffix=".TWO",
        code_field="SecuritiesCompanyCode",
        open_field="Open",
        high_field="High",
        low_field="Low",
        close_field="Close",
        volume_field="TradingShares",
    ),
}


@dataclass(frozen=True)
class OfficialBar:
    open: float
    high: float
    low: float
    close: float
    volume: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
        }


@dataclass
class ReconciliationResult:
    source: str
    status: str
    session_date: date | None = None
    official_rows: int = 0
    universe_symbols: int = 0
    matched: int = 0
    inserted: int = 0
    price_corrected: int = 0
    volume_corrected: int = 0
    invalid_official: int = 0
    missing_official: int = 0
    changed_symbols: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "status": self.status,
            "session_date": self.session_date.isoformat() if self.session_date else None,
            "official_rows": self.official_rows,
            "universe_symbols": self.universe_symbols,
            "matched": self.matched,
            "inserted": self.inserted,
            "price_corrected": self.price_corrected,
            "volume_corrected": self.volume_corrected,
            "invalid_official": self.invalid_official,
            "missing_official": self.missing_official,
        }


def official_bar(row: Mapping[str, Any], dataset: OfficialPriceDataset) -> OfficialBar | str:
    """The row's bar, or why it cannot be used (no trade, bad OHLC)."""
    open_ = parse_number(row.get(dataset.open_field))
    high = parse_number(row.get(dataset.high_field))
    low = parse_number(row.get(dataset.low_field))
    close = parse_number(row.get(dataset.close_field))
    volume = parse_number(row.get(dataset.volume_field))
    if close is None:
        return "no_trade"
    if None in (open_, high, low) or volume is None:
        return "incomplete"
    if min(open_, high, low, close) <= 0 or volume < 0:
        return "non_positive"
    if not (low <= min(open_, close) and max(open_, close) <= high):
        return "ohlc_inconsistent"
    return OfficialBar(open_, high, low, close, int(volume))


def _same_price(a: object, b: float) -> bool:
    try:
        stored = float(a)
    except (TypeError, ValueError):
        return False
    return math.isfinite(stored) and abs(stored - b) <= _PRICE_ABS_TOLERANCE


def _stored_dict(row: Any) -> dict[str, Any]:
    return {
        "open": row.open,
        "high": row.high,
        "low": row.low,
        "close": row.close,
        "volume": row.volume,
    }


def _chunks(values: list[str], size: int) -> Iterable[list[str]]:
    for start in range(0, len(values), size):
        yield values[start:start + size]


class TwOfficialPriceReconciliationService:
    def __init__(
        self,
        client: TwOfficialOpenApiClient,
        calendar: Any,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._client = client
        self._calendar = calendar
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def reconcile(
        self,
        db: Session,
        source: str,
        *,
        force: bool = False,
    ) -> ReconciliationResult:
        """Reconcile one exchange's latest published session and commit it.

        Raises ``OfficialApiError`` when the dataset cannot be fetched, before
        anything is written; a database error rolls the whole session back.
        """
        dataset = DATASETS[source]
        fetched = self._client.fetch(source, dataset.path)
        session = fetched.data_date
        result = ReconciliationResult(
            source=source, status=STATUS_APPLIED, session_date=session,
            official_rows=len(fetched.rows),
        )
        if session is None:
            result.status = STATUS_NO_SINGLE_SESSION
            return result
        if not self._calendar.is_trading_day(MARKET, session):
            result.status = STATUS_NOT_TRADING_DAY
            return result
        if session > self._calendar.last_completed_trading_day(MARKET):
            result.status = STATUS_SESSION_NOT_COMPLETED
            return result
        if not force and db.get(TwOfficialPriceReconciliation, (source, session)) is not None:
            result.status = STATUS_ALREADY_RECONCILED
            return result

        try:
            diffs = self._apply(db, dataset, fetched, session, result)
            self._record(db, dataset, fetched, session, result, diffs)
            db.commit()
        except Exception:
            db.rollback()
            raise
        return result

    def _universe(self, db: Session, suffix: str) -> dict[str, str]:
        """Active TW symbols on this exchange, by local code."""
        rows = db.query(StockUniverse.symbol).filter(
            StockUniverse.market == MARKET,
            StockUniverse.active_filter(),
        )
        by_code: dict[str, str] = {}
        for (symbol,) in rows:
            code, dot, symbol_suffix = str(symbol).rpartition(".")
            if dot and f".{symbol_suffix}" == suffix and code:
                by_code[code] = symbol
        return by_code

    def _apply(
        self,
        db: Session,
        dataset: OfficialPriceDataset,
        fetched: OfficialFetchResult,
        session: date,
        result: ReconciliationResult,
    ) -> dict[str, list[dict[str, Any]]]:
        diffs: dict[str, list[dict[str, Any]]] = {
            "price": [], "volume": [], "inserted": [], "invalid": [],
            "missing_official": [], "basis_mismatch": [],
        }
        universe = self._universe(db, dataset.suffix)
        result.universe_symbols = len(universe)
        official: dict[str, OfficialBar | str] = {}
        for row in fetched.rows:
            code = str(row.get(dataset.code_field) or "").strip()
            if code in universe:
                official[code] = official_bar(row, dataset)

        symbols = sorted(universe.values())
        stored: dict[str, Any] = {}
        for chunk in _chunks(symbols, _QUERY_CHUNK):
            for row in db.query(StockPrice).filter(
                StockPrice.symbol.in_(chunk), StockPrice.date == session
            ):
                stored[row.symbol] = row

        inserts: list[dict[str, Any]] = []
        updates: list[dict[str, Any]] = []
        for code, symbol in sorted(universe.items()):
            bar = official.get(code)
            if bar is None:
                result.missing_official += 1
                diffs["missing_official"].append({"symbol": symbol})
                continue
            if isinstance(bar, str):
                result.invalid_official += 1
                diffs["invalid"].append({"symbol": symbol, "reason": bar})
                continue
            row = stored.get(symbol)
            if row is None:
                inserts.append({
                    "symbol": symbol, "date": session, **bar.as_dict(),
                    "adj_close": bar.close, "source": dataset.source,
                })
                diffs["inserted"].append({"symbol": symbol, "official": bar.as_dict()})
                continue

            price_differs = not all(
                _same_price(stored_value, official_value)
                for stored_value, official_value in (
                    (row.open, bar.open), (row.high, bar.high),
                    (row.low, bar.low), (row.close, bar.close),
                )
            )
            volume_differs = int(row.volume or 0) != bar.volume
            entry = {"symbol": symbol, "stored": _stored_dict(row), "official": bar.as_dict()}
            try:
                stored_close = float(row.close)
            except (TypeError, ValueError):
                stored_close = float("nan")
            if (
                price_differs
                and math.isfinite(stored_close)
                and stored_close > 0
                and abs(bar.close / stored_close - 1) > BASIS_MISMATCH_RATIO
            ):
                diffs["basis_mismatch"].append(entry)
                continue

            if not price_differs and not volume_differs:
                result.matched += 1
                if row.source != dataset.source:
                    updates.append({"symbol": symbol, "date": session, "source": dataset.source})
                continue

            if math.isfinite(stored_close) and stored_close > 0 and is_usable_adjusted_close(row.adj_close):
                adj_close = bar.close * float(row.adj_close) / stored_close
            else:
                adj_close = bar.close
            updates.append({
                "symbol": symbol, "date": session, **bar.as_dict(),
                "adj_close": adj_close, "source": dataset.source,
            })
            result.changed_symbols.append(symbol)
            if price_differs:
                result.price_corrected += 1
                diffs["price"].append(entry)
            else:
                result.volume_corrected += 1
                diffs["volume"].append(entry)

        if inserts:
            db.bulk_insert_mappings(StockPrice, inserts)
        if updates:
            db.bulk_update_mappings(StockPrice, updates)
        result.inserted = len(inserts)
        result.changed_symbols.extend(row["symbol"] for row in inserts)
        db.flush()
        return diffs

    def _record(
        self,
        db: Session,
        dataset: OfficialPriceDataset,
        fetched: OfficialFetchResult,
        session: date,
        result: ReconciliationResult,
        diffs: dict[str, list[dict[str, Any]]],
    ) -> None:
        db.merge(TwOfficialPriceReconciliation(
            source=dataset.source,
            session_date=session,
            status=result.status,
            endpoint=fetched.url,
            fetched_at=fetched.fetched_at,
            official_rows=result.official_rows,
            universe_symbols=result.universe_symbols,
            matched=result.matched,
            inserted=result.inserted,
            price_corrected=result.price_corrected,
            volume_corrected=result.volume_corrected,
            invalid_official=result.invalid_official,
            missing_official=result.missing_official,
            diffs=diffs,
            created_at=self._clock(),
        ))
