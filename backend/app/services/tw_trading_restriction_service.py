"""TWSE / TPEx trading restrictions, imported on a schedule and read at query time.

Four official lists, one request each:

* disposition (處置有價證券): TWSE ``/announcement/punish`` and TPEx
  ``/tpex_disposal_information``, each row with its own period;
* altered trading, i.e. full delivery (變更交易 / 全額交割), periodic call
  auction (分盤), managed (管理股票) and suspended (停止買賣): TWSE
  ``/exchangeReport/TWT85U`` and TPEx ``/tpex_cmode``, standing lists that
  hold today's members and no dates per stock.

Exchanges announce dispositions in the evening for the next session, after
the daily scan. Strategies therefore read these rows when they run instead of
carrying a flag on scan rows, and an announced disposition counts before its
first day.

Each exchange is imported in one transaction and its success time recorded.
A lookup reports an exchange whose last success is older than ``MAX_AGE`` as
stale, so "not on the list" is never mistaken for "no list".
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Iterable
from zoneinfo import ZoneInfo

from sqlalchemy import delete, or_, select
from sqlalchemy.orm import Session

from app.models.tw_official_fundamentals import TwProviderFetchState
from app.models.tw_trading_restriction import TwTradingRestriction
from app.services.tw_official_openapi_client import (
    SOURCE_TPEX,
    SOURCE_TWSE,
    OfficialApiError,
    TwOfficialOpenApiClient,
    parse_roc_date,
)
from app.services.tw_official_price_reconciliation_service import tw_universe_by_code

logger = logging.getLogger(__name__)

STATE_DATASET = "trading_restrictions"
TAIPEI = ZoneInfo("Asia/Taipei")
# The import runs three times a day; more than a day and a half means several
# runs in a row failed.
MAX_AGE = timedelta(hours=36)

DISPOSITION = "disposition"
ALTERED = "altered_trading"
PERIODIC = "periodic_call"
MANAGED = "managed"
SUSPENDED = "suspended"

_SUFFIX = {SOURCE_TWSE: ".TW", SOURCE_TPEX: ".TWO"}
_PERIOD_SEPARATOR = re.compile(r"[～~]")
_TPEX_FLAGS = {
    "AlteredTrading": ALTERED,
    "PeriodicTrading": PERIODIC,
    "ManagedStock": MANAGED,
    "SuspensionOfTrading": SUSPENDED,
}


@dataclass(frozen=True)
class RestrictionLookup:
    """Restrictions in force or announced as of ``today``, by symbol."""

    today: date
    by_symbol: dict[str, list[dict[str, Any]]]
    last_success: dict[str, datetime | None]
    stale_sources: frozenset[str]

    def restricted(self, symbol: str) -> bool | None:
        """True or False, or None when the symbol's exchange list is missing or stale."""
        if symbol in self.by_symbol:
            return True
        source = _source_of(symbol)
        if source is None or source in self.stale_sources:
            return None
        return False


def _source_of(symbol: str) -> str | None:
    if symbol.endswith(".TWO"):
        return SOURCE_TPEX
    if symbol.endswith(".TW"):
        return SOURCE_TWSE
    return None


def _marked(value: Any) -> bool:
    """TWSE marks with ``**`` and TPEx with a full-width ``Ｙ``; blank is unmarked."""
    return bool(str(value or "").strip())


def _require(rows: list[dict[str, Any]], columns: Iterable[str], path: str) -> None:
    for row in rows:
        absent = [column for column in columns if column not in row]
        if absent:
            raise OfficialApiError(f"{path} rows lack {absent}; the dataset layout changed")


def parse_period(text: Any) -> tuple[date, date] | None:
    """Both ends of ``115/12/21～115/12/28`` or ``1151223~1151230``."""
    parts = _PERIOD_SEPARATOR.split(str(text or ""))
    if len(parts) != 2:
        return None
    start, end = parse_roc_date(parts[0]), parse_roc_date(parts[1])
    if start is None or end is None or end < start:
        return None
    return start, end


class TwTradingRestrictionService:
    def __init__(
        self,
        client: TwOfficialOpenApiClient,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._client = client
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def refresh(self, db: Session, source: str) -> dict[str, Any]:
        """Import one exchange's lists; on any failure its stored rows stay as they are."""
        now = self._clock()
        try:
            by_code = tw_universe_by_code(db, _SUFFIX[source])
            dispositions = self._dispositions(source, by_code, now)
            standing = self._standing(source, by_code, now)
            self._store(db, source, dispositions, standing, now)
        except OfficialApiError as exc:
            db.rollback()
            self._record(db, source, now, error=str(exc))
            db.commit()
            raise
        self._record(db, source, now)
        db.commit()
        return {"dispositions": len(dispositions), "standing": len(standing)}

    def _dispositions(self, source: str, by_code: dict[str, str], now: datetime) -> list[dict]:
        if source == SOURCE_TWSE:
            path, code_key, reason_key = "/announcement/punish", "Code", "ReasonsOfDisposition"
        else:
            path = "/tpex_disposal_information"
            code_key, reason_key = "SecuritiesCompanyCode", "DispositionReasons"
        # No announcement at all is a real answer here, so an empty list is valid.
        rows = self._client.fetch(source, path).rows
        _require(rows, (code_key, "DispositionPeriod"), path)
        out: dict[tuple[str, date], dict] = {}
        for row in rows:
            # Warrants, convertible bonds and the like are not in the universe.
            symbol = by_code.get(str(row[code_key]).strip())
            if symbol is None:
                continue
            period = parse_period(row["DispositionPeriod"])
            if period is None:
                raise OfficialApiError(
                    f"{path}: unreadable disposition period {row['DispositionPeriod']!r} for {symbol}"
                )
            start, end = period
            out[(symbol, start)] = _row(
                symbol, DISPOSITION, start, end, row.get(reason_key), source, now
            )
        return list(out.values())

    def _standing(self, source: str, by_code: dict[str, str], now: datetime) -> list[dict]:
        listed = now.astimezone(TAIPEI).date()
        if source == SOURCE_TWSE:
            path = "/exchangeReport/TWT85U"
            rows = self._client.fetch(source, path, date_field=None).rows
            _require(rows, ("Code", "PeriodicCallAuctionTrading"), path)
            members = [
                (str(row["Code"]).strip(), kind)
                for row in rows
                for kind in (
                    (ALTERED, PERIODIC) if _marked(row["PeriodicCallAuctionTrading"]) else (ALTERED,)
                )
            ]
        else:
            path = "/tpex_cmode"
            result = self._client.fetch(source, path)
            rows = result.rows
            _require(rows, ("SecuritiesCompanyCode", *_TPEX_FLAGS), path)
            listed = result.data_date or listed
            members = [
                (str(row["SecuritiesCompanyCode"]).strip(), kind)
                for row in rows
                for column, kind in _TPEX_FLAGS.items()
                if _marked(row[column])
            ]
        if not rows:
            # These lists always have members; an empty one is a failed export,
            # and storing it would clear every full-delivery stock.
            raise OfficialApiError(f"{path} returned no rows")
        return [
            _row(by_code[code], kind, listed, None, None, source, now)
            for code, kind in dict.fromkeys(members)
            if code in by_code
        ]

    @staticmethod
    def _store(db: Session, source: str, dispositions: list[dict], standing: list[dict], now: datetime) -> None:
        table = TwTradingRestriction
        today = now.astimezone(TAIPEI).date()
        # Standing lists are replaced whole. A disposition is kept to its last
        # day even if the list drops it, and replaced when republished.
        db.execute(delete(table).where(table.source == source, table.kind != DISPOSITION))
        db.execute(delete(table).where(
            table.source == source, table.kind == DISPOSITION, table.end_date < today
        ))
        for row in dispositions:
            db.execute(delete(table).where(
                table.symbol == row["symbol"], table.kind == DISPOSITION,
                table.effective_date == row["effective_date"],
            ))
        db.add_all([table(**row) for row in (*dispositions, *standing)])
        db.flush()

    @staticmethod
    def _record(db: Session, source: str, now: datetime, *, error: str | None = None) -> None:
        # One row per exchange: the source name stands in for a symbol.
        state = db.get(TwProviderFetchState, (source, STATE_DATASET))
        if state is None:
            state = TwProviderFetchState(symbol=source, dataset=STATE_DATASET)
            db.add(state)
        state.last_attempt_at = now
        state.last_status = "error" if error else "ok"
        state.last_error = error[:500] if error else None
        if error is None:
            state.last_success_at = now


def _row(symbol, kind, effective, end, reason, source, now) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "kind": kind,
        "effective_date": effective,
        "end_date": end,
        "reason": str(reason).strip()[:200] if reason else None,
        "source": source,
        "fetched_at": now,
    }


def load_restrictions(db: Session, *, now: datetime | None = None) -> RestrictionLookup:
    """Every restriction in force today or already announced, plus list freshness."""
    now = now or datetime.now(timezone.utc)
    today = now.astimezone(TAIPEI).date()
    by_symbol: dict[str, list[dict[str, Any]]] = {}
    for row in db.scalars(
        select(TwTradingRestriction)
        .where(or_(TwTradingRestriction.end_date.is_(None), TwTradingRestriction.end_date >= today))
        .order_by(
            TwTradingRestriction.symbol, TwTradingRestriction.kind, TwTradingRestriction.effective_date
        )
    ):
        entry: dict[str, Any] = {"kind": row.kind, "source": row.source}
        if row.kind == DISPOSITION:
            entry.update(
                start=row.effective_date.isoformat(), end=row.end_date.isoformat(), reason=row.reason
            )
        by_symbol.setdefault(row.symbol, []).append(entry)

    last_success: dict[str, datetime | None] = {}
    for source in (SOURCE_TWSE, SOURCE_TPEX):
        state = db.get(TwProviderFetchState, (source, STATE_DATASET))
        value = state.last_success_at if state is not None else None
        if value is not None and value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        last_success[source] = value
    stale = frozenset(s for s, at in last_success.items() if at is None or now - at > MAX_AGE)
    return RestrictionLookup(today, by_symbol, last_success, stale)


__all__ = [
    "RestrictionLookup",
    "TwTradingRestrictionService",
    "load_restrictions",
    "parse_period",
]
