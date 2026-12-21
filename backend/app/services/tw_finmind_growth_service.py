"""Backfill TW single-quarter financials from FinMind and derive growth fields.

FinMind's free tier only answers per-stock queries, so each run takes a few
symbols (``select_symbols``): those never fetched first, then those whose
newest FinMind quarter is older than the exchanges' latest reported quarter
(``tw_official_quarterly_financials`` basis ``ytd``), then failures due for a
retry. Rows land in ``tw_official_quarterly_financials`` with basis
``quarter`` and source ``finmind``.

From those quarters the same code the Yahoo path uses computes the growth
and EPS-rating fields (``growth_cadence_service``, ``EPSRatingService``), so
TW values mean what US values mean. They are stored in ``tw_derived_growth``,
written onto ``stock_fundamentals`` and kept there by the fundamentals overlay.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable

import pandas as pd
from sqlalchemy.orm import Session

from app.models.stock import StockFundamental
from app.models.tw_official_fundamentals import (
    TwDerivedGrowth,
    TwOfficialQuarterlyFinancial,
    TwProviderFetchState,
)
from app.services.eps_rating_service import EPSRatingService
from app.services.finmind_client import (
    SOURCE_FINMIND,
    FinMindClient,
    FinMindError,
    FinMindQuotaError,
)
from app.services.growth_cadence_service import compute_cadence_aware_growth
from app.services.official_fundamentals_overlay import (
    GROWTH_FIELDS,
    apply_derived_growth,
    apply_official_provenance,
)
from app.services.tw_official_fundamentals_service import _upsert
from app.services.tw_official_price_reconciliation_service import tw_universe_by_code

logger = logging.getLogger(__name__)

DATASET = "TaiwanStockFinancialStatements"
STATE_DATASET = "finmind_financial_statements"
HISTORY_START = "2019-01-01"
RETRY_ERROR_AFTER = timedelta(hours=6)
RETRY_EMPTY_AFTER = timedelta(days=7)
RECHECK_STALE_AFTER = timedelta(hours=24)

# FinMind statement type -> TwOfficialQuarterlyFinancial column
_TYPE_COLUMNS = {
    "Revenue": "revenue",
    "GrossProfit": "gross_profit",
    "OperatingIncome": "operating_income",
    "TotalNonoperatingIncomeAndExpense": "non_operating_income",
    "IncomeAfterTaxes": "net_income",
    # FinMind names net income attributable to owners of the parent this way.
    "EquityAttributableToOwnersOfParent": "net_income_parent",
    "EPS": "eps_basic",
}
_QUARTER_BY_MONTH = {3: 1, 6: 2, 9: 3, 12: 4}


@dataclass
class BackfillResult:
    status: str = "ok"
    requested: int = 0
    fetched: int = 0
    empty: int = 0
    failed: int = 0
    quota_exhausted: bool = False
    derived: int = 0
    changed_symbols: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "status": self.status, "requested": self.requested, "fetched": self.fetched,
            "empty": self.empty, "failed": self.failed,
            "quota_exhausted": self.quota_exhausted, "derived": self.derived,
            "changed": len(self.changed_symbols),
        }


def _quarter_end(year: int, quarter: int) -> date:
    return {1: date(year, 3, 31), 2: date(year, 6, 30),
            3: date(year, 9, 30), 4: date(year, 12, 31)}[quarter]


def quarterly_rows(symbol: str, data: list[dict[str, Any]], fetched_at: datetime) -> list[dict[str, Any]]:
    """FinMind statement rows (one per type and date) as quarter rows."""
    by_period: dict[tuple[int, int], dict[str, Any]] = {}
    for raw in data:
        column = _TYPE_COLUMNS.get(raw.get("type"))
        try:
            period = date.fromisoformat(str(raw.get("date")))
            value = float(raw.get("value"))
        except (TypeError, ValueError):
            continue
        quarter = _QUARTER_BY_MONTH.get(period.month)
        if column is None or quarter is None or not math.isfinite(value):
            continue
        row = by_period.setdefault((period.year, quarter), {
            "symbol": symbol, "fiscal_year": period.year, "quarter": quarter,
            "basis": "quarter", "source": SOURCE_FINMIND, "published_date": None,
            "fetched_at": fetched_at, **{c: None for c in _TYPE_COLUMNS.values()},
        })
        row[column] = value if column == "eps_basic" else int(round(value))
    return list(by_period.values())


def derive_growth_metrics(quarters: list[TwOfficialQuarterlyFinancial]) -> dict[str, Any] | None:
    """Growth and EPS-rating fields from single-quarter rows, as Yahoo statements give them."""
    rows = sorted(
        (q for q in quarters if q.eps_basic is not None or q.revenue is not None),
        key=lambda q: (q.fiscal_year, q.quarter), reverse=True,
    )
    if not rows:
        return None
    columns = [pd.Timestamp(_quarter_end(q.fiscal_year, q.quarter)) for q in rows]
    quarterly = pd.DataFrame(
        [[q.eps_basic for q in rows], [q.revenue for q in rows]],
        index=["Basic EPS", "Total Revenue"], columns=columns, dtype=float,
    )
    by_year: dict[int, list[TwOfficialQuarterlyFinancial]] = {}
    for q in rows:
        by_year.setdefault(q.fiscal_year, []).append(q)
    full_years = sorted(
        (year for year, qs in by_year.items()
         if len(qs) == 4 and all(q.eps_basic is not None for q in qs)),
        reverse=True,
    )
    annual = pd.DataFrame(
        [[sum(q.eps_basic for q in by_year[y]) for y in full_years]],
        index=["Basic EPS"], columns=[pd.Timestamp(date(y, 12, 31)) for y in full_years],
        dtype=float,
    )
    metrics = dict(compute_cadence_aware_growth(quarterly, market="TW"))
    metrics.update(EPSRatingService().calculate_eps_rating_data(annual, quarterly))
    # Yahoo's statement columns print as timestamps; match their format.
    for key in ("recent_quarter_date", "previous_quarter_date", "growth_comparable_period_date"):
        if metrics.get(key) is not None:
            metrics[key] = str(pd.Timestamp(metrics[key]))
    return {key: metrics.get(key) for key in GROWTH_FIELDS if key != "eps_rating"}


class TwFinMindGrowthService:
    def __init__(self, client: FinMindClient, *, clock: Callable[[], datetime] | None = None) -> None:
        self._client = client
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def select_symbols(self, db: Session, limit: int) -> list[str]:
        if limit <= 0:
            return []
        now = self._clock()
        symbols = sorted(
            set(tw_universe_by_code(db, ".TW").values())
            | set(tw_universe_by_code(db, ".TWO").values())
        )
        states = {
            s.symbol: s for s in db.query(TwProviderFetchState).filter(
                TwProviderFetchState.dataset == STATE_DATASET
            )
        }
        latest: dict[tuple[str, str], tuple[int, int]] = {}
        for symbol, basis, year, quarter in db.query(
            TwOfficialQuarterlyFinancial.symbol, TwOfficialQuarterlyFinancial.basis,
            TwOfficialQuarterlyFinancial.fiscal_year, TwOfficialQuarterlyFinancial.quarter,
        ):
            key = (symbol, basis)
            if key not in latest or (year, quarter) > latest[key]:
                latest[key] = (year, quarter)

        def _aware(value: datetime) -> datetime:
            return value if value.tzinfo else value.replace(tzinfo=timezone.utc)

        never, behind, retry = [], [], []
        for symbol in symbols:
            state = states.get(symbol)
            if state is None:
                never.append(symbol)
                continue
            age = now - _aware(state.last_attempt_at)
            if state.last_status == "error":
                if age >= RETRY_ERROR_AFTER:
                    retry.append(symbol)
            elif state.last_status == "empty":
                if age >= RETRY_EMPTY_AFTER:
                    retry.append(symbol)
            elif (
                latest.get((symbol, "ytd"), (0, 0)) > latest.get((symbol, "quarter"), (0, 0))
                and age >= RECHECK_STALE_AFTER
            ):
                behind.append(symbol)
        return (never + behind + retry)[:limit]

    def _record_state(self, db, symbol, status, *, error=None, latest_period=None, success=False):
        now = self._clock()
        state = db.get(TwProviderFetchState, (symbol, STATE_DATASET))
        if state is None:
            state = TwProviderFetchState(symbol=symbol, dataset=STATE_DATASET)
            db.add(state)
        state.last_attempt_at = now
        state.last_status = status
        state.last_error = error[:500] if error else None
        if success:
            state.last_success_at = now
        if latest_period is not None:
            state.latest_period = latest_period

    def run(self, db: Session, max_requests: int) -> BackfillResult:
        """Fetch up to ``max_requests`` symbols, then refresh derived fields and TW EPS ratings.

        A quota answer stops the run; other per-symbol failures are recorded
        and retried later. Each symbol commits on its own.
        """
        result = BackfillResult()
        symbols = self.select_symbols(db, max_requests)
        result.requested = len(symbols)
        fetched_symbols: list[str] = []
        for symbol in symbols:
            stock_id = symbol.rsplit(".", 1)[0]
            try:
                data = self._client.dataset(DATASET, stock_id, HISTORY_START)
            except FinMindQuotaError as exc:
                logger.info("FinMind quota reached after %d symbols: %s", result.fetched, exc)
                result.quota_exhausted = True
                break
            except FinMindError as exc:
                result.failed += 1
                self._record_state(db, symbol, "error", error=str(exc))
                db.commit()
                continue
            rows = quarterly_rows(symbol, data, self._clock())
            if not rows:
                result.empty += 1
                self._record_state(db, symbol, "empty")
                db.commit()
                continue
            _upsert(db, TwOfficialQuarterlyFinancial, rows,
                    ("symbol", "fiscal_year", "quarter", "basis"))
            newest = max((r["fiscal_year"], r["quarter"]) for r in rows)
            self._record_state(db, symbol, "ok", success=True,
                               latest_period=_quarter_end(*newest))
            db.commit()
            result.fetched += 1
            fetched_symbols.append(symbol)

        result.derived = self._derive(db, fetched_symbols)
        result.changed_symbols = self._rank_and_apply(db)
        db.commit()
        if result.quota_exhausted:
            result.status = "quota_exhausted"
        return result

    def _derive(self, db: Session, symbols: list[str]) -> int:
        derived = 0
        for symbol in symbols:
            quarters = db.query(TwOfficialQuarterlyFinancial).filter(
                TwOfficialQuarterlyFinancial.symbol == symbol,
                TwOfficialQuarterlyFinancial.basis == "quarter",
            ).all()
            metrics = derive_growth_metrics(quarters)
            if metrics is None:
                continue
            newest = max((q.fiscal_year, q.quarter) for q in quarters)
            existing = db.get(TwDerivedGrowth, symbol)
            rating = (existing.metrics or {}).get("eps_rating") if existing else None
            db.merge(TwDerivedGrowth(
                symbol=symbol, source=SOURCE_FINMIND, quarter_end=_quarter_end(*newest),
                metrics={**metrics, "eps_rating": rating}, computed_at=self._clock(),
            ))
            derived += 1
        db.flush()
        return derived

    def _rank_and_apply(self, db: Session) -> list[str]:
        """Rank TW EPS raw scores into ratings and write derived fields onto stored fundamentals."""
        derived = {row.symbol: row for row in db.query(TwDerivedGrowth)}
        if not derived:
            return []
        ranks = EPSRatingService().calculate_percentile_ranks({
            symbol: row.metrics.get("eps_raw_score") for symbol, row in derived.items()
        })
        for symbol, row in derived.items():
            rating = ranks.get(symbol)
            if row.metrics.get("eps_rating") != rating:
                row.metrics = {**row.metrics, "eps_rating": rating}
        changed: list[str] = []
        for record in db.query(StockFundamental).filter(StockFundamental.symbol.in_(list(derived))):
            payload: dict[str, Any] = {"field_provenance": dict(record.field_provenance or {})}
            apply_derived_growth(payload, derived[record.symbol])
            apply_official_provenance(payload)
            updates = {
                ("eps_growth_quarterly" if k == "eps_growth_qq"
                 else "eps_growth_annual" if k == "eps_growth_yy" else k): v
                for k, v in payload.items() if k in GROWTH_FIELDS
            }
            updates["field_provenance"] = payload["field_provenance"]
            if any(getattr(record, column) != value for column, value in updates.items()):
                for column, value in updates.items():
                    setattr(record, column, value)
                changed.append(record.symbol)
        return changed
