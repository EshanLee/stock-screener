"""US growth and EPS-rating fields derived from SEC EDGAR XBRL frames.

One frame request returns a concept's value for every filer in one calendar
period, so the whole history costs about 250 requests: per concept, one
frame per quarter since ``HISTORY_START_YEAR`` and one per year. Frames are
refetched while filings for them still arrive (``_refresh_after``).

Per company (CIK), one EPS concept and one revenue concept are used for all
periods, the one with the most recent quarters, so a company that switched
tags does not mix two definitions. Most companies report no standalone Q4:
it is derived as the annual figure minus the three quarters inside that
fiscal year. For EPS that difference only approximates the reported Q4
figure (share counts change through the year), as Yahoo's own derived Q4
does.

The growth fields are computed by the same code the Yahoo path uses
(``growth_cadence_service``, ``EPSRatingService``), stored in
``us_derived_growth`` and kept on ``stock_fundamentals`` by the overlay.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Iterable

import pandas as pd
from sqlalchemy.orm import Session

from app.models.stock_universe import StockUniverse
from app.models.us_sec_fundamentals import UsDerivedGrowth, UsSecFact, UsSecFrameFetch
from app.services.derived_growth_apply import rank_and_apply_derived_growth
from app.services.eps_rating_service import EPSRatingService
from app.services.growth_cadence_service import compute_cadence_aware_growth
from app.services.official_fundamentals_overlay import GROWTH_FIELDS
from app.services.sec_frames_client import SOURCE_SEC, SecError, SecFramesClient
from app.services.tw_official_fundamentals_service import _upsert

logger = logging.getLogger(__name__)

EPS_UNIT = "USD-per-shares"
REVENUE_UNIT = "USD"
# In preference order: a tie in coverage goes to the earlier concept.
EPS_CONCEPTS = ("EarningsPerShareDiluted", "EarningsPerShareBasic")
REVENUE_CONCEPTS = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet",
)
CONCEPT_UNITS = {**{c: EPS_UNIT for c in EPS_CONCEPTS}, **{c: REVENUE_UNIT for c in REVENUE_CONCEPTS}}
HISTORY_START_YEAR = 2019
# Filings for a period keep arriving for months (late filers, amendments).
RECENT_QUARTER_FRAMES = 4
RECENT_YEAR_FRAMES = 2
REFRESH_RECENT_AFTER = timedelta(hours=20)
REFRESH_OLD_AFTER = timedelta(days=30)
RETRY_ERROR_AFTER = timedelta(hours=6)
QUARTER_DAYS = (75, 105)
YEAR_DAYS = (340, 390)
CONCEPT_COVERAGE_DAYS = 800
MAX_QUARTERS = 24
_DATE_SLACK = timedelta(days=10)
_DERIVE_CHUNK = 500


@dataclass
class SecRunResult:
    status: str = "ok"
    frames_requested: int = 0
    frames_fetched: int = 0
    frames_empty: int = 0
    frames_failed: int = 0
    facts_stored: int = 0
    mapped_symbols: int = 0
    derived: int = 0
    removed: int = 0
    changed_symbols: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "status": self.status, "frames_requested": self.frames_requested,
            "frames_fetched": self.frames_fetched, "frames_empty": self.frames_empty,
            "frames_failed": self.frames_failed, "facts_stored": self.facts_stored,
            "mapped_symbols": self.mapped_symbols, "derived": self.derived,
            "removed": self.removed, "changed": len(self.changed_symbols),
        }


def frame_periods(today: date) -> list[str]:
    """Quarter frames (CY2019Q1...) then year frames (CY2019...), oldest first, up to ``today``."""
    current_quarter = (today.month - 1) // 3 + 1
    quarters = [
        f"CY{year}Q{q}"
        for year in range(HISTORY_START_YEAR, today.year + 1)
        for q in range(1, 5)
        if (year, q) <= (today.year, current_quarter)
    ]
    years = [f"CY{year}" for year in range(HISTORY_START_YEAR, today.year + 1)]
    return quarters + years


def _is_recent(period: str, today: date) -> bool:
    year = int(period[2:6])
    if "Q" in period:
        index = year * 4 + int(period[-1]) - 1
        current = today.year * 4 + (today.month - 1) // 3
        return current - index < RECENT_QUARTER_FRAMES
    return today.year - year < RECENT_YEAR_FRAMES


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def frames_due(db: Session, now: datetime) -> list[tuple[str, str]]:
    """(concept, period) frames never fetched, then those due a refetch."""
    today = now.date()
    fetched = {(f.concept, f.period): f for f in db.query(UsSecFrameFetch)}
    never, due = [], []
    for period in frame_periods(today):
        for concept in CONCEPT_UNITS:
            state = fetched.get((concept, period))
            if state is None:
                never.append((concept, period))
                continue
            age = now - _aware(state.fetched_at)
            if state.status == "error":
                wait = RETRY_ERROR_AFTER
            elif _is_recent(period, today):
                wait = REFRESH_RECENT_AFTER
            else:
                wait = REFRESH_OLD_AFTER
            if age >= wait:
                due.append((concept, period))
    return never + due


def fact_rows(concept: str, data: Iterable[dict[str, Any]], fetched_at: datetime) -> list[dict[str, Any]]:
    rows: dict[tuple[int, date, date], dict[str, Any]] = {}
    for raw in data:
        try:
            cik = int(raw["cik"])
            start = date.fromisoformat(str(raw["start"]))
            end = date.fromisoformat(str(raw["end"]))
            value = float(raw["val"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(value) or end < start:
            continue
        rows[(cik, start, end)] = {
            "cik": cik, "concept": concept, "period_start": start, "period_end": end,
            "value": value, "accn": str(raw.get("accn") or "")[:32] or None,
            "fetched_at": fetched_at,
        }
    return list(rows.values())


# ---------------------------------------------------------------- derivation

Fact = tuple[date, date, float]  # (start, end, value)


def _days(start: date, end: date) -> int:
    return (end - start).days


def _split(facts: Iterable[Fact]) -> tuple[dict[date, Fact], dict[date, Fact]]:
    """Quarter-long and year-long facts, keyed by period end."""
    quarters: dict[date, Fact] = {}
    years: dict[date, Fact] = {}
    for fact in facts:
        days = _days(fact[0], fact[1])
        if QUARTER_DAYS[0] <= days <= QUARTER_DAYS[1]:
            target, ideal = quarters, 91
        elif YEAR_DAYS[0] <= days <= YEAR_DAYS[1]:
            target, ideal = years, 365
        else:
            continue
        current = target.get(fact[1])
        if current is None or abs(days - ideal) < abs(_days(current[0], current[1]) - ideal):
            target[fact[1]] = fact
    return quarters, years


def with_derived_q4(quarters: dict[date, Fact], years: dict[date, Fact]) -> dict[date, Fact]:
    """``quarters`` plus each fiscal year's missing last quarter (year minus its three quarters)."""
    result = dict(quarters)
    for end, (start, _, total) in years.items():
        if any(abs(q_end - end) <= _DATE_SLACK for q_end in quarters):
            continue
        inside = [q for q in quarters.values()
                  if q[0] >= start - _DATE_SLACK and q[1] <= end - timedelta(days=QUARTER_DAYS[0])]
        if len(inside) != 3:
            continue
        last_end = max(q[1] for q in inside)
        result[end] = (last_end + timedelta(days=1), end, total - sum(q[2] for q in inside))
    return result


def _pick_concept(series: dict[str, dict[date, Fact]], order: tuple[str, ...], today: date) -> str | None:
    cutoff = today - timedelta(days=CONCEPT_COVERAGE_DAYS)
    best, best_score = None, 0
    for concept in order:
        score = sum(1 for end in series.get(concept, {}) if end >= cutoff)
        if score > best_score:
            best, best_score = concept, score
    return best


def derive_company_metrics(
    facts_by_concept: dict[str, list[Fact]],
    today: date,
) -> tuple[dict[str, Any], date] | None:
    """Growth and EPS-rating fields for one company, and the newest quarter they cover."""
    quarters: dict[str, dict[date, Fact]] = {}
    years: dict[str, dict[date, Fact]] = {}
    for concept, facts in facts_by_concept.items():
        q, y = _split(facts)
        quarters[concept] = with_derived_q4(q, y)
        years[concept] = y
    eps_concept = _pick_concept(quarters, EPS_CONCEPTS, today)
    revenue_concept = _pick_concept(quarters, REVENUE_CONCEPTS, today)
    if eps_concept is None and revenue_concept is None:
        return None
    eps = {end: f[2] for end, f in quarters.get(eps_concept, {}).items()} if eps_concept else {}
    revenue: dict[date, float] = {}
    for end, fact in (quarters.get(revenue_concept, {}) if revenue_concept else {}).items():
        # File both statements' figures under one date when they differ by days.
        match = next((e for e in eps if abs(e - end) <= timedelta(days=7)), end)
        revenue[match] = fact[2]
    ends = sorted(set(eps) | set(revenue), reverse=True)[:MAX_QUARTERS]
    if not ends:
        return None
    columns = [pd.Timestamp(end) for end in ends]
    quarterly = pd.DataFrame(
        [[eps.get(end) for end in ends], [revenue.get(end) for end in ends]],
        index=["Diluted EPS", "Total Revenue"], columns=columns, dtype=float,
    )
    annual_eps = sorted(years.get(eps_concept, {}).items(), reverse=True) if eps_concept else []
    annual = pd.DataFrame(
        [[fact[2] for _, fact in annual_eps]],
        index=["Diluted EPS"], columns=[pd.Timestamp(end) for end, _ in annual_eps], dtype=float,
    )
    metrics = dict(compute_cadence_aware_growth(quarterly, market="US"))
    metrics.update(EPSRatingService().calculate_eps_rating_data(annual, quarterly))
    for key in ("recent_quarter_date", "previous_quarter_date", "growth_comparable_period_date"):
        if metrics.get(key) is not None:
            metrics[key] = str(pd.Timestamp(metrics[key]))
    result = {key: metrics.get(key) for key in GROWTH_FIELDS if key != "eps_rating"}
    return result, ends[0]


def normalize_ticker(ticker: str) -> str:
    return ticker.strip().upper().replace(".", "-")


def us_symbols_by_cik(db: Session, pairs: Iterable[tuple[int, str]]) -> dict[int, list[str]]:
    """CIK -> active US universe symbols, from SEC's (CIK, ticker) pairs."""
    universe = {
        symbol for (symbol,) in db.query(StockUniverse.symbol).filter(
            StockUniverse.market == "US", StockUniverse.is_active.is_(True)
        )
    }
    mapping: dict[int, list[str]] = {}
    for cik, ticker in pairs:
        symbol = normalize_ticker(ticker)
        if symbol in universe and symbol not in mapping.setdefault(cik, []):
            mapping[cik].append(symbol)
    return {cik: symbols for cik, symbols in mapping.items() if symbols}


class UsSecGrowthService:
    def __init__(self, client: SecFramesClient, *, clock: Callable[[], datetime] | None = None) -> None:
        self._client = client
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def fetch_frames(self, db: Session, max_requests: int, result: SecRunResult) -> None:
        frames = frames_due(db, self._clock())[:max(0, max_requests)]
        result.frames_requested = len(frames)
        for concept, period in frames:
            now = self._clock()
            state = db.get(UsSecFrameFetch, (concept, period)) or UsSecFrameFetch(
                concept=concept, period=period)
            try:
                data = self._client.frame(concept, CONCEPT_UNITS[concept], period)
            except SecError as exc:
                result.frames_failed += 1
                state.fetched_at, state.status, state.last_error = now, "error", str(exc)[:500]
                db.merge(state)
                db.commit()
                continue
            rows = fact_rows(concept, data, now)
            _upsert(db, UsSecFact, rows, ("cik", "concept", "period_start", "period_end"))
            state.fetched_at, state.rows, state.last_error = now, len(rows), None
            state.status = "ok" if rows else "empty"
            db.merge(state)
            db.commit()
            result.facts_stored += len(rows)
            if rows:
                result.frames_fetched += 1
            else:
                result.frames_empty += 1

    def derive(self, db: Session, symbols_by_cik: dict[int, list[str]], result: SecRunResult) -> None:
        now = self._clock()
        today = now.date()
        existing = {row.symbol: row for row in db.query(UsDerivedGrowth)}
        kept: set[str] = set()
        ciks = sorted(symbols_by_cik)
        for start in range(0, len(ciks), _DERIVE_CHUNK):
            chunk = ciks[start:start + _DERIVE_CHUNK]
            facts: dict[int, dict[str, list[Fact]]] = {}
            for cik, concept, p_start, p_end, value in db.query(
                UsSecFact.cik, UsSecFact.concept, UsSecFact.period_start,
                UsSecFact.period_end, UsSecFact.value,
            ).filter(UsSecFact.cik.in_(chunk)):
                facts.setdefault(cik, {}).setdefault(concept, []).append((p_start, p_end, value))
            for cik in chunk:
                derived = derive_company_metrics(facts.get(cik, {}), today)
                if derived is None:
                    continue
                metrics, quarter_end = derived
                for symbol in symbols_by_cik[cik]:
                    previous = existing.get(symbol)
                    rating = (previous.metrics or {}).get("eps_rating") if previous else None
                    db.merge(UsDerivedGrowth(
                        symbol=symbol, cik=cik, source=SOURCE_SEC, quarter_end=quarter_end,
                        metrics={**metrics, "eps_rating": rating}, computed_at=now,
                    ))
                    kept.add(symbol)
                    result.derived += 1
            db.flush()
        stale = set(existing) - kept
        if stale:
            db.query(UsDerivedGrowth).filter(
                UsDerivedGrowth.symbol.in_(sorted(stale))
            ).delete(synchronize_session=False)
            result.removed = len(stale)

    def run(self, db: Session, max_requests: int) -> SecRunResult:
        """Fetch due frames (at most ``max_requests``), then rederive and rerank US growth.

        A frame that fails is recorded and retried later; the derivation runs
        on whatever facts are stored. Without the ticker map nothing is
        derived, and stored growth stays as it was.
        """
        result = SecRunResult()
        self.fetch_frames(db, max_requests, result)
        try:
            pairs = self._client.company_tickers()
        except SecError as exc:
            logger.warning("SEC ticker map unavailable; keeping stored US growth: %s", exc)
            result.status = "ticker_map_unavailable"
            return result
        symbols_by_cik = us_symbols_by_cik(db, pairs)
        result.mapped_symbols = sum(len(s) for s in symbols_by_cik.values())
        self.derive(db, symbols_by_cik, result)
        result.changed_symbols = rank_and_apply_derived_growth(db, UsDerivedGrowth)
        db.commit()
        if result.frames_failed:
            result.status = "partial"
        return result
