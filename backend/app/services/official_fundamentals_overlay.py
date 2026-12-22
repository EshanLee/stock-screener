"""Apply official valuations and derived growth to fundamentals payloads.

TW payloads take exchange valuations and FinMind-derived growth; US payloads
take growth derived from SEC EDGAR filings (``us_derived_growth``), and
Finnhub ratios fill the fields the provider left empty (``us_finnhub_metrics``,
at most ``MAX_FILL_AGE_DAYS`` old).

Every fundamentals write (bundle import, Yahoo refresh, on-demand fetch) goes
through ``FundamentalsCacheService._prepare_for_storage``, which calls
:func:`apply_official_valuation` for TW symbols, so a later provider refresh
does not put the provider's values back over the exchange's. Only a valuation
at most ``MAX_VALUATION_AGE_DAYS`` old applies: if the official refresh stops,
provider values take over again instead of an ever older official figure.

Growth fields (``GROWTH_FIELDS``) come from ``tw_derived_growth``, computed
from single-quarter history; they apply while the newest quarter they cover
ended at most ``MAX_GROWTH_QUARTER_AGE_DAYS`` ago (a quarter's report is due
within about 45 days, so a year covers a missed season without keeping
figures from a company that stopped reporting).
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterable, MutableMapping

from sqlalchemy import func
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from dataclasses import dataclass

from app.models.tw_official_fundamentals import TwDerivedGrowth, TwOfficialValuation
from app.models.us_sec_fundamentals import UsDerivedGrowth, UsFinnhubMetrics

logger = logging.getLogger(__name__)

MAX_VALUATION_AGE_DAYS = 10
# payload field -> TwOfficialValuation column
VALUATION_FIELDS = {
    "pe_ratio": "pe_ratio",
    "price_to_book": "pb_ratio",
    "dividend_yield": "dividend_yield",
}
MAX_GROWTH_QUARTER_AGE_DAYS = 365
MAX_FILL_AGE_DAYS = 30
FILL_SOURCE = "finnhub"
# Payload keys (as fundamentals payloads name them) the derived growth sets.
GROWTH_FIELDS = (
    "eps_growth_qq", "sales_growth_qq", "eps_growth_yy", "sales_growth_yy",
    "recent_quarter_date", "previous_quarter_date", "growth_reporting_cadence",
    "growth_metric_basis", "growth_comparable_period_date", "growth_reference_gap_days",
    "growth_quality", "eps_5yr_cagr", "eps_q1_yoy", "eps_q2_yoy", "eps_raw_score", "eps_years_available",
    "eps_rating",
)
OFFICIAL_SOURCES_KEY = "official_field_sources"


@dataclass(frozen=True)
class OfficialOverlay:
    valuation: TwOfficialValuation | None = None
    growth: Any = None  # TwDerivedGrowth or UsDerivedGrowth
    fill: Any = None  # UsFinnhubMetrics
_QUERY_CHUNK = 500


def _today() -> date:
    return datetime.now(timezone.utc).date()


def latest_official_valuations(
    db: Session,
    symbols: Iterable[str],
    *,
    today: date | None = None,
) -> dict[str, TwOfficialValuation]:
    """Each symbol's newest valuation no older than ``MAX_VALUATION_AGE_DAYS``."""
    symbols = list(dict.fromkeys(symbols))
    cutoff = (today or _today()) - timedelta(days=MAX_VALUATION_AGE_DAYS)
    latest: dict[str, TwOfficialValuation] = {}
    for start in range(0, len(symbols), _QUERY_CHUNK):
        chunk = symbols[start:start + _QUERY_CHUNK]
        newest = (
            db.query(TwOfficialValuation.symbol, func.max(TwOfficialValuation.date).label("day"))
            .filter(TwOfficialValuation.symbol.in_(chunk), TwOfficialValuation.date >= cutoff)
            .group_by(TwOfficialValuation.symbol)
            .subquery()
        )
        rows = db.query(TwOfficialValuation).join(
            newest,
            (TwOfficialValuation.symbol == newest.c.symbol)
            & (TwOfficialValuation.date == newest.c.day),
        )
        for row in rows:
            latest[row.symbol] = row
    return latest


def current_derived_growth(
    db: Session,
    symbols: Iterable[str],
    *,
    today: date | None = None,
    model: Any = TwDerivedGrowth,
) -> dict[str, Any]:
    """Derived growth rows (from ``model``'s table) whose newest quarter is recent enough."""
    symbols = list(dict.fromkeys(symbols))
    cutoff = (today or _today()) - timedelta(days=MAX_GROWTH_QUARTER_AGE_DAYS)
    found: dict[str, Any] = {}
    for start in range(0, len(symbols), _QUERY_CHUNK):
        for row in db.query(model).filter(
            model.symbol.in_(symbols[start:start + _QUERY_CHUNK]),
            model.quarter_end >= cutoff,
        ):
            found[row.symbol] = row
    return found


def _us_derived_growth(db: Session, symbols: Iterable[str]) -> dict[str, Any]:
    return current_derived_growth(db, symbols, model=UsDerivedGrowth)


def current_fill_metrics(
    db: Session,
    symbols: Iterable[str],
    *,
    now: datetime | None = None,
) -> dict[str, UsFinnhubMetrics]:
    """Finnhub metrics fetched at most ``MAX_FILL_AGE_DAYS`` ago."""
    symbols = list(dict.fromkeys(symbols))
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=MAX_FILL_AGE_DAYS)
    found: dict[str, UsFinnhubMetrics] = {}
    for start in range(0, len(symbols), _QUERY_CHUNK):
        for row in db.query(UsFinnhubMetrics).filter(
            UsFinnhubMetrics.symbol.in_(symbols[start:start + _QUERY_CHUNK]),
            UsFinnhubMetrics.status == "ok",
            UsFinnhubMetrics.fetched_at >= cutoff,
        ):
            found[row.symbol] = row
    return found


def load_official_overlays(
    session_factory,
    symbols: Iterable[str],
    market: str = "TW",
) -> dict[str, OfficialOverlay]:
    """Each symbol's current valuation and derived growth.

    TW symbols take exchange valuations and FinMind-derived growth; US
    symbols take SEC-derived growth only.

    Each lookup that fails yields nothing for its part only: the caller is
    storing provider fundamentals, and failing that write because a lookup
    failed would lose fresher provider data, so the error is logged and the
    payload keeps the provider's values for that part.
    """
    symbols = list(symbols)
    if not symbols:
        return {}
    if str(market or "").upper() == "US":
        lookups = (("growth", _us_derived_growth), ("fill", current_fill_metrics))
    else:
        lookups = (("valuation", latest_official_valuations), ("growth", current_derived_growth))
    found: dict[str, dict] = {"valuation": {}, "growth": {}, "fill": {}}
    for name, lookup in lookups:
        db = session_factory()
        try:
            rows = lookup(db, symbols)
            for row in rows.values():
                db.expunge(row)
            found[name] = rows
        except SQLAlchemyError as exc:
            logger.warning("Could not read %s official %s; storing provider values: %s", market, name, exc)
            found[name] = {}
        finally:
            db.close()
    valuations, growth, fill = found["valuation"], found["growth"], found["fill"]
    return {
        symbol: OfficialOverlay(valuations.get(symbol), growth.get(symbol), fill.get(symbol))
        for symbol in set(valuations) | set(growth) | set(fill)
    }


def apply_official_overlay(payload: MutableMapping[str, Any], overlay: OfficialOverlay | None) -> bool:
    if overlay is None:
        return False
    applied = apply_official_valuation(payload, overlay.valuation)
    applied = apply_derived_growth(payload, overlay.growth) or applied
    return fill_missing_metrics(payload, overlay.fill) or applied


def fill_missing_metrics(payload: MutableMapping[str, Any], fill: Any) -> bool:
    """Set each of ``fill``'s fields the payload lacks; return whether any was set.

    A field still marked as Finnhub's from an earlier fill counts as missing,
    so a newer Finnhub figure replaces it; a provider's own value is kept.
    """
    if fill is None or not fill.metrics:
        return False
    provenance = payload.get("field_provenance") or {}
    sources = dict(payload.get(OFFICIAL_SOURCES_KEY) or {})
    filled = False
    for field, value in fill.metrics.items():
        if value is None:
            continue
        if payload.get(field) is not None and provenance.get(field) != FILL_SOURCE:
            continue
        if field in sources:  # an official figure already set it
            continue
        payload[field] = value
        sources[field] = {"source": FILL_SOURCE, "as_of": _aware_date(fill.fetched_at)}
        filled = True
    if filled:
        payload[OFFICIAL_SOURCES_KEY] = sources
    return filled


def _aware_date(value: datetime) -> str:
    return value.date().isoformat()


def apply_derived_growth(payload: MutableMapping[str, Any], growth: Any) -> bool:
    """Write the derived growth fields into ``payload``; return whether it applied."""
    if growth is None:
        return False
    metrics = growth.metrics or {}
    sources = dict(payload.get(OFFICIAL_SOURCES_KEY) or {})
    for field in GROWTH_FIELDS:
        payload[field] = metrics.get(field)
        sources[field] = {"source": growth.source, "as_of": growth.quarter_end.isoformat()}
    payload[OFFICIAL_SOURCES_KEY] = sources
    return True


def apply_official_valuation(
    payload: MutableMapping[str, Any],
    valuation: TwOfficialValuation | None,
) -> bool:
    """Write the valuation's fields into ``payload``; return whether it applied.

    The official figure replaces the provider's even when it is empty: the
    exchanges publish no P/E for a loss-making company, and a provider's
    stale positive P/E would contradict that.
    """
    if valuation is None:
        return False
    sources = dict(payload.get(OFFICIAL_SOURCES_KEY) or {})
    for field, column in VALUATION_FIELDS.items():
        payload[field] = getattr(valuation, column)
        sources[field] = {"source": valuation.source, "as_of": valuation.date.isoformat()}
    payload[OFFICIAL_SOURCES_KEY] = sources
    return True


def apply_official_provenance(payload: MutableMapping[str, Any]) -> None:
    """Point ``field_provenance`` at the official source for overlaid fields."""
    sources = payload.get(OFFICIAL_SOURCES_KEY)
    if not sources:
        return
    provenance = dict(payload.get("field_provenance") or {})
    for field, meta in sources.items():
        if payload.get(field) is None:
            provenance.pop(field, None)
        else:
            provenance[field] = meta["source"]
    payload["field_provenance"] = provenance
