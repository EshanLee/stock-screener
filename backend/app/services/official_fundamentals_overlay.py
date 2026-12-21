"""Apply TW official valuations and FinMind-derived growth to fundamentals payloads.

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

logger = logging.getLogger(__name__)

MAX_VALUATION_AGE_DAYS = 10
# payload field -> TwOfficialValuation column
VALUATION_FIELDS = {
    "pe_ratio": "pe_ratio",
    "price_to_book": "pb_ratio",
    "dividend_yield": "dividend_yield",
}
MAX_GROWTH_QUARTER_AGE_DAYS = 365
# Payload keys (as fundamentals payloads name them) the derived growth sets.
GROWTH_FIELDS = (
    "eps_growth_qq", "sales_growth_qq", "eps_growth_yy", "sales_growth_yy",
    "recent_quarter_date", "previous_quarter_date", "growth_reporting_cadence",
    "growth_metric_basis", "growth_comparable_period_date", "growth_reference_gap_days",
    "eps_5yr_cagr", "eps_q1_yoy", "eps_q2_yoy", "eps_raw_score", "eps_years_available",
    "eps_rating",
)
OFFICIAL_SOURCES_KEY = "official_field_sources"


@dataclass(frozen=True)
class OfficialOverlay:
    valuation: TwOfficialValuation | None = None
    growth: TwDerivedGrowth | None = None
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
) -> dict[str, TwDerivedGrowth]:
    symbols = list(dict.fromkeys(symbols))
    cutoff = (today or _today()) - timedelta(days=MAX_GROWTH_QUARTER_AGE_DAYS)
    found: dict[str, TwDerivedGrowth] = {}
    for start in range(0, len(symbols), _QUERY_CHUNK):
        for row in db.query(TwDerivedGrowth).filter(
            TwDerivedGrowth.symbol.in_(symbols[start:start + _QUERY_CHUNK]),
            TwDerivedGrowth.quarter_end >= cutoff,
        ):
            found[row.symbol] = row
    return found


def load_official_overlays(session_factory, symbols: Iterable[str]) -> dict[str, OfficialOverlay]:
    """Each symbol's current valuation and derived growth.

    Each lookup that fails yields nothing for its part only: the caller is
    storing provider fundamentals, and failing that write because a lookup
    failed would lose fresher provider data, so the error is logged and the
    payload keeps the provider's values for that part.
    """
    symbols = list(symbols)
    if not symbols:
        return {}
    found: dict[str, dict] = {}
    for name, lookup in (("valuation", latest_official_valuations),
                         ("growth", current_derived_growth)):
        db = session_factory()
        try:
            rows = lookup(db, symbols)
            for row in rows.values():
                db.expunge(row)
            found[name] = rows
        except SQLAlchemyError as exc:
            logger.warning("Could not read TW official %s; storing provider values: %s", name, exc)
            found[name] = {}
        finally:
            db.close()
    valuations, growth = found["valuation"], found["growth"]
    return {
        symbol: OfficialOverlay(valuations.get(symbol), growth.get(symbol))
        for symbol in set(valuations) | set(growth)
    }


def apply_official_overlay(payload: MutableMapping[str, Any], overlay: OfficialOverlay | None) -> bool:
    if overlay is None:
        return False
    applied = apply_official_valuation(payload, overlay.valuation)
    return apply_derived_growth(payload, overlay.growth) or applied


def apply_derived_growth(payload: MutableMapping[str, Any], growth: TwDerivedGrowth | None) -> bool:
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
