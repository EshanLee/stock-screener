"""Apply TW official valuations (P/E, P/B, dividend yield) to fundamentals payloads.

Every fundamentals write (bundle import, Yahoo refresh, on-demand fetch) goes
through ``FundamentalsCacheService._prepare_for_storage``, which calls
:func:`apply_official_valuation` for TW symbols, so a later provider refresh
does not put the provider's values back over the exchange's. Only a valuation
at most ``MAX_VALUATION_AGE_DAYS`` old applies: if the official refresh stops,
provider values take over again instead of an ever older official figure.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterable, MutableMapping

from sqlalchemy import func
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models.tw_official_fundamentals import TwOfficialValuation

logger = logging.getLogger(__name__)

MAX_VALUATION_AGE_DAYS = 10
# payload field -> TwOfficialValuation column
VALUATION_FIELDS = {
    "pe_ratio": "pe_ratio",
    "price_to_book": "pb_ratio",
    "dividend_yield": "dividend_yield",
}
OFFICIAL_SOURCES_KEY = "official_field_sources"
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


def load_official_valuations(session_factory, symbols: Iterable[str]) -> dict[str, TwOfficialValuation]:
    """:func:`latest_official_valuations` in its own session; a database error yields none.

    The caller is storing provider fundamentals; failing that write because
    the overlay lookup failed would lose fresher provider data, so the error
    is logged and the payload is stored as fetched.
    """
    db = session_factory()
    try:
        rows = latest_official_valuations(db, symbols)
        for row in rows.values():
            db.expunge(row)
        return rows
    except SQLAlchemyError as exc:
        logger.warning("Could not read TW official valuations; storing provider values: %s", exc)
        return {}
    finally:
        db.close()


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
