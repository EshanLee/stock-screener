"""Rank derived EPS scores into ratings and write derived growth onto fundamentals.

Shared by the TW (FinMind) and US (SEC EDGAR) growth services: each keeps
its derived rows in its own table with the same columns (``symbol``,
``source``, ``quarter_end``, ``metrics``), and ratings are percentile ranks
within that table, so within one market.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from app.models.stock import StockFundamental
from app.services.eps_rating_service import EPSRatingService
from app.services.official_fundamentals_overlay import (
    GROWTH_FIELDS,
    apply_derived_growth,
    apply_official_provenance,
)

_PAYLOAD_TO_COLUMN = {"eps_growth_qq": "eps_growth_quarterly", "eps_growth_yy": "eps_growth_annual"}
_QUERY_CHUNK = 500


def rank_and_apply_derived_growth(db: Session, model: Any) -> list[str]:
    """Refresh ratings in ``model``'s rows, write them onto ``stock_fundamentals``; return changed symbols."""
    derived = {row.symbol: row for row in db.query(model)}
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
    symbols = list(derived)
    for start in range(0, len(symbols), _QUERY_CHUNK):
        chunk = symbols[start:start + _QUERY_CHUNK]
        for record in db.query(StockFundamental).filter(StockFundamental.symbol.in_(chunk)):
            payload: dict[str, Any] = {"field_provenance": dict(record.field_provenance or {})}
            apply_derived_growth(payload, derived[record.symbol])
            apply_official_provenance(payload)
            updates = {
                _PAYLOAD_TO_COLUMN.get(k, k): v
                for k, v in payload.items() if k in GROWTH_FIELDS
            }
            updates["field_provenance"] = payload["field_provenance"]
            if any(getattr(record, column) != value for column, value in updates.items()):
                for column, value in updates.items():
                    setattr(record, column, value)
                changed.append(record.symbol)
    return changed
