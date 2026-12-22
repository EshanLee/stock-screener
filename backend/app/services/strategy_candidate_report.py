"""What a strategy result says about each candidate besides its conditions.

* ``rank_candidates``: the 優先研究 (research priority) order;
* ``load_provenance``: where the price and fundamentals came from, and when;
* ``completeness``: how much of what the strategy asks for is present;
* ``data_risk_notes``: risks the data itself shows, whatever the strategy.

The order is a plain rule a reader can redo by hand, not a score: more bonus
conditions passed first, then the strategy's own sort field, then symbol.
Risk notes and missing data are shown next to a candidate and never move it.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Iterable, Mapping, Sequence

from sqlalchemy import and_, func, select
from sqlalchemy.orm import Session

from app.models.stock import StockFundamental, StockPrice
from app.services.growth_cadence_service import (
    GROWTH_QUALITY_FIELDS,
    QUALITY_LOW_BASE,
    QUALITY_NEGATIVE_BASE,
)

RANKING_NAME = "優先研究"
# A bar without a source came through the default provider path.
DEFAULT_PRICE_SOURCE = "yahoo"
_RELIABLE_SUFFIX = "_reliable"

_GROWTH_LABELS = {
    "eps_growth_qq": "Quarterly EPS growth",
    "sales_growth_qq": "Quarterly sales growth",
    "eps_growth_yy": "Year-over-year EPS growth",
    "sales_growth_yy": "Year-over-year sales growth",
}
_BASE_LABELS = {QUALITY_LOW_BASE: "a very small base", QUALITY_NEGATIVE_BASE: "a loss"}
_RESTRICTION_LABELS = {
    "altered_trading": "Altered trading method (full delivery)",
    "periodic_call": "Periodic call auction trading",
    "managed": "Managed stock",
    "suspended": "Trading suspended",
}


def rank_candidates(candidates: list[dict[str, Any]]) -> None:
    """Order in place by bonus conditions passed; ties keep the strategy's sort."""

    candidates.sort(key=lambda candidate: -candidate["bonus_passed"])
    for rank, candidate in enumerate(candidates, start=1):
        candidate["priority_rank"] = rank


def ranking_summary(*, sort: Mapping[str, str], bonus_total: int, considered: int, matched: int) -> dict[str, Any]:
    order = [f"{sort['field']} {sort['order']}", "symbol"]
    if bonus_total:
        order.insert(0, "bonus conditions passed")
    return {
        "name": RANKING_NAME,
        "order": order,
        "considered": considered,
        # Only a strategy with bonus conditions and very many matches is cut:
        # rows past the cut could have more bonus passes than those ranked.
        "complete": not bonus_total or considered >= matched,
    }


def _utc(value: datetime | None) -> datetime | None:
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def load_provenance(
    db: Session, rows: Mapping[str, Mapping[str, Any]], *, as_of: date, captured_at: datetime | None
) -> dict[str, dict[str, Any]]:
    """Price and fundamentals origin per symbol, for rows of one run.

    ``captured_at`` is when the run was published: values on its rows are as
    stored then. Fundamentals refreshed since are marked, because the row
    still holds the earlier value.
    """

    symbols = sorted(rows)
    if not symbols:
        return {}
    newest = (
        select(StockPrice.symbol, func.max(StockPrice.date).label("date"))
        .where(StockPrice.symbol.in_(symbols), StockPrice.date <= as_of)
        .group_by(StockPrice.symbol)
        .subquery()
    )
    bars = {
        symbol: (bar_date, source)
        for symbol, bar_date, source in db.execute(
            select(StockPrice.symbol, StockPrice.date, StockPrice.source).join(
                newest,
                and_(StockPrice.symbol == newest.c.symbol, StockPrice.date == newest.c.date),
            )
        )
    }
    stored = {
        symbol: (_utc(updated_at), quarter)
        for symbol, updated_at, quarter in db.execute(
            select(
                StockFundamental.symbol,
                StockFundamental.updated_at,
                StockFundamental.recent_quarter_date,
            ).where(StockFundamental.symbol.in_(symbols))
        )
    }
    captured_at = _utc(captured_at)
    out: dict[str, dict[str, Any]] = {}
    for symbol in symbols:
        bar_date, source = bars.get(symbol, (None, None))
        updated_at, quarter = stored.get(symbol, (None, None))
        out[symbol] = {
            "price": {
                "source": (source or DEFAULT_PRICE_SOURCE) if bar_date else None,
                "date": bar_date.isoformat() if bar_date else None,
                "status": "missing" if bar_date is None else "end_of_day" if bar_date >= as_of else "stale",
            },
            "fundamentals": {
                "sources": dict(rows[symbol].get("fundamental_sources") or {}),
                "latest_quarter": str(quarter)[:10] if quarter else None,
                "last_updated": updated_at.isoformat() if updated_at else None,
                "updated_since_run": (
                    updated_at > captured_at if updated_at and captured_at else None
                ),
            },
        }
    return out


def completeness(
    row: Mapping[str, Any], results: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Share of the enabled conditions the row had data for."""

    with_data = sum(1 for result in results if result["status"] != "missing")
    missing_fields = list(dict.fromkeys(
        field for result in results for field, value in result["values"].items() if value is None
    ))
    row_status = row.get("data_status")
    return {
        "status": "complete" if with_data == len(results) and row_status == "complete" else "partial",
        "conditions_with_data": with_data,
        "conditions_total": len(results),
        "missing_fields": missing_fields,
        "price_history": row_status,
        "price_bars": row.get("history_bars"),
    }


def data_risk_notes(
    row: Mapping[str, Any],
    referenced_fields: Iterable[str],
    provenance: Mapping[str, Any],
    restrictions: Sequence[Mapping[str, Any]],
) -> list[str]:
    notes = []
    for restriction in restrictions:
        if restriction["kind"] == "disposition":
            notes.append(f"Under disposition from {restriction['start']} to {restriction['end']}")
        else:
            notes.append(_RESTRICTION_LABELS[restriction["kind"]])
    quality = row.get("growth_quality") or {}
    fields = {field.removesuffix(_RELIABLE_SUFFIX) for field in referenced_fields}
    for field in GROWTH_QUALITY_FIELDS:
        base = _BASE_LABELS.get(quality.get(field))
        if field in fields and base:
            notes.append(f"{_GROWTH_LABELS[field]} is measured from {base}")
    if row.get("data_status") == "insufficient_history":
        notes.append("Too little price history for some measures")
    price = provenance.get("price") or {}
    if price.get("status") == "stale":
        notes.append(f"Last price bar is from {price['date']}, before the run's session")
    return notes


__all__ = [
    "RANKING_NAME",
    "completeness",
    "data_risk_notes",
    "load_provenance",
    "rank_candidates",
    "ranking_summary",
]
