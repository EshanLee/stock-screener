"""Keep cached price frames consistent with official bars stored in the database.

``stock_price_persistence`` stops a refetch from overwriting an official bar
in PostgreSQL, but a fetched frame is also written to Redis, and the delta
refresh merges fetched rows into the cached frame. Without this overlay the
cache would serve the provider's values for a session whose database row is
official. Only symbols on exchanges with an official source are looked up.
"""

from __future__ import annotations

import logging
import math
from typing import Callable, Mapping

import pandas as pd
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models.stock import StockPrice
from app.services.stock_price_persistence import OFFICIAL_PRICE_SOURCES

logger = logging.getLogger(__name__)

# Suffixes of symbols whose exchanges publish an official close we reconcile.
OFFICIAL_SOURCE_SUFFIXES = (".TW", ".TWO")
_QUERY_CHUNK = 500


def _frame_dates(frame: pd.DataFrame) -> pd.Series:
    sessions = frame["Date"] if "Date" in frame.columns else frame.index.to_series()
    return pd.Series(pd.to_datetime(sessions).dt.date.to_numpy(), index=frame.index)


def overlay_official_bars(
    session_factory: Callable[[], Session],
    frames: Mapping[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """``frames`` with official bars replacing the matching sessions' OHLCV.

    ``Adj Close`` keeps the frame's own adjustment ratio. Frames without an
    official session are returned as they are (not copied). A database error
    is logged and leaves the frames unchanged: the cache then carries provider
    values until its next rebuild from the database, as before this overlay.
    """
    result = dict(frames)
    candidates = {
        symbol: frame
        for symbol, frame in frames.items()
        if frame is not None
        and not frame.empty
        and str(symbol).upper().endswith(OFFICIAL_SOURCE_SUFFIXES)
    }
    if not candidates:
        return result

    dates_by_symbol = {symbol: _frame_dates(frame) for symbol, frame in candidates.items()}
    all_dates = [d for dates in dates_by_symbol.values() for d in dates if d is not None]
    if not all_dates:
        return result
    start, end = min(all_dates), max(all_dates)
    official: dict[str, dict] = {}
    db = session_factory()
    try:
        symbols = list(candidates)
        for offset in range(0, len(symbols), _QUERY_CHUNK):
            rows = db.query(
                StockPrice.symbol, StockPrice.date, StockPrice.open, StockPrice.high,
                StockPrice.low, StockPrice.close, StockPrice.volume,
            ).filter(
                StockPrice.symbol.in_(symbols[offset:offset + _QUERY_CHUNK]),
                StockPrice.date >= start,
                StockPrice.date <= end,
                StockPrice.source.in_(sorted(OFFICIAL_PRICE_SOURCES)),
            )
            for symbol, day, open_, high, low, close, volume in rows:
                official.setdefault(symbol, {})[day] = (open_, high, low, close, volume)
    except SQLAlchemyError as exc:
        logger.warning(
            "Could not read official bars for %d cached frames; caching them as fetched: %s",
            len(candidates), exc,
        )
        return result
    finally:
        db.close()

    for symbol, bars in official.items():
        frame = candidates[symbol]
        dates = dates_by_symbol[symbol]
        mask = dates.isin(list(bars))
        if not mask.any():
            continue
        patched = frame.copy()
        for label in dates.index[mask]:
            open_, high, low, close, volume = bars[dates[label]]
            old_close = patched.at[label, "Close"] if "Close" in patched.columns else None
            if "Adj Close" in patched.columns:
                old_adj = patched.at[label, "Adj Close"]
                ratio = (
                    float(old_adj) / float(old_close)
                    if old_close is not None
                    and math.isfinite(float(old_close)) and float(old_close) > 0
                    and math.isfinite(float(old_adj)) and float(old_adj) > 0
                    else 1.0
                )
                patched.at[label, "Adj Close"] = close * ratio
            for column, value in (("Open", open_), ("High", high), ("Low", low),
                                  ("Close", close), ("Volume", volume)):
                if column in patched.columns:
                    patched.at[label, column] = value
        result[symbol] = patched
    return result
