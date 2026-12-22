"""Daily-bar technical indicators for one stock's latest session.

Every value is computed from the OHLCV frame a scan already holds, so the
pack adds no provider call. A value needs enough bars for its window and is
``None`` otherwise; no value is extrapolated from a shorter history.

Units are chosen so that values compare across stocks and currencies:
distances, widths and slopes are percent of price, ``volume_ratio_20_50`` is a
ratio, and RSI, ADX and %B are on their usual 0-100 (0-1 for %B) scales. MACD
is also given in price units, as charting tools show it.

``vwap_20_distance`` is measured against a 20-session volume-weighted average
of the typical price ((high + low + close) / 3). It approximates VWAP from
daily bars and is not an intraday VWAP.

``traded_value_20d`` is the 20-session mean of close x volume in the
listing's own currency (USD for US, TWD for TW); compare it within a market.
``bar_count`` is the number of daily bars the frame held, so a history
requirement can be checked without knowing how far back the frame reaches.

A frame whose last bar is a session still in progress gives indicators for
that partial bar; scheduled feature runs read prices after the close.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd

from app.domain.scanning.technical_row_fields import (
    BREAKOUT_WINDOWS,
    EMA_WINDOWS,
    SMA_SLOPE_WINDOWS,
    SMA_WINDOWS,
)

SLOPE_LOOKBACK = 20  # sessions over which an SMA's slope is measured
RSI_PERIOD = 14
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9
BB_WINDOW, BB_STD = 20, 2.0
ATR_PERIOD = 14
ADX_PERIOD = 14
OBV_WINDOW = 20
VWAP_WINDOW = 20



def _value(series: pd.Series, digits: int = 2) -> Optional[float]:
    if series.empty:
        return None
    last = series.iloc[-1]
    if last is None or pd.isna(last) or not math.isfinite(float(last)):
        return None
    return round(float(last), digits)


def _pct_distance(price: float, reference: Optional[float]) -> Optional[float]:
    if reference is None or reference <= 0:
        return None
    return round((price - reference) / reference * 100.0, 2)


def _wilder(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def _rsi(close: pd.Series, period: int) -> pd.Series:
    change = close.diff()
    gain = _wilder(change.clip(lower=0), period)
    loss = _wilder(-change.clip(upper=0), period)
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    # No losses in the window: RSI is 100 by definition (0 when flat).
    rsi = rsi.where(loss != 0, np.where(gain > 0, 100.0, 50.0))
    return rsi.where(change.notna().cumsum() >= period)


def _adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int):
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1, skipna=False)
    atr = _wilder(tr, period)
    plus_di = 100 * _wilder(plus_dm, period) / atr.replace(0, np.nan)
    minus_di = 100 * _wilder(minus_dm, period) / atr.replace(0, np.nan)
    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / di_sum
    adx = _wilder(dx, period)
    return adx, plus_di, minus_di, atr


def compute_technical_indicators(price_data: pd.DataFrame | None) -> dict[str, object]:
    """Indicator values for the frame's last bar; missing keys mean too little history."""
    if price_data is None or price_data.empty:
        return {}
    needed = {"High", "Low", "Close", "Volume"}
    if not needed <= set(price_data.columns):
        return {}
    frame = price_data[["High", "Low", "Close", "Volume"]].astype(float)
    frame = frame[frame["Close"].notna()]
    if frame.empty:
        return {}
    close, high, low, volume = frame["Close"], frame["High"], frame["Low"], frame["Volume"]
    price = float(close.iloc[-1])
    if not math.isfinite(price) or price <= 0:
        return {}
    bars = len(close)
    out: dict[str, object] = {"bar_count": bars}

    sma_last: dict[int, float] = {}
    for window in SMA_WINDOWS:
        if bars >= window:
            sma = close.rolling(window).mean()
            sma_last[window] = float(sma.iloc[-1])
            out[f"sma_{window}_distance"] = _pct_distance(price, _value(sma, 6))
            if window in SMA_SLOPE_WINDOWS and bars >= window + SLOPE_LOOKBACK:
                past = float(sma.iloc[-1 - SLOPE_LOOKBACK])
                if past > 0:
                    out[f"sma_{window}_slope_20d"] = round(
                        (float(sma.iloc[-1]) - past) / past * 100.0, 2
                    )

    if all(window in sma_last for window in (20, 50, 200)):
        out["sma_stack_bullish"] = bool(
            price > sma_last[20] > sma_last[50] > sma_last[200]
        )

    # EMAs need a few times their span to settle; require 2x.
    emas = {}
    for window in (*EMA_WINDOWS, MACD_FAST, MACD_SLOW):
        if bars >= 2 * window and window not in emas:
            emas[window] = close.ewm(span=window, adjust=False).mean()
    for window in EMA_WINDOWS:
        if window in emas:
            out[f"ema_{window}_distance"] = _pct_distance(price, _value(emas[window], 6))

    if bars > RSI_PERIOD:
        out["rsi_14"] = _value(_rsi(close, RSI_PERIOD))

    if MACD_FAST in emas and MACD_SLOW in emas and bars >= 2 * MACD_SLOW + MACD_SIGNAL:
        macd = emas[MACD_FAST] - emas[MACD_SLOW]
        signal = macd.ewm(span=MACD_SIGNAL, adjust=False).mean()
        hist = macd - signal
        out["macd"] = _value(macd, 4)
        out["macd_signal"] = _value(signal, 4)
        out["macd_hist"] = _value(hist, 4)
        hist_last = _value(hist, 6)
        out["macd_hist_pct"] = (
            round(hist_last / price * 100.0, 3) if hist_last is not None else None
        )

    if bars >= BB_WINDOW:
        middle = close.rolling(BB_WINDOW).mean()
        sigma = close.rolling(BB_WINDOW).std(ddof=0)
        upper, lower = middle + BB_STD * sigma, middle - BB_STD * sigma
        width = float(upper.iloc[-1] - lower.iloc[-1])
        if width > 0:
            out["bb_percent_b"] = round((price - float(lower.iloc[-1])) / width, 3)
        mid = float(middle.iloc[-1])
        if mid > 0:
            out["bb_width_pct"] = round(width / mid * 100.0, 2)

    if bars > 2 * ADX_PERIOD:
        adx, plus_di, minus_di, atr = _adx(high, low, close, ADX_PERIOD)
        out["adx_14"] = _value(adx)
        out["plus_di_14"] = _value(plus_di)
        out["minus_di_14"] = _value(minus_di)
        if out["plus_di_14"] is not None and out["minus_di_14"] is not None:
            out["di_spread_14"] = round(out["plus_di_14"] - out["minus_di_14"], 2)
        atr_last = _value(atr, 6)
        if atr_last is not None:
            out["atr_14_pct"] = round(atr_last / price * 100.0, 2)

    if bars > OBV_WINDOW:
        direction = np.sign(close.diff()).fillna(0.0)
        signed = (direction * volume.fillna(0.0)).iloc[-OBV_WINDOW:]
        total = float(volume.fillna(0.0).iloc[-OBV_WINDOW:].sum())
        if total > 0:
            # Net OBV change over the window as a share of the window's volume:
            # +100 means every session closed up, -100 every session down.
            out["obv_net_volume_20d_pct"] = round(float(signed.sum()) / total * 100.0, 2)

    if bars >= VWAP_WINDOW:
        typical = ((high + low + close) / 3.0).iloc[-VWAP_WINDOW:]
        vol = volume.iloc[-VWAP_WINDOW:]
        weight = float(vol.sum())
        if weight > 0:
            vwap = float((typical * vol).sum()) / weight
            out["vwap_20_distance"] = _pct_distance(price, vwap)

    if bars >= 50:
        avg50 = float(volume.iloc[-50:].mean())
        avg20 = float(volume.iloc[-20:].mean())
        if avg50 > 0:
            out["volume_ratio_20_50"] = round(avg20 / avg50, 2)

    if bars >= 20:
        traded = (close * volume).iloc[-20:]
        if traded.notna().all():
            out["traded_value_20d"] = round(float(traded.mean()), 0)

    for window in BREAKOUT_WINDOWS:
        if bars > window:
            prior_high = float(high.iloc[-1 - window:-1].max())
            if math.isfinite(prior_high):
                out[f"breakout_{window}d"] = bool(price > prior_high)

    out["indicator_as_of"] = str(pd.Timestamp(close.index[-1]).date())
    return {k: v for k, v in out.items() if v is not None}
