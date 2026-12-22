"""Technical-indicator fields a scan row carries in its details JSON only.

``app.analysis.technical_indicators`` computes them from daily bars; both
persistence adapters filter on them through JSON bindings.
"""

from __future__ import annotations

SMA_WINDOWS: tuple[int, ...] = (5, 10, 20, 50, 100, 200)
SMA_SLOPE_WINDOWS: tuple[int, ...] = (20, 50, 200)
EMA_WINDOWS: tuple[int, ...] = (12, 26)
BREAKOUT_WINDOWS: tuple[int, ...] = (20, 55)

TECHNICAL_RANGE_FIELDS: tuple[str, ...] = (
    *(f"sma_{w}_distance" for w in SMA_WINDOWS),
    *(f"sma_{w}_slope_20d" for w in SMA_SLOPE_WINDOWS),
    *(f"ema_{w}_distance" for w in EMA_WINDOWS),
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "macd_hist_pct",
    "bb_percent_b",
    "bb_width_pct",
    "atr_14_pct",
    "adx_14",
    "plus_di_14",
    "minus_di_14",
    "di_spread_14",
    "obv_net_volume_20d_pct",
    "vwap_20_distance",
    "volume_ratio_20_50",
    "traded_value_20d",
    "bar_count",
)
TECHNICAL_BOOLEAN_FIELDS: tuple[str, ...] = (
    *(f"breakout_{w}d" for w in BREAKOUT_WINDOWS),
    "sma_stack_bullish",
)
# Date of the bar the indicators describe; shown, not filtered.
TECHNICAL_META_FIELDS: tuple[str, ...] = ("indicator_as_of",)

TECHNICAL_FILTER_FIELDS: tuple[str, ...] = TECHNICAL_RANGE_FIELDS + TECHNICAL_BOOLEAN_FIELDS
TECHNICAL_ROW_FIELDS: tuple[str, ...] = TECHNICAL_FILTER_FIELDS + TECHNICAL_META_FIELDS
