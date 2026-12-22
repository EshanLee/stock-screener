"""The strategies every install starts with.

The service seeds any key missing from ``screening_strategies`` on first read
and never overwrites a stored row, so edits survive upgrades; ``reset``
restores one strategy to the definition here.

CANSLIM and Minervini reuse their screeners' scores and flags and add the
underlying facts as separate conditions, so each test can be switched off or
re-thresholded alone. The next six read the technical pack and fundamental
ratios on the scan row. The two presets combine legs into one screen for one
market. Thresholds are starting points to tune, not advice.
"""

from __future__ import annotations

from typing import Any


def _c(
    cid: str,
    label: str,
    *rules: dict[str, Any],
    role: str = "required",
    match: str = "all",
    note: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": cid,
        "label": label,
        "role": role,
        "enabled": True,
        "match": match,
        "rules": list(rules),
    }
    if note:
        out["note"] = note
    return out


_RELIABLE_NOTE = (
    "The *_reliable flag is false when the comparison base is tiny or negative; "
    "such growth rates are kept but excluded here."
)
_OVERHEATED = _c(
    "overheated",
    "RSI 14 at or above 80 (overheated)",
    {"field": "rsi_14", "min": 80},
    role="risk",
)

BUILTIN_STRATEGIES: tuple[dict[str, Any], ...] = (
    {
        "key": "canslim",
        "name": "CANSLIM",
        "description": "O'Neil CANSLIM: the CANSLIM screener score plus its earnings, new-high, volume and RS legs.",
        "market": None,
        "definition": {
            "version": 1,
            "sort": {"field": "canslim_score", "order": "desc"},
            "conditions": [
                _c("score", "CANSLIM score >= 70", {"field": "canslim_score", "min": 70}),
                _c(
                    "c_eps",
                    "C: quarterly EPS growth >= 25% on a reliable base",
                    {"field": "eps_growth_qq", "min": 25},
                    {"field": "eps_growth_qq_reliable", "equals": True},
                    note=_RELIABLE_NOTE,
                ),
                _c(
                    "a_eps",
                    "A: year-over-year EPS growth >= 25% on a reliable base",
                    {"field": "eps_growth_yy", "min": 25},
                    {"field": "eps_growth_yy_reliable", "equals": True},
                    role="bonus",
                ),
                _c(
                    "sales",
                    "Quarterly sales growth >= 20% on a reliable base",
                    {"field": "sales_growth_qq", "min": 20},
                    {"field": "sales_growth_qq_reliable", "equals": True},
                    role="bonus",
                ),
                _c("n_high", "N: within 15% of the 52-week high", {"field": "week_52_high_distance", "max": 15}),
                _c(
                    "s_volume",
                    "S: 20/50-day volume ratio >= 1 or 10-day up/down volume >= 1",
                    {"field": "volume_ratio_20_50", "min": 1},
                    {"field": "se_up_down_volume_ratio_10d", "min": 1},
                    role="bonus",
                    match="any",
                ),
                _c("l_rs", "L: RS rating >= 80", {"field": "rs_rating", "min": 80}),
                _OVERHEATED,
            ],
        },
    },
    {
        "key": "minervini",
        "name": "Minervini Trend Template",
        "description": "Minervini's template: the screener's template pass plus MA alignment and 52-week position.",
        "market": None,
        "definition": {
            "version": 1,
            "sort": {"field": "minervini_score", "order": "desc"},
            "conditions": [
                _c(
                    "template",
                    "Passes the template (score >= 70, RS >= 70, stage 2)",
                    {"field": "passes_template", "equals": True},
                ),
                _c("ma", "Close > SMA50 > SMA150 > SMA200, 200-day rising", {"field": "ma_alignment", "equals": True}),
                _c("off_low", "At least 30% above the 52-week low", {"field": "week_52_low_distance", "min": 30}),
                _c("near_high", "Within 25% of the 52-week high", {"field": "week_52_high_distance", "max": 25}),
                _c("rs", "RS rating >= 80", {"field": "rs_rating", "min": 80}, role="bonus"),
                _c("vcp", "Volatility contraction pattern detected", {"field": "vcp_detected", "equals": True}, role="bonus"),
                _OVERHEATED,
            ],
        },
    },
    {
        "key": "momentum",
        "name": "Momentum",
        "description": "Relative and absolute momentum: high RS, a strong 3-month gain, above the 50-day.",
        "market": None,
        "definition": {
            "version": 1,
            "sort": {"field": "rs_rating", "order": "desc"},
            "conditions": [
                _c("rs", "RS rating >= 80", {"field": "rs_rating", "min": 80}),
                _c("perf_3m", "3-month gain >= 20%", {"field": "perf_3m", "min": 20}),
                _c("above_50", "Close above the 50-day SMA", {"field": "sma_50_distance", "min": 0}),
                _c("macd", "MACD histogram above zero", {"field": "macd_hist", "min": 0}, role="bonus"),
                _c("rsi_zone", "RSI 14 between 50 and 80", {"field": "rsi_14", "min": 50, "max": 80}, role="bonus"),
                _OVERHEATED,
                _c(
                    "extended",
                    "More than 25% above the 50-day SMA (extended)",
                    {"field": "sma_50_distance", "min": 25},
                    role="risk",
                ),
            ],
        },
    },
    {
        "key": "trend_following",
        "name": "Trend Following",
        "description": "Stacked, rising moving averages with a directional trend (ADX, +DI over -DI).",
        "market": None,
        "definition": {
            "version": 1,
            "sort": {"field": "adx_14", "order": "desc"},
            "conditions": [
                _c("stack", "Close > SMA20 > SMA50 > SMA200", {"field": "sma_stack_bullish", "equals": True}),
                _c("slope_50", "SMA50 rising over 20 sessions", {"field": "sma_50_slope_20d", "min": 0}),
                _c("slope_200", "SMA200 rising over 20 sessions", {"field": "sma_200_slope_20d", "min": 0}),
                _c("adx", "ADX 14 >= 20 (trending)", {"field": "adx_14", "min": 20}),
                _c("di", "+DI above -DI", {"field": "di_spread_14", "min": 0}),
                _c("power", "Power trend (close above a rising 21-day EMA)", {"field": "power_trend", "equals": True}, role="bonus"),
                _c("rs", "RS rating >= 70", {"field": "rs_rating", "min": 70}, role="bonus"),
                _OVERHEATED,
            ],
        },
    },
    {
        "key": "breakout",
        "name": "Breakout",
        "description": "Close above the prior 20- or 55-session high on above-average volume.",
        "market": None,
        "definition": {
            "version": 1,
            "sort": {"field": "volume_surge", "order": "desc"},
            "conditions": [
                _c(
                    "break",
                    "Close above the prior 55- or 20-session high",
                    {"field": "breakout_55d", "equals": True},
                    {"field": "breakout_20d", "equals": True},
                    match="any",
                ),
                _c("volume", "Volume >= 1.5x the 50-session average", {"field": "volume_surge", "min": 1.5}),
                _c("break_55", "55-session breakout (the longer base)", {"field": "breakout_55d", "equals": True}, role="bonus"),
                _c("near_high", "Within 10% of the 52-week high", {"field": "week_52_high_distance", "max": 10}, role="bonus"),
                _c("rs", "RS rating >= 70", {"field": "rs_rating", "min": 70}, role="bonus"),
                _c(
                    "volatile",
                    "ATR 14 at or above 6% of price (wide daily swings)",
                    {"field": "atr_14_pct", "min": 6},
                    role="risk",
                ),
                _OVERHEATED,
            ],
        },
    },
    {
        "key": "volume_surge",
        "name": "Volume Surge",
        "description": "A session on at least twice normal volume that closed up, with accumulation behind it.",
        "market": None,
        "definition": {
            "version": 1,
            "sort": {"field": "volume_surge", "order": "desc"},
            "conditions": [
                _c("surge", "Volume >= 2x the 50-session average", {"field": "volume_surge", "min": 2}),
                _c("up_day", "Closed up on the day", {"field": "price_change_1d", "min": 0.01}),
                _c("obv", "Net OBV over 20 sessions positive", {"field": "obv_net_volume_20d_pct", "min": 0}, role="bonus"),
                _c("ratio", "20/50-day volume ratio >= 1.2", {"field": "volume_ratio_20_50", "min": 1.2}, role="bonus"),
                _c(
                    "vwap",
                    "Close above the 20-session VWAP",
                    {"field": "vwap_20_distance", "min": 0},
                    role="bonus",
                    note="Daily-bar approximation of VWAP, not an intraday VWAP.",
                ),
                _c("spike", "One-day move of 10% or more", {"field": "price_change_1d", "min": 10}, role="risk"),
            ],
        },
    },
    {
        "key": "value",
        "name": "Value",
        "description": "Low price multiples with adequate profitability, checked against the long-term trend.",
        "market": None,
        "definition": {
            "version": 1,
            "sort": {"field": "pe_ratio", "order": "asc"},
            "conditions": [
                _c("pe", "P/E between 0 and 20", {"field": "pe_ratio", "min": 0, "max": 20}),
                _c("pb", "Price/book between 0 and 3", {"field": "price_to_book", "min": 0, "max": 3}),
                _c(
                    "roe",
                    "ROE >= 10%",
                    {"field": "roe", "min": 10},
                    note="ROE is in percentage points.",
                ),
                _c("de", "Debt/equity <= 1", {"field": "debt_to_equity", "max": 1}, role="bonus"),
                _c("pfcf", "Price/free cash flow between 0 and 20", {"field": "price_to_fcf", "min": 0, "max": 20}, role="bonus"),
                _c("trend", "Close above the 200-day SMA", {"field": "sma_200_distance", "min": 0}, role="bonus"),
                _c(
                    "falling",
                    "More than 20% below the 200-day SMA (possible value trap)",
                    {"field": "sma_200_distance", "max": -20},
                    role="risk",
                ),
            ],
        },
    },
    {
        "key": "growth",
        "name": "Growth",
        "description": "Fast quarterly EPS and sales growth on reliable bases, with margin and trend support.",
        "market": None,
        "definition": {
            "version": 1,
            "sort": {"field": "eps_growth_qq", "order": "desc"},
            "conditions": [
                _c(
                    "eps_qq",
                    "Quarterly EPS growth >= 25% on a reliable base",
                    {"field": "eps_growth_qq", "min": 25},
                    {"field": "eps_growth_qq_reliable", "equals": True},
                    note=_RELIABLE_NOTE,
                ),
                _c(
                    "sales_qq",
                    "Quarterly sales growth >= 15% on a reliable base",
                    {"field": "sales_growth_qq", "min": 15},
                    {"field": "sales_growth_qq_reliable", "equals": True},
                ),
                _c(
                    "eps_yy",
                    "Year-over-year EPS growth >= 25% on a reliable base",
                    {"field": "eps_growth_yy", "min": 25},
                    {"field": "eps_growth_yy_reliable", "equals": True},
                    role="bonus",
                ),
                _c("margin", "Gross margin >= 30%", {"field": "gross_margin", "min": 30}, role="bonus"),
                _c("rs", "RS rating >= 70", {"field": "rs_rating", "min": 70}, role="bonus"),
                _c("trend", "Close above the 50-day SMA", {"field": "sma_50_distance", "min": 0}, role="bonus"),
                _OVERHEATED,
            ],
        },
    },
    {
        "key": "preset_a_us_trend",
        "name": "Preset A: US trend",
        "description": "Liquid US leaders in leading groups, in a Minervini uptrend near the 52-week high.",
        "market": "US",
        "definition": {
            "version": 1,
            "sort": {"field": "rs_rating", "order": "desc"},
            "conditions": [
                _c("price", "Price >= US$10", {"field": "price", "min": 10}),
                _c(
                    "liquidity",
                    "20-day average traded value >= US$20M",
                    {"field": "traded_value_20d", "min": 20_000_000},
                ),
                _c("history", "At least 250 daily bars", {"field": "bar_count", "min": 250}),
                _c("rs", "RS rating >= 80", {"field": "rs_rating", "min": 80}),
                _c(
                    "group",
                    "Industry group ranked 76 or better (about the top 40%)",
                    {"field": "ibd_group_rank", "max": 76},
                    note="A fixed rank: 40% of the 191 US groups ranked in December 2026.",
                ),
                _c("ma", "Close > SMA50 > SMA150 > SMA200, 200-day rising", {"field": "ma_alignment", "equals": True}),
                _c("near_high", "Within 25% of the 52-week high", {"field": "week_52_high_distance", "max": 25}),
                _c(
                    "volume",
                    "20/50-day volume ratio >= 1 or 10-day up/down volume above 1",
                    {"field": "volume_ratio_20_50", "min": 1},
                    {"field": "se_up_down_volume_ratio_10d", "min": 1.0001},
                    match="any",
                ),
                _c(
                    "eps",
                    "CANSLIM C: quarterly EPS growth >= 25% on a reliable base",
                    {"field": "eps_growth_qq", "min": 25},
                    {"field": "eps_growth_qq_reliable", "equals": True},
                    role="bonus",
                    note=_RELIABLE_NOTE,
                ),
            ],
        },
    },
    {
        "key": "preset_b_tw_trend",
        "name": "Preset B: TW trend",
        "description": "Liquid Taiwan leaders in an uptrend or a 55-day breakout, without trading restrictions.",
        "market": "TW",
        "definition": {
            "version": 1,
            "sort": {"field": "rs_rating", "order": "desc"},
            "conditions": [
                _c(
                    "liquidity",
                    "20-day average traded value >= NT$50M",
                    {"field": "traded_value_20d", "min": 50_000_000},
                ),
                _c("history", "At least 250 daily bars", {"field": "bar_count", "min": 250}),
                _c(
                    "unrestricted",
                    "Not under disposition, full delivery, periodic call or suspension",
                    {"field": "tw_trading_restricted", "equals": False},
                    note=(
                        "Checked against the TWSE and TPEx lists when the strategy runs, "
                        "including dispositions announced for the next session."
                    ),
                ),
                _c("rs", "RS rating >= 75", {"field": "rs_rating", "min": 75}),
                _c(
                    "trend",
                    "Close > SMA20 > SMA50 > SMA200, or a 55-session breakout",
                    {"field": "sma_stack_bullish", "equals": True},
                    {"field": "breakout_55d", "equals": True},
                    match="any",
                ),
                _c(
                    "volume",
                    "20/50-day volume ratio >= 1.2 or MACD histogram above zero",
                    {"field": "volume_ratio_20_50", "min": 1.2},
                    {"field": "macd_hist", "min": 0.0001},
                    match="any",
                ),
                _OVERHEATED,
            ],
        },
    },
)

BUILTIN_BY_KEY: dict[str, dict[str, Any]] = {item["key"]: item for item in BUILTIN_STRATEGIES}
