"""Daily-bar indicator pack, checked against independent loop implementations."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from app.analysis.technical_indicators import compute_technical_indicators
from app.domain.scanning.filter_capabilities import BOOLEAN_FIELDS, RANGE_FIELDS
from app.domain.scanning.technical_row_fields import (
    TECHNICAL_BOOLEAN_FIELDS,
    TECHNICAL_FILTER_FIELDS,
    TECHNICAL_RANGE_FIELDS,
    TECHNICAL_ROW_FIELDS,
)
from app.infra.query import feature_store_query, scan_result_query
from app.scanners.base_screener import StockData
from app.scanners.scan_result_assembler import ScanResultAssembler, ScanResultAssemblyRequest


def _frame(n: int = 300, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, n)))
    high = close * (1 + rng.uniform(0, 0.02, n))
    low = close * (1 - rng.uniform(0, 0.02, n))
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    index = pd.bdate_range("2025-06-02", periods=n)
    return pd.DataFrame({"Open": close, "High": high, "Low": low, "Close": close, "Volume": volume}, index=index)


def _wilder_loop(values: list[float], period: int) -> float:
    """Wilder smoothing as an explicit recurrence seeded with the first value."""
    avg = values[0]
    for value in values[1:]:
        avg = avg + (value - avg) / period
    return avg


def test_moving_average_distances_and_slopes():
    df = _frame()
    out = compute_technical_indicators(df)
    close = df["Close"]
    price = close.iloc[-1]

    for window in (5, 10, 20, 50, 100, 200):
        sma = close.iloc[-window:].mean()
        assert out[f"sma_{window}_distance"] == pytest.approx((price - sma) / sma * 100, abs=0.01)
    sma50_now = close.iloc[-50:].mean()
    sma50_then = close.iloc[-70:-20].mean()
    assert out["sma_50_slope_20d"] == pytest.approx((sma50_now - sma50_then) / sma50_then * 100, abs=0.01)


def test_rsi_matches_a_wilder_loop():
    df = _frame()
    out = compute_technical_indicators(df)
    change = df["Close"].diff().dropna().tolist()
    gains = [max(c, 0.0) for c in change]
    losses = [max(-c, 0.0) for c in change]
    avg_gain, avg_loss = _wilder_loop(gains, 14), _wilder_loop(losses, 14)
    expected = 100 - 100 / (1 + avg_gain / avg_loss)

    assert out["rsi_14"] == pytest.approx(expected, abs=0.01)
    assert 0 <= out["rsi_14"] <= 100


def test_rsi_of_a_series_that_only_rises_is_100():
    df = _frame()
    df["Close"] = np.linspace(10, 50, len(df))
    df["High"], df["Low"] = df["Close"] * 1.01, df["Close"] * 0.99

    assert compute_technical_indicators(df)["rsi_14"] == 100.0


def test_macd_matches_ema_definitions():
    df = _frame()
    out = compute_technical_indicators(df)
    close = df["Close"]
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    signal = macd.ewm(span=9, adjust=False).mean()

    assert out["macd"] == pytest.approx(macd.iloc[-1], abs=1e-4)
    assert out["macd_signal"] == pytest.approx(signal.iloc[-1], abs=1e-4)
    assert out["macd_hist"] == pytest.approx(macd.iloc[-1] - signal.iloc[-1], abs=1e-4)
    assert out["macd_hist_pct"] == pytest.approx(out["macd_hist"] / close.iloc[-1] * 100, abs=1e-2)


def test_bollinger_atr_adx_obv_vwap_and_volume_ratio():
    df = _frame()
    out = compute_technical_indicators(df)
    close, high, low, volume = df["Close"], df["High"], df["Low"], df["Volume"]
    price = close.iloc[-1]

    window = close.iloc[-20:]
    mid, sigma = window.mean(), window.std(ddof=0)
    assert out["bb_percent_b"] == pytest.approx((price - (mid - 2 * sigma)) / (4 * sigma), abs=1e-3)
    assert out["bb_width_pct"] == pytest.approx(4 * sigma / mid * 100, abs=0.01)

    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    atr = _wilder_loop(tr.iloc[1:].tolist(), 14)
    assert out["atr_14_pct"] == pytest.approx(atr / price * 100, abs=0.01)

    assert 0 <= out["adx_14"] <= 100
    assert out["plus_di_14"] >= 0 and out["minus_di_14"] >= 0

    sign = np.sign(close.diff()).iloc[-20:]
    expected_obv = (sign * volume.iloc[-20:]).sum() / volume.iloc[-20:].sum() * 100
    assert out["obv_net_volume_20d_pct"] == pytest.approx(expected_obv, abs=0.01)

    typical = ((high + low + close) / 3).iloc[-20:]
    vwap = (typical * volume.iloc[-20:]).sum() / volume.iloc[-20:].sum()
    assert out["vwap_20_distance"] == pytest.approx((price - vwap) / vwap * 100, abs=0.01)

    assert out["volume_ratio_20_50"] == pytest.approx(volume.iloc[-20:].mean() / volume.iloc[-50:].mean(), abs=0.01)
    assert out["indicator_as_of"] == str(df.index[-1].date())


def test_adx_reads_high_in_a_steady_trend():
    df = _frame()
    df["Close"] = np.linspace(10, 60, len(df))
    df["High"], df["Low"] = df["Close"] * 1.005, df["Close"] * 0.995
    out = compute_technical_indicators(df)

    assert out["adx_14"] > 50
    assert out["plus_di_14"] > out["minus_di_14"]


def test_breakouts_compare_with_the_prior_highs_only():
    df = _frame(120)
    df.loc[df.index[-1], ["Close", "High"]] = df["High"].iloc[:-1].max() * 1.05
    assert compute_technical_indicators(df)["breakout_55d"] is True

    df.loc[df.index[-1], ["Close", "High"]] = df["High"].iloc[-21:-1].max() * 0.99
    out = compute_technical_indicators(df)
    assert out["breakout_20d"] is False
    assert out["breakout_55d"] is False


def test_stack_spread_traded_value_and_bar_count():
    df = _frame()
    out = compute_technical_indicators(df)
    close, volume = df["Close"], df["Volume"]
    price = close.iloc[-1]
    sma = {w: close.iloc[-w:].mean() for w in (20, 50, 200)}

    assert out["sma_stack_bullish"] is bool(price > sma[20] > sma[50] > sma[200])
    assert out["di_spread_14"] == pytest.approx(out["plus_di_14"] - out["minus_di_14"], abs=0.011)
    assert out["traded_value_20d"] == pytest.approx((close * volume).iloc[-20:].mean(), rel=1e-9, abs=1)
    assert out["bar_count"] == 300


def test_sma_stack_is_true_in_a_steady_uptrend_and_false_in_a_downtrend():
    n = 260
    rising = np.linspace(50, 150, n)
    index = pd.bdate_range("2025-01-02", periods=n)

    def frame(close):
        return pd.DataFrame(
            {"High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": np.full(n, 1e6)},
            index=index,
        )

    assert compute_technical_indicators(frame(rising))["sma_stack_bullish"] is True
    assert compute_technical_indicators(frame(rising[::-1].copy()))["sma_stack_bullish"] is False
    assert "sma_stack_bullish" not in compute_technical_indicators(frame(rising)[-199:])


def test_short_history_omits_what_its_windows_need():
    out = compute_technical_indicators(_frame(60))

    assert "sma_50_distance" in out
    assert "sma_100_distance" not in out
    assert "sma_200_distance" not in out
    assert "sma_50_slope_20d" not in out  # needs 50 + 20 bars
    assert "breakout_55d" in out
    assert "sma_stack_bullish" not in out
    assert out["bar_count"] == 60


def test_macd_needs_its_settling_history():
    assert "macd" not in compute_technical_indicators(_frame(60))
    assert "macd" in compute_technical_indicators(_frame(61))


@pytest.mark.parametrize("frame", [None, pd.DataFrame(), pd.DataFrame({"Close": [1.0, 2.0]})])
def test_unusable_frames_give_no_indicators(frame):
    assert compute_technical_indicators(frame) == {}


def test_values_are_finite_and_known_fields_only():
    out = compute_technical_indicators(_frame())

    assert set(out) <= set(TECHNICAL_ROW_FIELDS)
    assert set(out) == set(TECHNICAL_ROW_FIELDS)  # 300 bars cover every window
    for key, value in out.items():
        if isinstance(value, float):
            assert math.isfinite(value), key


def test_assembled_rows_carry_the_pack_without_overwriting_screener_fields():
    df = _frame()
    stock_data = StockData(symbol="AAA", price_data=df, benchmark_data=None, fundamentals={})
    result = ScanResultAssembler(opportunity_projector=lambda *_: {}).assemble(
        ScanResultAssemblyRequest(
            symbol="AAA",
            stock_data=stock_data,
            screener_results={},
            composite_score=50.0,
            overall_rating="Pass",
            composite_method="weighted_average",
            applicable_screeners=(),
            unavailable_screeners=(),
            history_bars=len(df),
            scan_mode="full",
            data_status="complete",
            is_scannable=True,
            field_completeness_score=90,
        )
    )

    assert result["rsi_14"] == compute_technical_indicators(df)["rsi_14"]
    assert result["indicator_as_of"] == str(df.index[-1].date())


def test_the_indicators_are_public_filters_in_both_adapters():
    assert set(TECHNICAL_RANGE_FIELDS) <= RANGE_FIELDS
    assert set(TECHNICAL_BOOLEAN_FIELDS) <= BOOLEAN_FIELDS
    for adapter in (feature_store_query, scan_result_query):
        assert set(TECHNICAL_FILTER_FIELDS) <= adapter.supported_filter_fields()
