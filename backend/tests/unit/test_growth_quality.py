"""Growth-quality codes, and the fundamental fields they and the ratios add to scan rows."""

from __future__ import annotations

from datetime import date

import pandas as pd

from app.domain.scanning.filter_capabilities import BOOLEAN_FIELDS, RANGE_FIELDS
from app.domain.scanning.fundamental_row_fields import (
    GROWTH_RELIABILITY_FIELDS,
    PROMOTED_RATIO_FIELDS,
)
from app.infra.db.models.feature_store import StockFeatureDaily
from app.infra.db.repositories.feature_store_repo import _map_feature_to_scan_result
from app.infra.query import feature_store_query, scan_result_query
from app.scanners.base_screener import StockData
from app.scanners.data_preparation import _quarterly_growth
from app.scanners.scan_result_assembler import ScanResultAssembler, ScanResultAssemblyRequest
from app.schemas.scanning import ScanResultItem
from app.services.growth_cadence_service import (
    QUALITY_LOW_BASE,
    QUALITY_NEGATIVE_BASE,
    QUALITY_OK,
    compute_cadence_aware_growth,
)
from app.services.official_fundamentals_overlay import GROWTH_FIELDS

_QUARTERS = [
    pd.Timestamp("2026-09-30"),
    pd.Timestamp("2026-06-30"),
    pd.Timestamp("2026-03-31"),
    pd.Timestamp("2025-12-31"),
    pd.Timestamp("2025-09-30"),
]


def _income(eps: list[float], revenue: list[float], columns=_QUARTERS) -> pd.DataFrame:
    data = {col: [eps[i], revenue[i]] for i, col in enumerate(columns)}
    return pd.DataFrame(data, index=["Diluted EPS", "Total Revenue"])


def test_normal_quarters_are_ok():
    result = compute_cadence_aware_growth(
        _income([1.2, 1.0, 0.9, 0.8, 0.9], [120, 110, 108, 100, 95]), market="US"
    )

    assert result["growth_quality"] == {
        "eps_growth_qq": QUALITY_OK,
        "sales_growth_qq": QUALITY_OK,
        "eps_growth_yy": QUALITY_OK,
        "sales_growth_yy": QUALITY_OK,
    }


def test_a_sliver_of_a_base_quarter_is_low_base_and_keeps_its_value():
    # 3306.TWO-like: a TWD 0.06 quarter followed by a normal one.
    result = compute_cadence_aware_growth(
        _income([2.0, 0.06, 1.8, 1.9, 1.7], [100, 90, 95, 98, 90]), market="TW"
    )

    assert result["eps_growth_qq"] == 3233.33
    assert result["growth_quality"]["eps_growth_qq"] == QUALITY_LOW_BASE
    assert result["growth_quality"]["eps_growth_yy"] == QUALITY_OK
    assert result["growth_quality"]["sales_growth_qq"] == QUALITY_OK


def test_the_market_eps_floor_applies_even_when_every_quarter_is_small():
    # Four TWD 0.08 quarters: within 10% of each other, but under the TW floor.
    result = compute_cadence_aware_growth(
        _income([0.09, 0.08, 0.08, 0.08, 0.08], [100, 99, 98, 97, 96]), market="TW"
    )

    assert result["eps_growth_qq"] == 12.5
    assert result["growth_quality"]["eps_growth_qq"] == QUALITY_LOW_BASE
    # The same EPS in a market without a floor reads as ok.
    other = compute_cadence_aware_growth(
        _income([0.09, 0.08, 0.08, 0.08, 0.08], [100, 99, 98, 97, 96]), market="DE"
    )
    assert other["growth_quality"]["eps_growth_qq"] == QUALITY_OK


def test_a_loss_in_the_base_period_is_negative_base():
    result = compute_cadence_aware_growth(
        _income([0.3, -0.5, 0.4, 0.5, -0.2], [100, 90, 95, 98, 90]), market="US"
    )

    assert result["eps_growth_qq"] == 160.0
    assert result["growth_quality"]["eps_growth_qq"] == QUALITY_NEGATIVE_BASE
    assert result["growth_quality"]["eps_growth_yy"] == QUALITY_NEGATIVE_BASE


def test_sales_from_a_near_zero_base_are_low_base():
    # 5455.TWO-like: revenue jumped from almost nothing.
    result = compute_cadence_aware_growth(
        _income([1.0, 0.9, 0.95, 0.9, 0.8], [2120, 1, 50, 60, 70]), market="TW"
    )

    assert result["sales_growth_qq"] == 211900.0
    assert result["growth_quality"]["sales_growth_qq"] == QUALITY_LOW_BASE


def test_without_four_quarters_the_recent_quarter_is_the_scale():
    columns = _QUARTERS[:2]
    ok = compute_cadence_aware_growth(_income([1.2, 1.0], [10, 9], columns), market="US")
    low = compute_cadence_aware_growth(_income([1.2, 0.06], [10, 9], columns), market="US")

    assert ok["growth_quality"]["eps_growth_qq"] == QUALITY_OK
    assert low["growth_quality"]["eps_growth_qq"] == QUALITY_LOW_BASE


def test_missing_growth_has_no_quality_code():
    result = compute_cadence_aware_growth(None, market="US")
    assert result["growth_quality"] is None

    # A base under the provider's absolute floor yields no growth, so no code.
    tiny = compute_cadence_aware_growth(
        _income([1.0, 0.04, 0.9, 0.8, 0.7], [10, 9, 9, 9, 9]), market="US"
    )
    assert tiny["eps_growth_qq"] is None
    assert tiny["growth_quality"]["eps_growth_qq"] is None


def test_comparable_period_markets_mirror_the_yoy_code_on_qq():
    columns = [pd.Timestamp("2026-06-30"), pd.Timestamp("2025-12-31"), pd.Timestamp("2025-06-30")]
    result = compute_cadence_aware_growth(_income([1.2, 1.0, -0.3], [12, 11, 10], columns), market="HK")

    assert result["growth_quality"]["eps_growth_qq"] == QUALITY_NEGATIVE_BASE
    assert result["growth_quality"]["eps_growth_yy"] == QUALITY_NEGATIVE_BASE


def test_derived_growth_overlays_carry_the_quality_codes():
    assert "growth_quality" in GROWTH_FIELDS
    assert _quarterly_growth({"growth_quality": {"eps_growth_qq": "ok"}})["growth_quality"] == {
        "eps_growth_qq": "ok"
    }


def _assemble(fundamentals: dict, quarterly_growth: dict) -> dict:
    prices = pd.DataFrame(
        {"Close": [600.0], "Volume": [1_000_000]},
        index=pd.date_range("2026-12-21", periods=1),
    )
    stock_data = StockData(
        symbol="2330.TW",
        price_data=prices,
        benchmark_data=None,
        fundamentals=fundamentals,
        quarterly_growth=quarterly_growth,
    )
    return ScanResultAssembler(opportunity_projector=lambda *_: {}).assemble(
        ScanResultAssemblyRequest(
            symbol="2330.TW",
            stock_data=stock_data,
            screener_results={},
            composite_score=50.0,
            overall_rating="Pass",
            composite_method="weighted_average",
            applicable_screeners=(),
            unavailable_screeners=(),
            history_bars=260,
            scan_mode="full",
            data_status="complete",
            is_scannable=True,
            field_completeness_score=90,
        )
    )


def test_assembled_rows_carry_ratios_sources_and_reliability():
    result = _assemble(
        fundamentals={
            "roe": 30.2,
            "pe_ratio": 22.5,
            "debt_to_equity": float("nan"),
            "field_provenance": {"roe": "yfinance", "pe_ratio": "twse_openapi", "eps_growth_qq": "finmind"},
        },
        quarterly_growth={
            "eps_growth_qq": 3233.33,
            "sales_growth_qq": 12.0,
            "eps_growth_yy": None,
            "growth_quality": {
                "eps_growth_qq": QUALITY_LOW_BASE,
                "sales_growth_qq": QUALITY_OK,
                "eps_growth_yy": QUALITY_OK,
            },
        },
    )

    assert result["roe"] == 30.2
    assert result["pe_ratio"] == 22.5
    assert "debt_to_equity" not in result  # NaN is no value
    assert result["eps_growth_qq"] == 3233.33  # the value is never capped
    assert result["eps_growth_qq_reliable"] is False
    assert result["sales_growth_qq_reliable"] is True
    assert "eps_growth_yy_reliable" not in result  # no growth value, no flag
    assert result["growth_quality"] == {"eps_growth_qq": QUALITY_LOW_BASE, "sales_growth_qq": QUALITY_OK}
    assert result["fundamental_sources"] == {
        "roe": "yfinance",
        "pe_ratio": "twse_openapi",
        "eps_growth_qq": "finmind",
    }


def test_rows_without_quality_codes_have_no_flags():
    result = _assemble(fundamentals={}, quarterly_growth={"eps_growth_qq": 20.0})

    assert not any(field in result for field in GROWTH_RELIABILITY_FIELDS)
    assert "fundamental_sources" not in result


def test_feature_rows_expose_the_fields_through_the_api_schema():
    row = StockFeatureDaily(
        run_id=1,
        symbol="2330.TW",
        as_of_date=date(2026, 12, 22),
        composite_score=42.0,
        overall_rating=2,
        passes_count=0,
        details_json={
            "rating": "Pass",
            "current_price": 600.0,
            "roe": 30.2,
            "eps_growth_qq": 8.0,
            "eps_growth_qq_reliable": True,
            "growth_quality": {"eps_growth_qq": "ok"},
            "fundamental_sources": {"roe": "yfinance"},
        },
    )

    item = ScanResultItem.from_domain(
        _map_feature_to_scan_result(row, joined={"market": "TW"}, include_sparklines=False)
    )

    assert item.roe == 30.2
    assert item.eps_growth_qq_reliable is True
    assert item.growth_quality == {"eps_growth_qq": "ok"}
    assert item.fundamental_sources == {"roe": "yfinance"}
    assert item.pe_ratio is None


def test_the_new_fields_are_public_filters_in_both_adapters():
    assert set(PROMOTED_RATIO_FIELDS) <= RANGE_FIELDS
    assert set(GROWTH_RELIABILITY_FIELDS) <= BOOLEAN_FIELDS
    for adapter in (feature_store_query, scan_result_query):
        assert set(PROMOTED_RATIO_FIELDS + GROWTH_RELIABILITY_FIELDS) <= adapter.supported_filter_fields()


def test_migration_adds_and_drops_the_growth_quality_column():
    import importlib.util
    from pathlib import Path

    import sqlalchemy as sa
    from alembic.operations import Operations
    from alembic.runtime.migration import MigrationContext

    path = (Path(__file__).resolve().parents[2] / "alembic" / "versions"
            / "20261222_0097_growth_quality.py")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(sa.text("CREATE TABLE stock_fundamentals (id INTEGER PRIMARY KEY, symbol TEXT)"))
        module.op = Operations(MigrationContext.configure(connection))
        module.upgrade()
        after_upgrade = {c["name"] for c in sa.inspect(connection).get_columns("stock_fundamentals")}
        module.downgrade()
        after_downgrade = {c["name"] for c in sa.inspect(connection).get_columns("stock_fundamentals")}

    assert (module.revision, module.down_revision) == ("20261222_0097", "20261222_0096")
    assert "growth_quality" in after_upgrade
    assert "growth_quality" not in after_downgrade
