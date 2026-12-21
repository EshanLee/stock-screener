from __future__ import annotations

import importlib.util
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.models.stock import StockFundamental
from app.models.stock_universe import StockUniverse
from app.models.tw_official_fundamentals import (
    TwOfficialMonthlyRevenue,
    TwOfficialQuarterlyFinancial,
    TwOfficialValuation,
)
from app.services import official_fundamentals_overlay as overlay
from app.services import tw_official_fundamentals_service as svc
from app.services.tw_official_openapi_client import (
    SOURCE_TPEX,
    SOURCE_TWSE,
    OfficialApiError,
    OfficialFetchResult,
    parse_roc_date,
)

FETCHED = datetime(2026, 12, 22, 9, 0, tzinfo=timezone.utc)
TODAY = date(2026, 12, 22)
MIGRATION = (
    Path(__file__).resolve().parents[2]
    / "alembic" / "versions" / "20261222_0094_tw_official_fundamentals.py"
)

TWSE = {
    "/exchangeReport/BWIBBU_ALL": [
        {"Date": "1151218", "Code": "2330", "PEratio": "21.63", "DividendYield": "1.04", "PBratio": "7.87"},
        {"Date": "1151218", "Code": "1101", "PEratio": "", "DividendYield": "0.00", "PBratio": "0.00"},
        {"Date": "1151218", "Code": "9999", "PEratio": "5", "DividendYield": "1", "PBratio": "1"},
    ],
    "/opendata/t187ap05_L": [
        {"出表日期": "1151217", "資料年月": "11511", "公司代號": "2330",
         "營業收入-當月營收": "561906541", "營業收入-上月營收": "586890319",
         "營業收入-去年當月營收": "343613802", "營業收入-上月比較增減(%)": "-4.25",
         "營業收入-去年同月增減(%)": "63.52", "累計營業收入-當月累計營收": "5047523834",
         "累計營業收入-去年累計營收": "3474050704", "累計營業收入-前期比較增減(%)": "45.29",
         "備註": "-"},
    ],
    "/opendata/t187ap14_L": [
        {"出表日期": "1151221", "年度": "115", "季別": "3", "公司代號": "2330",
         "基本每股盈餘(元)": "78.75", "營業收入": "3898726974.00", "營業利益": "2302013957.00",
         "營業外收入及支出": "159254586.00", "稅後淨利": "2042923054.00"},
        {"出表日期": "1151221", "年度": "115", "季別": "3", "公司代號": "1101",
         "基本每股盈餘(元)": "-0.12", "營業收入": "100.00", "營業利益": "-5.00",
         "營業外收入及支出": "1.00", "稅後淨利": "-4.00"},
    ],
    "/opendata/t187ap06_L_ci": [
        {"出表日期": "1151221", "年度": "115", "季別": "3", "公司代號": "2330",
         "營業收入": "3898726974.00", "營業毛利（毛損）淨額": "2603984766.00",
         "淨利（淨損）歸屬於母公司業主": "2042106112.00"},
    ],
}
TPEX = {
    "/tpex_mainboard_peratio_analysis": [
        {"Date": "1151221", "SecuritiesCompanyCode": "6488", "PriceEarningRatio": "32.04",
         "DividendPerShare": "7.70000000", "YieldRatio": "1.35", "PriceBookRatio": "2.06"},
    ],
    "/mopsfin_t187ap05_O": [],
    "/mopsfin_t187ap14_O": [
        {"Date": "1151221", "Year": "115", "季別": "3", "SecuritiesCompanyCode": "6488",
         "基本每股盈餘": "15.00", "營業收入": "44069861.00", "營業利益": "4351759.00",
         "營業外收入及支出": "4269884.00", "稅後淨利": "7179871.00"},
    ],
    "/mopsfin_t187ap06_O_ci": [
        {"Date": "1151221", "Year": "115", "Season": "3", "SecuritiesCompanyCode": "6488",
         "營業毛利（毛損）淨額": "9024360.00", "淨利（淨損）歸屬於母公司業主": "7176259.00"},
    ],
}


class FakeClient:
    def __init__(self, fail_paths=()):
        self.fail_paths = set(fail_paths)

    def fetch(self, source, path, date_field="Date"):
        if path in self.fail_paths:
            raise OfficialApiError(f"{path} 503")
        rows = (TWSE if source == SOURCE_TWSE else TPEX)[path]
        return OfficialFetchResult(
            source=source, path=path, url=path, fetched_at=FETCHED, rows=rows,
            data_dates=frozenset(d for r in rows if (d := parse_roc_date(r.get(date_field)))),
        )


TABLES = [StockUniverse.__table__, StockFundamental.__table__, TwOfficialValuation.__table__,
          TwOfficialMonthlyRevenue.__table__, TwOfficialQuarterlyFinancial.__table__]


@pytest.fixture
def factory():
    engine = sa.create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine, tables=TABLES)
    factory = sessionmaker(bind=engine)
    db = factory()
    for symbol in ("2330.TW", "1101.TW", "6488.TWO"):
        db.add(StockUniverse(symbol=symbol, market="TW", exchange="XTAI", is_active=True,
                             currency="TWD", timezone="Asia/Taipei"))
    db.add(StockFundamental(symbol="2330.TW", pe_ratio=20.5, price_to_book=7.4,
                            dividend_yield=1.2, roe=0.3,
                            field_provenance={"pe_ratio": "yfinance", "roe": "yfinance"}))
    db.commit()
    db.close()
    return factory


def test_parsers():
    assert svc.parse_revenue_month("11511") == date(2026, 11, 1)
    assert svc.parse_revenue_month("9912") == date(2010, 12, 1)
    assert svc.parse_revenue_month("11513") is None
    assert svc.parse_revenue_month("") is None
    assert svc._thousands("1,234.5") == 1_234_500
    assert svc._thousands("-") is None


def test_refresh_imports_datasets_and_applies_valuations(factory):
    service = svc.TwOfficialFundamentalsService(FakeClient())
    db = factory()
    result, changed = service.refresh(db, SOURCE_TWSE)
    assert result.summary() == {
        "source": SOURCE_TWSE, "valuations": 2, "valuation_date": "2026-12-18",
        "revenues": 1, "revenue_month": "2026-11", "quarterly": 2, "quarter": "2026-Q3",
        "errors": {},
    }
    assert changed == ["2330.TW"]
    loss = db.get(TwOfficialValuation, ("1101.TW", date(2026, 12, 18)))
    assert (loss.pe_ratio, loss.pb_ratio, loss.dividend_yield) == (None, None, 0.0)
    revenue = db.get(TwOfficialMonthlyRevenue, ("2330.TW", date(2026, 11, 1)))
    assert (revenue.revenue, revenue.yoy_pct, revenue.note) == (561_906_541_000, 63.52, None)
    q3 = db.get(TwOfficialQuarterlyFinancial, ("2330.TW", 2026, 3, "ytd"))
    assert (q3.eps_basic, q3.gross_profit, q3.net_income_parent, q3.published_date) == (
        78.75, 2_603_984_766_000, 2_042_106_112_000, date(2026, 12, 21))
    q3_loss = db.get(TwOfficialQuarterlyFinancial, ("1101.TW", 2026, 3, "ytd"))
    assert (q3_loss.eps_basic, q3_loss.operating_income, q3_loss.gross_profit) == (-0.12, -5_000, None)

    stored = db.query(StockFundamental).one()
    assert (stored.pe_ratio, stored.price_to_book, stored.dividend_yield, stored.roe) == (21.63, 7.87, 1.04, 0.3)
    assert stored.field_provenance == {
        "pe_ratio": SOURCE_TWSE, "price_to_book": SOURCE_TWSE,
        "dividend_yield": SOURCE_TWSE, "roe": "yfinance",
    }
    # A rerun upserts the same rows and changes nothing further.
    assert service.refresh(db, SOURCE_TWSE)[1] == []
    assert db.query(TwOfficialValuation).count() == 2


def test_tpex_field_names(factory):
    db = factory()
    result, _ = svc.TwOfficialFundamentalsService(FakeClient()).refresh(db, SOURCE_TPEX)
    assert (result.valuations, result.revenues, result.quarterly) == (1, 0, 1)
    valuation = db.get(TwOfficialValuation, ("6488.TWO", date(2026, 12, 21)))
    assert (valuation.pe_ratio, valuation.dividend_per_share) == (32.04, 7.7)
    q3 = db.get(TwOfficialQuarterlyFinancial, ("6488.TWO", 2026, 3, "ytd"))
    assert (q3.eps_basic, q3.gross_profit, q3.revenue) == (15.0, 9_024_360_000, 44_069_861_000)


def test_failed_dataset_is_reported_and_others_still_import(factory):
    db = factory()
    service = svc.TwOfficialFundamentalsService(FakeClient(fail_paths={"/opendata/t187ap05_L"}))
    result, changed = service.refresh(db, SOURCE_TWSE)
    assert set(result.errors) == {"revenue"}
    assert (result.valuations, result.revenues, result.quarterly) == (2, 0, 2)
    assert changed == ["2330.TW"]


def test_task_invalidates_changed_payloads_and_fails_on_fetch_errors(factory, monkeypatch):
    from app.tasks import tw_official_tasks as tasks

    invalidated = []

    class Cache:
        def invalidate_symbols(self, symbols, market=None):
            invalidated.append((tuple(symbols), market))

    monkeypatch.setattr(tasks, "SessionLocal", factory)
    monkeypatch.setattr(tasks, "get_fundamentals_cache", lambda: Cache())
    run = tasks.refresh_tw_official_fundamentals.__wrapped__.__wrapped__

    monkeypatch.setattr(tasks, "get_tw_official_openapi_client", lambda: FakeClient())
    result = run(None, market="TW")
    assert result["valuations_changed"] == 1
    assert invalidated == [(("2330.TW",), "TW")]

    monkeypatch.setattr(tasks, "get_tw_official_openapi_client",
                        lambda: FakeClient(fail_paths={"/mopsfin_t187ap14_O"}))
    with pytest.raises(OfficialApiError, match="quarterly"):
        run(None, market="TW")
    with pytest.raises(ValueError):
        run(None, market="US")


def _valuation(day, pe=21.63):
    return TwOfficialValuation(symbol="2330.TW", date=day, source=SOURCE_TWSE, pe_ratio=pe,
                               pb_ratio=7.87, dividend_yield=1.04, fetched_at=FETCHED)


def test_latest_valuation_ignores_rows_past_the_age_limit(factory):
    db = factory()
    db.add_all([_valuation(TODAY - timedelta(days=3), pe=21.0),
                _valuation(TODAY - timedelta(days=1), pe=22.0),
                TwOfficialValuation(symbol="1101.TW", date=TODAY - timedelta(days=11),
                                    source=SOURCE_TWSE, pe_ratio=9.0, fetched_at=FETCHED)])
    db.commit()
    latest = overlay.latest_official_valuations(db, ["2330.TW", "1101.TW"], today=TODAY)
    assert set(latest) == {"2330.TW"} and latest["2330.TW"].pe_ratio == 22.0


def test_provider_write_keeps_official_valuation(factory, monkeypatch):
    from app.services.fundamentals_cache_service import FundamentalsCacheService

    db = factory()
    db.add(_valuation(datetime.now(timezone.utc).date()))
    db.commit()
    service = FundamentalsCacheService(redis_client=None, session_factory=factory)
    yahoo = {"pe_ratio": 19.0, "price_to_book": 7.0, "dividend_yield": 1.5, "roe": 0.31,
             "market": "TW", "currency": "TWD"}

    assert service.store("2330.TW", dict(yahoo), data_source="yfinance", market="TW")
    check = factory()
    stored = check.query(StockFundamental).filter_by(symbol="2330.TW").one()
    assert (stored.pe_ratio, stored.price_to_book, stored.dividend_yield, stored.roe) == (21.63, 7.87, 1.04, 0.31)
    assert stored.field_provenance["pe_ratio"] == SOURCE_TWSE

    assert service.store_batch({"2330.TW": {**yahoo, "pe_ratio": 18.0}}, data_source="bundle_import",
                               market_by_symbol={"2330.TW": "TW"}) == ["2330.TW"]
    check = factory()
    assert check.query(StockFundamental).filter_by(symbol="2330.TW").one().pe_ratio == 21.63

    # Other markets are left as fetched.
    prepared, _ = service._prepare_for_storage("AAPL", {"pe_ratio": 30.0}, "US")
    assert prepared["pe_ratio"] == 30.0 and overlay.OFFICIAL_SOURCES_KEY not in prepared


def test_lookup_error_stores_provider_values():
    class Broken:
        def query(self, *args):
            raise sa.exc.OperationalError("select", {}, Exception("down"))

        def close(self):
            pass

    assert overlay.load_official_valuations(Broken, ["2330.TW"]) == {}


def test_migration_matches_models_and_downgrades():
    engine = sa.create_engine("sqlite://")
    metadata = sa.MetaData()
    for model in (TwOfficialValuation, TwOfficialMonthlyRevenue, TwOfficialQuarterlyFinancial):
        model.__table__.to_metadata(metadata)
    spec = importlib.util.spec_from_file_location(MIGRATION.stem, MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with engine.begin() as connection:
        module.op = Operations(MigrationContext.configure(connection))
        module.upgrade()
        diff = compare_metadata(MigrationContext.configure(connection), metadata)
        module.downgrade()
        tables = set(sa.inspect(connection).get_table_names())
    assert (module.revision, module.down_revision) == ("20261222_0094", "20261221_0093")
    assert diff == []
    assert not tables & {"tw_official_valuations", "tw_official_monthly_revenues",
                         "tw_official_quarterly_financials"}


def test_beat_schedules_fundamentals_after_each_reconciliation():
    from app.celery_app import _build_cache_warmup_beat_schedule, celery_app

    schedule = _build_cache_warmup_beat_schedule(["TW"])
    entries = {k: v for k, v in schedule.items() if k.startswith("tw-official-fundamentals")}
    assert set(entries) == {"tw-official-fundamentals-evening", "tw-official-fundamentals-morning"}
    assert all(e["kwargs"] == {"market": "TW"} for e in entries.values())
    assert celery_app.conf.task_routes[
        "app.tasks.tw_official_tasks.refresh_tw_official_fundamentals"
    ] == {"queue": "data_fetch_tw"}
