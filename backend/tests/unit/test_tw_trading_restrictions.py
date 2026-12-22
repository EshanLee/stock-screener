"""TWSE / TPEx restriction lists: import, freshness and use in strategies."""

from __future__ import annotations

import importlib.util
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import sqlalchemy as sa

import app.services.screening_strategy_service as strategy_service
from app.infra.db.models.feature_store import FeatureRun, FeatureRunPointer, StockFeatureDaily
from app.interfaces.mcp.market_copilot import MarketCopilotService
from app.models.screening_strategy import ScreeningStrategy
from app.models.stock_universe import StockUniverse
from app.models.tw_official_fundamentals import TwProviderFetchState
from app.models.tw_trading_restriction import TwTradingRestriction
from app.services.screening_strategy_service import ScreeningStrategyService
from app.services.tw_official_openapi_client import (
    SOURCE_TPEX, SOURCE_TWSE, OfficialApiError, OfficialFetchResult, parse_roc_date,
)
from app.services.tw_trading_restriction_service import (
    TwTradingRestrictionService, load_restrictions, parse_period,
)
from tests.helpers.mcp_fixture import _details, create_mcp_test_session_factory

NOW = datetime(2026, 12, 22, 14, 15, tzinfo=timezone.utc)  # 22:15 in Taipei

# Rows as the services returned them on 2026-12-22, long text columns dropped.
PUNISH = [
    {"Date": "1151218", "Code": "059664", "Name": "緯穎中信63購01", "ReasonsOfDisposition": "連續三次",
     "DispositionPeriod": "115/12/21～115/12/28"},
    {"Date": "1151217", "Code": "1795", "Name": "美時", "ReasonsOfDisposition": "連續三次",
     "DispositionPeriod": "115/12/18～115/12/24"},
]
TWT85U = [
    {"Code": "1213", "Name": "大飲", "PeriodicCallAuctionTrading": "  "},
    {"Code": "3593", "Name": "力銘", "PeriodicCallAuctionTrading": "**"},
]
DISPOSAL = [
    {"Date": "1151222", "SecuritiesCompanyCode": "4198", "CompanyName": "欣大健康",
     "DispositionPeriod": "1151223~1151230", "DispositionReasons": "連續3個營業日"},
    {"Date": "1151222", "SecuritiesCompanyCode": "6241", "CompanyName": "鑫永洋",
     "DispositionPeriod": "1151223~1151230", "DispositionReasons": "連續3個營業日"},
    {"Date": "1151217", "SecuritiesCompanyCode": "6241", "CompanyName": "鑫永洋",
     "DispositionPeriod": "1151218~1151224", "DispositionReasons": "連續3個營業日"},
]
_FLAGS = {"AlteredTrading": "", "PeriodicTrading": "", "ManagedStock": "", "SuspensionOfTrading": ""}
CMODE = [
    {"Date": "1151222", "SecuritiesCompanyCode": "2067", **_FLAGS, "AlteredTrading": "Ｙ", "PeriodicTrading": "Ｙ"},
    {"Date": "1151222", "SecuritiesCompanyCode": "4804", **_FLAGS, "SuspensionOfTrading": "Ｙ"},
]
SYMBOLS = ("1795.TW", "1213.TW", "3593.TW", "2330.TW",
           "4198.TWO", "6241.TWO", "2067.TWO", "4804.TWO", "6488.TWO")


class FakeClient:
    def __init__(self, **overrides):
        self.data = {
            "/announcement/punish": PUNISH, "/exchangeReport/TWT85U": TWT85U,
            "/tpex_disposal_information": DISPOSAL, "/tpex_cmode": CMODE,
            **{k.replace("__", "/"): v for k, v in overrides.items()},
        }

    def fetch(self, source, path, *, date_field="Date"):
        rows = self.data[path]
        if isinstance(rows, Exception):
            raise rows
        dates = frozenset(filter(None, (parse_roc_date(r.get(date_field)) for r in rows))) if date_field else frozenset()
        return OfficialFetchResult(source, path, path, NOW, rows, dates)


@pytest.fixture()
def factory():
    factory, engine = create_mcp_test_session_factory()
    for model in (ScreeningStrategy, TwTradingRestriction, TwProviderFetchState):
        model.__table__.create(bind=engine, checkfirst=True)
    with factory() as db:
        db.add_all([
            StockUniverse(symbol=s, name=s, market="TW", exchange="TWSE", is_active=True,
                          status="active", source="fixture")
            for s in SYMBOLS
        ])
        db.commit()
    return factory


def _import(factory, client=None, now=NOW):
    service = TwTradingRestrictionService(client or FakeClient(), clock=lambda: now)
    with factory() as db:
        return [service.refresh(db, source) for source in (SOURCE_TWSE, SOURCE_TPEX)]


def test_period_formats():
    assert parse_period("115/12/21～115/12/28") == (date(2026, 12, 21), date(2026, 12, 28))
    assert parse_period("1151223~1151230") == (date(2026, 12, 23), date(2026, 12, 30))
    for bad in ("", None, "1151223", "1151230~1151223", "x~y"):
        assert parse_period(bad) is None


def test_import_covers_every_list_and_skips_other_securities(factory):
    assert _import(factory) == [{"dispositions": 1, "standing": 3}, {"dispositions": 3, "standing": 3}]
    with factory() as db:
        lookup = load_restrictions(db, now=NOW)

    kinds = {s: [r["kind"] for r in rows] for s, rows in lookup.by_symbol.items()}
    assert kinds == {
        "1213.TW": ["altered_trading"],
        "1795.TW": ["disposition"],
        "3593.TW": ["altered_trading", "periodic_call"],
        "2067.TWO": ["altered_trading", "periodic_call"],
        "4198.TWO": ["disposition"],
        "4804.TWO": ["suspended"],
        "6241.TWO": ["disposition", "disposition"],
    }
    # Announced this evening for tomorrow: already restricted.
    assert lookup.by_symbol["4198.TWO"] == [{
        "kind": "disposition", "source": "tpex_openapi",
        "start": "2026-12-23", "end": "2026-12-30", "reason": "連續3個營業日",
    }]
    assert lookup.stale_sources == frozenset()
    assert (lookup.restricted("4198.TWO"), lookup.restricted("2330.TW")) == (True, False)


def test_standing_lists_are_replaced_and_dispositions_run_to_their_last_day(factory):
    _import(factory)
    later = datetime(2026, 12, 24, 14, 15, tzinfo=timezone.utc)
    _import(factory, FakeClient(
        __announcement__punish=[], __exchangeReport__TWT85U=TWT85U[:1],
        __tpex_disposal_information=[],
    ), now=later)
    with factory() as db:
        assert set(load_restrictions(db, now=later).by_symbol) == {
            "1213.TW", "1795.TW", "4198.TWO", "6241.TWO", "2067.TWO", "4804.TWO"}
        after = load_restrictions(db, now=later + timedelta(days=1))
        assert "1795.TW" not in after.by_symbol  # ended on the 24th
        assert len(after.by_symbol["6241.TWO"]) == 1  # its second period runs to the 30th
        assert _import(factory, now=later)  # the same periods import again cleanly


@pytest.mark.parametrize("override", [
    {"__exchangeReport__TWT85U": []},
    {"__exchangeReport__TWT85U": [{"Code": "1213"}]},
    {"__announcement__punish": [{**PUNISH[1], "DispositionPeriod": "即日起"}]},
    {"__announcement__punish": OfficialApiError("HTTP 503")},
])
def test_an_unusable_list_keeps_the_stored_rows_and_goes_stale(factory, override):
    _import(factory)
    later = NOW + timedelta(hours=37)
    service = TwTradingRestrictionService(FakeClient(**override), clock=lambda: later)
    with factory() as db:
        with pytest.raises(OfficialApiError):
            service.refresh(db, SOURCE_TWSE)
        service.refresh(db, SOURCE_TPEX)
        lookup = load_restrictions(db, now=later)
        state = db.get(TwProviderFetchState, (SOURCE_TWSE, "trading_restrictions"))

    assert state.last_status == "error" and state.last_error
    assert lookup.stale_sources == {SOURCE_TWSE}
    assert lookup.restricted("1213.TW") is True   # a known restriction still counts
    assert lookup.restricted("2330.TW") is None   # unknown, not cleared
    assert lookup.restricted("6488.TWO") is False


def test_task_tries_both_exchanges_then_fails(factory, monkeypatch):
    from app.tasks import tw_official_tasks as tasks

    monkeypatch.setattr(tasks, "SessionLocal", factory)
    monkeypatch.setattr(tasks, "get_tw_official_openapi_client",
                        lambda: FakeClient(__exchangeReport__TWT85U=OfficialApiError("HTTP 503")))
    run = tasks.refresh_tw_trading_restrictions.__wrapped__.__wrapped__
    with pytest.raises(OfficialApiError, match="twse_openapi"):
        run(SimpleNamespace(), market="TW")
    with factory() as db:
        assert db.query(TwTradingRestriction).filter_by(source=SOURCE_TPEX).count() == 6
    with pytest.raises(ValueError):
        run(SimpleNamespace(), market="US")


def test_beat_reads_the_lists_every_day_on_the_tw_queue():
    from app import celery_app as module

    schedule = module.celery_app.conf.beat_schedule
    route = module.celery_app.conf.task_routes["app.tasks.tw_official_tasks.refresh_tw_trading_restrictions"]
    assert route["queue"] == module.data_fetch_queue_for_market("TW")
    entry = schedule.get("tw-trading-restrictions")
    if entry is not None:  # only when TW is an enabled market
        assert entry["schedule"].hour == {6, 9, 19} and len(entry["schedule"].day_of_week) == 7


def test_migration_matches_the_model():
    from alembic.operations import Operations
    from alembic.runtime.migration import MigrationContext

    path = Path(__file__).resolve().parents[2] / "alembic/versions/20261223_0099_tw_trading_restrictions.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with sa.create_engine("sqlite://").begin() as connection:
        module.op = Operations(MigrationContext.configure(connection))
        module.upgrade()
        columns = {c["name"]: c["nullable"] for c in sa.inspect(connection).get_columns("tw_trading_restrictions")}
        module.downgrade()
        assert sa.inspect(connection).get_table_names() == []
    assert module.down_revision == "20261223_0098"
    assert columns == {c.name: c.nullable for c in TwTradingRestriction.__table__.columns}


# -- strategies --------------------------------------------------------------

_PASSING_B = {
    "bar_count": 480, "traded_value_20d": 80_000_000, "sma_stack_bullish": True, "breakout_55d": False,
    "volume_ratio_20_50": 0.9, "macd_hist": 0.4, "rsi_14": 84,
}


@pytest.fixture()
def tw_run(factory, monkeypatch):
    """A TW run where four stocks pass preset B's row conditions and one is illiquid."""
    monkeypatch.setattr(
        strategy_service, "load_restrictions", lambda db: load_restrictions(db, now=NOW)
    )
    with factory() as db:
        db.add(FeatureRun(
            id=9, as_of_date=date(2026, 12, 22), run_type="daily_snapshot", status="published",
            published_at=NOW,
            config_json={"market": "TW", "universe_type": "market", "universe": {"market": "TW"}},
        ))
        db.add(FeatureRunPointer(key="latest_published_market:TW", run_id=9))
        for symbol, rs, extra in (
            ("2330.TW", 90, {}), ("6488.TWO", 80, {}), ("4198.TWO", 99, {}), ("1213.TW", 95, {}),
            ("3593.TW", 95, {"traded_value_20d": 9_000_000}),
        ):
            details = _details(symbol, 80.0, "Buy", 2, rs, "Semiconductors", 50.0, 1, 1, 10.0, 10.0)
            db.add(StockFeatureDaily(
                run_id=9, symbol=symbol, as_of_date=date(2026, 12, 22), composite_score=80,
                overall_rating=4, passes_count=1, details_json={**details, **_PASSING_B, **extra},
            ))
        db.commit()

    def run(strategy="preset_b_tw_trend"):
        copilot = MarketCopilotService(factory, SimpleNamespace(mcp_server_name="t"))
        result = copilot.call_tool("run_strategy", {"strategy": strategy, "market": "TW"})
        assert result.get("isError") is not True, result
        return result["structuredContent"]

    return run


def test_preset_b_leaves_out_restricted_stocks_and_names_them(factory, tw_run):
    _import(factory)
    payload = tw_run()

    assert [c["symbol"] for c in payload["candidates"]] == ["2330.TW", "6488.TWO"]
    assert payload["matched_total"] == 2
    # Only stocks that would otherwise have matched: 3593 is restricted but illiquid.
    assert [r["symbol"] for r in payload["excluded_restricted"]] == ["1213.TW", "4198.TWO"]
    first = payload["candidates"][0]
    assert {c["id"]: c["status"] for c in first["conditions"]} == {
        "liquidity": "pass", "history": "pass", "unrestricted": "pass", "rs": "pass",
        "trend": "pass", "volume": "pass", "overheated": "pass"}
    assert first["risk_notes"] == ["RSI 14 at or above 80 (overheated)"]
    assert payload["data_warnings"] == []


def test_preset_b_says_so_when_the_lists_were_never_read(tw_run):
    payload = tw_run()
    assert payload["matched_total"] == 4
    assert len(payload["data_warnings"]) == 2 and "never" in payload["data_warnings"][0]
    assert all(c["missing_conditions"] == ["unrestricted"] for c in payload["candidates"])


def test_other_tw_strategies_keep_restricted_stocks_but_show_the_restriction(factory, tw_run):
    _import(factory)
    with factory() as db:
        ScreeningStrategyService(db).create(key="rs", name="RS", definition={"conditions": [
            {"id": "rs", "label": "rs", "rules": [{"field": "rs_rating", "min": 95}]},
            {"id": "listed", "label": "Restricted", "role": "risk",
             "rules": [{"field": "tw_trading_restricted", "equals": True}]},
        ]})
    payload = tw_run("rs")
    by_symbol = {c["symbol"]: c for c in payload["candidates"]}
    assert set(by_symbol) == {"4198.TWO", "1213.TW", "3593.TW"}
    assert by_symbol["4198.TWO"]["trading_restrictions"][0]["start"] == "2026-12-23"
    assert by_symbol["4198.TWO"]["risk_notes"] == [
        "Restricted", "Under disposition from 2026-12-23 to 2026-12-30"]
    assert by_symbol["1213.TW"]["risk_notes"] == ["Restricted", "Altered trading method (full delivery)"]
    assert payload["excluded_restricted"] == []
