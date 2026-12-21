from __future__ import annotations

import importlib.util
from datetime import date, datetime, timezone
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.models.stock import StockPrice
from app.models.stock_universe import StockUniverse
from app.models.tw_official_price_reconciliation import TwOfficialPriceReconciliation
from app.services.tw_official_openapi_client import (
    SOURCE_TPEX,
    SOURCE_TWSE,
    OfficialApiError,
    OfficialFetchResult,
)
from app.services import tw_official_price_reconciliation_service as svc

SESSION = date(2026, 12, 18)
FETCHED = datetime(2026, 12, 21, 0, 30, tzinfo=timezone.utc)
MIGRATION = (
    Path(__file__).resolve().parents[2]
    / "alembic" / "versions" / "20261221_0093_tw_official_price_source.py"
)


def _twse(code, o, h, lo, c, v, day="1151218"):
    return {"Date": day, "Code": code, "OpeningPrice": o, "HighestPrice": h,
            "LowestPrice": lo, "ClosingPrice": c, "TradeVolume": v}


class FakeClient:
    def __init__(self, rows_by_source, error=None):
        self.rows_by_source = rows_by_source
        self.error = error
        self.calls = []

    def fetch(self, source, path, date_field="Date"):
        self.calls.append((source, path))
        if self.error:
            raise self.error
        rows = self.rows_by_source[source]
        from app.services.tw_official_openapi_client import parse_roc_date
        return OfficialFetchResult(
            source=source, path=path, url=f"https://example.test{path}",
            fetched_at=FETCHED, rows=rows,
            data_dates=frozenset(d for r in rows if (d := parse_roc_date(r.get(date_field)))),
        )


class FakeCalendar:
    def __init__(self, last=date(2026, 12, 21), holidays=()):
        self.last = last
        self.holidays = set(holidays)

    def is_trading_day(self, market, day=None):
        assert market == "TW"
        return day.weekday() < 5 and day not in self.holidays

    def last_completed_trading_day(self, market, now=None):
        assert market == "TW"
        return self.last


@pytest.fixture
def db():
    engine = sa.create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine, tables=[
        StockPrice.__table__, StockUniverse.__table__, TwOfficialPriceReconciliation.__table__,
    ])
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


def _universe(db, *symbols, active=True):
    for symbol in symbols:
        db.add(StockUniverse(symbol=symbol, market="TW", exchange="XTAI", is_active=active,
                             currency="TWD", timezone="Asia/Taipei"))
    db.commit()


def _bar(db, symbol, o, h, lo, c, v, adj=None, source=None, day=SESSION):
    db.add(StockPrice(symbol=symbol, date=day, open=o, high=h, low=lo, close=c,
                      volume=v, adj_close=c if adj is None else adj, source=source))
    db.commit()


def _service(rows, calendar=None, error=None):
    client = FakeClient({SOURCE_TWSE: rows, SOURCE_TPEX: rows}, error=error)
    return svc.TwOfficialPriceReconciliationService(
        client, calendar or FakeCalendar(), clock=lambda: FETCHED
    ), client


def test_official_bar_rejects_unusable_rows():
    ds = svc.DATASETS[SOURCE_TWSE]
    assert svc.official_bar(_twse("1", "10", "11", "9", "10.5", "1,000"), ds) == svc.OfficialBar(10, 11, 9, 10.5, 1000)
    assert svc.official_bar(_twse("1", "--", "--", "--", "--", "0"), ds) == "no_trade"
    assert svc.official_bar(_twse("1", "", "11", "9", "10", "5"), ds) == "incomplete"
    assert svc.official_bar(_twse("1", "10", "11", "0", "10", "5"), ds) == "non_positive"
    assert svc.official_bar(_twse("1", "10", "10.2", "9", "10.5", "5"), ds) == "ohlc_inconsistent"
    assert svc.official_bar(_twse("1", "10", "11", "10.2", "10.5", "5"), ds) == "ohlc_inconsistent"


def test_reconcile_marks_corrects_inserts_and_reports(db):
    _universe(db, "1101.TW", "1102.TW", "1103.TW", "1104.TW", "1105.TW", "1106.TW",
              "1107.TW", "6488.TWO")
    _universe(db, "1108.TW", active=False)
    _bar(db, "1101.TW", 10, 11, 9, 10.5, 1000)                 # matches
    _bar(db, "1102.TW", 20, 21, 19, 20.5, 900, adj=10.25)       # volume differs
    _bar(db, "1103.TW", 30, 31, 29, 30.0, 500, adj=15.0)        # close differs
    _bar(db, "1105.TW", 50, 51, 49, 50.0, 100)                  # split-like basis
    _bar(db, "6488.TWO", 1, 1, 1, 1, 1)                         # other exchange
    rows = [
        _twse("1101", "10", "11", "9", "10.5", "1,000"),
        _twse("1102", "20", "21", "19", "20.5", "1,000"),
        _twse("1103", "30", "31", "29", "30.3", "500"),
        _twse("1104", "40", "41", "39", "40.5", "700"),        # Yahoo lacks the bar
        _twse("1105", "100", "101", "99", "100", "100"),
        _twse("1106", "--", "--", "--", "--", "0"),             # no trade
        _twse("1108", "1", "1", "1", "1", "1"),                 # inactive symbol
        _twse("9999", "1", "1", "1", "1", "1"),                 # not in universe
    ]                                                           # 1107: missing
    service, _ = _service(rows)

    result = service.reconcile(db, SOURCE_TWSE)

    assert result.summary() == {
        "source": SOURCE_TWSE, "status": "applied", "session_date": "2026-12-18",
        "official_rows": 8, "universe_symbols": 7, "matched": 1, "inserted": 1,
        "price_corrected": 1, "volume_corrected": 1, "invalid_official": 1,
        "missing_official": 1,
    }
    assert sorted(result.changed_symbols) == ["1102.TW", "1103.TW", "1104.TW"]
    get = lambda s: db.get(StockPrice, (s, SESSION))  # noqa: E731
    assert (get("1101.TW").source, get("1101.TW").volume) == (SOURCE_TWSE, 1000)
    assert (get("1102.TW").volume, get("1102.TW").adj_close, get("1102.TW").source) == (1000, 10.25, SOURCE_TWSE)
    assert get("1103.TW").close == 30.3 and get("1103.TW").adj_close == pytest.approx(15.15)
    assert (get("1104.TW").close, get("1104.TW").adj_close, get("1104.TW").source) == (40.5, 40.5, SOURCE_TWSE)
    assert (get("1105.TW").close, get("1105.TW").source) == (50.0, None)
    assert get("6488.TWO").source is None
    assert get("1108.TW") is None

    report = db.get(TwOfficialPriceReconciliation, (SOURCE_TWSE, SESSION))
    assert report.status == "applied" and report.endpoint.endswith("STOCK_DAY_ALL")
    assert [d["symbol"] for d in report.diffs["basis_mismatch"]] == ["1105.TW"]
    assert report.diffs["invalid"] == [{"symbol": "1106.TW", "reason": "no_trade"}]
    assert report.diffs["missing_official"] == [{"symbol": "1107.TW"}]
    assert report.diffs["volume"][0]["stored"]["volume"] == 900


def test_rerun_skips_a_reconciled_session_unless_forced(db):
    _universe(db, "1101.TW")
    _bar(db, "1101.TW", 10, 11, 9, 10.5, 900)
    rows = [_twse("1101", "10", "11", "9", "10.5", "1000")]
    service, _ = _service(rows)
    assert service.reconcile(db, SOURCE_TWSE).volume_corrected == 1
    assert service.reconcile(db, SOURCE_TWSE).status == svc.STATUS_ALREADY_RECONCILED
    forced = service.reconcile(db, SOURCE_TWSE, force=True)
    assert (forced.status, forced.matched, forced.volume_corrected) == ("applied", 1, 0)
    assert db.query(TwOfficialPriceReconciliation).count() == 1


@pytest.mark.parametrize("calendar, rows, status", [
    (FakeCalendar(last=date(2026, 12, 17)), [_twse("1101", "1", "1", "1", "1", "1")],
     svc.STATUS_SESSION_NOT_COMPLETED),
    (FakeCalendar(holidays={SESSION}), [_twse("1101", "1", "1", "1", "1", "1")],
     svc.STATUS_NOT_TRADING_DAY),
    (FakeCalendar(), [_twse("1101", "1", "1", "1", "1", "1"),
                      _twse("1102", "1", "1", "1", "1", "1", day="1151217")],
     svc.STATUS_NO_SINGLE_SESSION),
    (FakeCalendar(), [], svc.STATUS_NO_SINGLE_SESSION),
])
def test_reconcile_writes_nothing_for_unusable_sessions(db, calendar, rows, status):
    _universe(db, "1101.TW")
    _bar(db, "1101.TW", 10, 11, 9, 10.5, 900)
    service, _ = _service(rows, calendar=calendar)
    assert service.reconcile(db, SOURCE_TWSE).status == status
    assert db.get(StockPrice, ("1101.TW", SESSION)).source is None
    assert db.query(TwOfficialPriceReconciliation).count() == 0


def test_tpex_dataset_maps_two_symbols_only(db):
    _universe(db, "6488.TWO", "6488.TW")
    _bar(db, "6488.TWO", 10, 11, 9, 10, 1)
    rows = [{"Date": "1151218", "SecuritiesCompanyCode": "6488", "Open": "10", "High": "11",
             "Low": "9", "Close": "10", "TradingShares": "2"}]
    client = FakeClient({SOURCE_TPEX: rows})
    service = svc.TwOfficialPriceReconciliationService(client, FakeCalendar(), clock=lambda: FETCHED)
    result = service.reconcile(db, SOURCE_TPEX)
    assert (result.universe_symbols, result.volume_corrected) == (1, 1)
    assert client.calls == [(SOURCE_TPEX, "/tpex_mainboard_daily_close_quotes")]
    assert db.get(StockPrice, ("6488.TWO", SESSION)).source == SOURCE_TPEX


def test_database_error_rolls_back_everything(db, monkeypatch):
    _universe(db, "1101.TW")
    _bar(db, "1101.TW", 10, 11, 9, 10.5, 900)
    service, _ = _service([_twse("1101", "10", "11", "9", "10.5", "1000")])

    def boom(*args, **kwargs):
        raise sa.exc.OperationalError("merge", {}, Exception("down"))

    monkeypatch.setattr(service, "_record", boom)
    with pytest.raises(sa.exc.OperationalError):
        service.reconcile(db, SOURCE_TWSE)
    stored = db.get(StockPrice, ("1101.TW", SESSION))
    assert (stored.volume, stored.source) == (900, None)


def test_fetch_error_propagates_before_any_write(db):
    service, _ = _service([], error=OfficialApiError("timeout"))
    with pytest.raises(OfficialApiError):
        service.reconcile(db, SOURCE_TWSE)


def _run_migration(connection, operation):
    spec = importlib.util.spec_from_file_location(MIGRATION.stem, MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.op = Operations(MigrationContext.configure(connection))
    getattr(module, operation)()
    return module


def test_migration_matches_models_and_downgrades():
    engine = sa.create_engine("sqlite://")
    old = sa.MetaData()
    StockPrice.__table__.to_metadata(old)
    old.tables["stock_prices"]._columns.remove(old.tables["stock_prices"].c.source)
    metadata = sa.MetaData()
    for model in (StockPrice, TwOfficialPriceReconciliation):
        model.__table__.to_metadata(metadata)
    with engine.begin() as connection:
        old.create_all(connection)
        module = _run_migration(connection, "upgrade")
        diff = compare_metadata(MigrationContext.configure(connection), metadata)
        diff = [d for d in diff if not (isinstance(d, tuple) and d[0] == "add_index")]
        _run_migration(connection, "downgrade")
        columns = {c["name"] for c in sa.inspect(connection).get_columns("stock_prices")}
        tables = set(sa.inspect(connection).get_table_names())

    assert (module.revision, module.down_revision) == ("20261221_0093", "20261216_0092")
    assert diff == []
    assert "source" not in columns
    assert "tw_official_price_reconciliations" not in tables


def test_task_reconciles_both_exchanges_and_drops_changed_frames(monkeypatch):
    from app.tasks import tw_official_tasks as tasks

    calls, closed = [], []

    class Service:
        def __init__(self, client, calendar):
            pass

        def reconcile(self, db, source, force=False):
            calls.append((source, force))
            if source == SOURCE_TWSE:
                raise OfficialApiError("503")
            return svc.ReconciliationResult(
                source=source, status="applied", session_date=SESSION,
                changed_symbols=["6488.TWO"],
            )

    class Cache:
        def invalidate_symbols(self, symbols, market=None):
            calls.append(("invalidate", tuple(symbols), market))

    class Db:
        def close(self):
            closed.append(True)

    monkeypatch.setattr(tasks, "TwOfficialPriceReconciliationService", Service)
    monkeypatch.setattr(tasks, "get_tw_official_openapi_client", lambda: None)
    monkeypatch.setattr(tasks, "get_market_calendar_service", lambda: None)
    monkeypatch.setattr(tasks, "get_price_cache", lambda: Cache())
    monkeypatch.setattr(tasks, "SessionLocal", Db)

    run = tasks.reconcile_tw_official_prices.__wrapped__.__wrapped__
    with pytest.raises(OfficialApiError, match="fetch failed"):
        run(None, market="TW", force=True)
    assert calls == [
        (SOURCE_TPEX, True),
        ("invalidate", ("6488.TWO",), "TW"),
        (SOURCE_TWSE, True),
    ]
    assert len(closed) == 2
    with pytest.raises(ValueError):
        run(None, market="US")


def test_beat_schedules_reconciliation_only_with_tw_enabled():
    from app.celery_app import _build_cache_warmup_beat_schedule, celery_app
    from app.tasks.market_queues import data_fetch_queue_for_market

    with_tw = _build_cache_warmup_beat_schedule(["US", "TW"])
    entries = {k: v for k, v in with_tw.items() if k.startswith("tw-official-price-reconcile")}
    assert set(entries) == {
        "tw-official-price-reconcile-evening", "tw-official-price-reconcile-morning",
    }
    for entry in entries.values():
        assert entry["task"] == "app.tasks.tw_official_tasks.reconcile_tw_official_prices"
        assert entry["kwargs"] == {"market": "TW"}
        assert entry["options"]["queue"] == data_fetch_queue_for_market("TW")
    assert not any(k.startswith("tw-official") for k in _build_cache_warmup_beat_schedule(["US"]))
    route = celery_app.conf.task_routes["app.tasks.tw_official_tasks.reconcile_tw_official_prices"]
    assert route == {"queue": data_fetch_queue_for_market("TW")}
