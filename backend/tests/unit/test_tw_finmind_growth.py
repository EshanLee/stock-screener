from __future__ import annotations

import importlib.util
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
import requests
import sqlalchemy as sa
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.models.stock import StockFundamental
from app.models.stock_universe import StockUniverse
from app.models.tw_official_fundamentals import (
    TwDerivedGrowth,
    TwOfficialQuarterlyFinancial,
    TwOfficialValuation,
    TwProviderFetchState,
)
from app.services import tw_finmind_growth_service as svc
from app.services.finmind_client import FinMindClient, FinMindError, FinMindQuotaError

NOW = datetime(2026, 12, 22, 3, 0, tzinfo=timezone.utc)
MIGRATION = (Path(__file__).resolve().parents[2] / "alembic" / "versions"
             / "20261222_0095_tw_finmind_growth.py")
# 2330's single-quarter EPS and revenue (FinMind, NTD).
EPS = {"2024-03-31": 8.7, "2024-06-30": 9.56, "2024-09-30": 12.55, "2024-12-31": 14.45,
       "2025-03-31": 13.95, "2025-06-30": 15.36, "2025-09-30": 17.44, "2025-12-31": 19.51,
       "2026-03-31": 22.08, "2026-06-30": 27.25, "2026-09-30": 29.43}
REVENUE = {"2025-09-30": 989918318000.0, "2026-06-30": 1270380250000.0,
           "2026-09-30": 1494243284000.0}


def _finmind_rows():
    rows = [{"date": d, "stock_id": "2330", "type": "EPS", "value": v} for d, v in EPS.items()]
    rows += [{"date": d, "stock_id": "2330", "type": "Revenue", "value": v} for d, v in REVENUE.items()]
    rows.append({"date": "2026-09-30", "stock_id": "2330", "type": "GrossProfit", "value": 992378650000.0})
    rows.append({"date": "2026-09-30", "stock_id": "2330", "type": "Unknown", "value": 1})
    rows.append({"date": "2026-08-31", "stock_id": "2330", "type": "EPS", "value": 1})
    return rows


class FakeFinMind:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def dataset(self, dataset, stock_id, start_date):
        self.calls.append(stock_id)
        response = self.responses.get(stock_id, [])
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture
def factory():
    engine = sa.create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine, tables=[
        StockUniverse.__table__, StockFundamental.__table__, TwOfficialQuarterlyFinancial.__table__,
        TwProviderFetchState.__table__, TwDerivedGrowth.__table__, TwOfficialValuation.__table__,
    ])
    factory = sessionmaker(bind=engine)
    db = factory()
    for symbol in ("2330.TW", "2881.TW", "6488.TWO", "0050.TW"):
        db.add(StockUniverse(symbol=symbol, market="TW", exchange="XTAI", is_active=True,
                             currency="TWD", timezone="Asia/Taipei"))
    db.add(StockFundamental(symbol="2330.TW", eps_growth_quarterly=1.0, roe=0.3,
                            field_provenance={"roe": "yfinance"}))
    db.commit()
    db.close()
    return factory


def _service(responses, clock=lambda: NOW):
    client = FakeFinMind(responses)
    return svc.TwFinMindGrowthService(client, clock=clock), client


def test_quarterly_rows_keep_quarter_ends_and_known_types():
    rows = {(r["fiscal_year"], r["quarter"]): r for r in svc.quarterly_rows("2330.TW", _finmind_rows(), NOW)}
    assert len(rows) == 11
    q3 = rows[(2026, 3)]
    assert (q3["eps_basic"], q3["revenue"], q3["gross_profit"], q3["basis"], q3["source"]) == (
        29.43, 1494243284000, 992378650000, "quarter", "finmind")
    assert rows[(2024, 1)]["revenue"] is None


def test_run_derives_growth_like_the_yahoo_path_and_applies_it(factory):
    service, client = _service({"2330": _finmind_rows(), "2881": [],
                                "6488": FinMindError("HTTP 500")})
    db = factory()
    result = service.run(db, 10)
    assert result.summary() == {"status": "ok", "requested": 4, "fetched": 1, "empty": 2,
                                "failed": 1, "quota_exhausted": False, "derived": 1, "changed": 1}
    metrics = db.get(TwDerivedGrowth, "2330.TW").metrics
    assert metrics["eps_growth_qq"] == 8.0          # 29.43 vs 27.25
    assert metrics["eps_growth_yy"] == 68.75        # 29.43 vs 17.44
    assert metrics["sales_growth_qq"] == 17.62
    assert metrics["sales_growth_yy"] == 50.95
    assert metrics["growth_reporting_cadence"] == "quarterly"
    assert metrics["recent_quarter_date"] == "2026-09-30 00:00:00"
    assert metrics["eps_years_available"] == 2       # full years 2024 and 2025
    assert metrics["eps_rating"] is not None

    stored = db.query(StockFundamental).one()
    assert (stored.eps_growth_quarterly, stored.eps_growth_annual, stored.sales_growth_yy, stored.roe) == (
        8.0, 68.75, 50.95, 0.3)
    assert stored.field_provenance["eps_growth_qq"] == "finmind"
    assert stored.field_provenance["roe"] == "yfinance"
    states = {s.symbol: s.last_status for s in db.query(TwProviderFetchState)}
    assert states == {"2330.TW": "ok", "2881.TW": "empty", "6488.TWO": "error", "0050.TW": "empty"}
    assert db.get(TwProviderFetchState, ("2330.TW", svc.STATE_DATASET)).latest_period == date(2026, 9, 30)


def test_metrics_stored_before_a_new_field_are_rederived_without_a_request(factory):
    """A field added to GROWTH_FIELDS must not wait for the next quarterly report."""
    db = factory()
    _service({"2330": _finmind_rows(), "2881": [], "6488": [], "0050": []})[0].run(db, 10)
    row = db.get(TwDerivedGrowth, "2330.TW")
    row.metrics = {k: v for k, v in row.metrics.items() if k != "growth_quality"}
    db.query(StockFundamental).one().growth_quality = None
    db.commit()

    service, client = _service({})
    result = service.run(db, 10)

    assert client.calls == []
    assert (result.derived, result.changed_symbols) == (1, ["2330.TW"])
    assert db.query(StockFundamental).one().growth_quality["eps_growth_qq"] == "ok"
    assert service.run(db, 10).derived == 0  # done once, not on every run


def test_quota_stops_the_run(factory):
    service, client = _service({"0050": FinMindQuotaError("402"), "2330": _finmind_rows()})
    result = service.run(factory(), 10)
    assert result.quota_exhausted and result.status == "quota_exhausted"
    assert client.calls == ["0050"]


def test_selection_order_and_retry_windows(factory):
    db = factory()
    service, _ = _service({})

    def state(symbol, status, age):
        db.add(TwProviderFetchState(symbol=symbol, dataset=svc.STATE_DATASET,
                                    last_attempt_at=NOW - age, last_status=status))

    state("2330.TW", "ok", timedelta(days=2))
    state("2881.TW", "error", timedelta(hours=7))
    state("6488.TWO", "empty", timedelta(days=1))
    # 2330 has FinMind through Q2 but the exchange reported Q3: it is behind.
    for basis, quarter in (("quarter", 2), ("ytd", 3)):
        db.add(TwOfficialQuarterlyFinancial(symbol="2330.TW", fiscal_year=2026, quarter=quarter,
                                            basis=basis, source="x", fetched_at=NOW))
    db.commit()
    assert service.select_symbols(db, 10) == ["0050.TW", "2330.TW", "2881.TW"]
    assert service.select_symbols(db, 1) == ["0050.TW"]

    db.add(TwOfficialQuarterlyFinancial(symbol="2330.TW", fiscal_year=2026, quarter=3,
                                        basis="quarter", source="finmind", fetched_at=NOW))
    db.commit()
    assert "2330.TW" not in service.select_symbols(db, 10)


def test_provider_write_keeps_derived_growth(factory):
    from app.services.fundamentals_cache_service import FundamentalsCacheService

    db = factory()
    db.add(TwDerivedGrowth(symbol="2330.TW", source="finmind", quarter_end=date.today() - timedelta(days=80),
                           metrics={"eps_growth_qq": 8.0, "eps_rating": 70}, computed_at=NOW))
    db.add(TwDerivedGrowth(symbol="2881.TW", source="finmind", quarter_end=date.today() - timedelta(days=400),
                           metrics={"eps_growth_qq": 5.0}, computed_at=NOW))
    db.commit()
    service = FundamentalsCacheService(redis_client=None, session_factory=factory)
    prepared, _ = service._prepare_for_storage(
        "2330.TW", {"eps_growth_qq": 3.0, "eps_rating": 10, "roe": 0.2}, "TW")
    assert (prepared["eps_growth_qq"], prepared["eps_rating"], prepared["roe"]) == (8.0, 70, 0.2)
    assert prepared["field_provenance"].get("eps_growth_qq") == "finmind"
    stale, _ = service._prepare_for_storage("2881.TW", {"eps_growth_qq": 3.0}, "TW")
    assert stale["eps_growth_qq"] == 3.0


class _Response:
    def __init__(self, status, payload=None, bad_json=False):
        self.status_code, self._payload, self._bad = status, payload, bad_json

    def json(self):
        if self._bad:
            raise ValueError("not json")
        return self._payload


class _Session:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append((url, params, headers))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def test_client_sends_token_in_header_and_maps_errors():
    session = _Session([_Response(200, {"status": 200, "data": [{"x": 1}]})])
    client = FinMindClient("secret", session=session, sleep=lambda s: None)
    assert client.dataset("TaiwanStockFinancialStatements", "2330", "2019-01-01") == [{"x": 1}]
    url, params, headers = session.calls[0]
    assert headers["Authorization"] == "Bearer secret"
    assert "secret" not in url and "secret" not in str(params)

    for responses, error in (
        ([_Response(402)], FinMindQuotaError),
        ([_Response(200, {"status": 402, "msg": "limit"})], FinMindQuotaError),
        ([_Response(200, {"status": 400, "msg": "bad"})], FinMindError),
        ([_Response(200, bad_json=True)], FinMindError),
        ([requests.Timeout("t"), _Response(503), _Response(503)], FinMindError),
    ):
        with pytest.raises(error):
            FinMindClient("t", session=_Session(responses), sleep=lambda s: None).dataset("d", "1", "s")

    retried = _Session([requests.ConnectionError("c"), _Response(200, {"status": 200, "data": []})])
    assert FinMindClient("t", session=retried, sleep=lambda s: None).dataset("d", "1", "s") == []
    usage = _Session([_Response(200, {"user_count": 12, "api_request_limit": 600})])
    assert FinMindClient("t", session=usage).usage() == (12, 600)
    with pytest.raises(ValueError):
        FinMindClient("")


def test_task_budget_and_skips(factory, monkeypatch):
    from app.tasks import tw_official_tasks as tasks

    run = tasks.backfill_tw_finmind_financials.__wrapped__.__wrapped__
    monkeypatch.setattr(tasks, "get_finmind_client", lambda: None)
    assert run(None, market="TW")["reason_codes"] == ["finmind_token_missing"]

    budgets = []

    class Client:
        def __init__(self, used):
            self.used = used

        def usage(self):
            return self.used, 600

    class Service:
        def __init__(self, client):
            pass

        def run(self, db, budget):
            budgets.append(budget)
            return svc.BackfillResult(requested=budget, changed_symbols=["2330.TW"])

    invalidated = []

    class Cache:
        def invalidate_symbols(self, symbols, market=None):
            invalidated.append((tuple(symbols), market))

    monkeypatch.setattr(tasks, "TwFinMindGrowthService", Service)
    monkeypatch.setattr(tasks, "SessionLocal", factory)
    monkeypatch.setattr(tasks, "get_fundamentals_cache", lambda: Cache())
    for used, expected in ((0, 50), (480, 20)):
        monkeypatch.setattr(tasks, "get_finmind_client", lambda used=used: Client(used))
        assert run(None, market="TW")["budget"] == expected
    assert budgets == [50, 20] and invalidated[-1] == (("2330.TW",), "TW")
    monkeypatch.setattr(tasks, "get_finmind_client", lambda: Client(500))
    assert run(None, market="TW")["reason_codes"] == ["finmind_hourly_budget_used"]


def test_beat_entry_needs_a_token(monkeypatch):
    from app.celery_app import _build_cache_warmup_beat_schedule, settings

    monkeypatch.setattr(settings, "finmind_api_token", "")
    assert "tw-finmind-financials-backfill" not in _build_cache_warmup_beat_schedule(["TW"])
    monkeypatch.setattr(settings, "finmind_api_token", "x")
    entry = _build_cache_warmup_beat_schedule(["TW"])["tw-finmind-financials-backfill"]
    assert entry["kwargs"] == {"market": "TW"} and entry["options"]["queue"] == "data_fetch_tw"
    assert "tw-finmind-financials-backfill" not in _build_cache_warmup_beat_schedule(["US"])


def test_migration_matches_models_and_downgrades():
    engine = sa.create_engine("sqlite://")
    metadata = sa.MetaData()
    for model in (TwProviderFetchState, TwDerivedGrowth):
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
    assert (module.revision, module.down_revision) == ("20261222_0095", "20261222_0094")
    assert diff == []
    assert not tables & {"tw_provider_fetch_states", "tw_derived_growth"}


def test_one_failed_lookup_keeps_the_other(factory):
    from app.services import official_fundamentals_overlay as overlay

    engine = sa.create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine, tables=[TwOfficialValuation.__table__])  # no growth table
    only_valuations = sessionmaker(bind=engine)
    db = only_valuations()
    db.add(TwOfficialValuation(symbol="2330.TW", date=date.today(), source="twse_openapi",
                               pe_ratio=21.63, fetched_at=NOW))
    db.commit()
    found = overlay.load_official_overlays(only_valuations, ["2330.TW"])
    assert found["2330.TW"].valuation.pe_ratio == 21.63 and found["2330.TW"].growth is None
