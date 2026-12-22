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
from app.models.tw_official_fundamentals import TwDerivedGrowth, TwOfficialValuation
from app.models.us_sec_fundamentals import (
    UsDerivedGrowth,
    UsFinnhubMetrics,
    UsSecFact,
    UsSecFrameFetch,
)
from app.services import us_sec_growth_service as svc
from app.services.sec_frames_client import SecError, SecFramesClient, usable_user_agent

NOW = datetime(2026, 12, 22, 3, 0, tzinfo=timezone.utc)
UA = "Tester/1.0 (ops@test.invalid)"
MIGRATION = (Path(__file__).resolve().parents[2] / "alembic" / "versions"
             / "20261222_0096_us_fundamentals.py")
AAPL, MSFT = 320193, 789019

# A September fiscal year: FY2025 is 2024-09-29..2025-09-27 and its Q4
# is not reported on its own, so the service derives it from the year.
AAPL_EPS_Q = [("2024-09-29", "2024-12-28", 2.40), ("2024-12-29", "2025-03-29", 1.65),
              ("2025-03-30", "2025-06-28", 1.57), ("2025-09-28", "2025-12-27", 2.84),
              ("2025-12-28", "2026-03-28", 1.85), ("2026-03-29", "2026-06-27", 1.80)]
AAPL_EPS_Y = [("2023-10-01", "2024-09-28", 6.08), ("2024-09-29", "2025-09-27", 7.46)]
AAPL_REV_Q = [("2024-09-29", "2024-12-28", 124.3e9), ("2024-12-29", "2025-03-29", 95.4e9),
              ("2025-03-30", "2025-06-28", 94.0e9), ("2025-09-28", "2025-12-27", 140.0e9),
              ("2025-12-28", "2026-03-28", 104.0e9), ("2026-03-29", "2026-06-27", 104.9e9)]
AAPL_REV_Y = [("2024-09-29", "2025-09-27", 416.2e9)]


def _frame(rows, cik):
    return [{"cik": cik, "start": s, "end": e, "val": v, "accn": "0000320193-26-1"} for s, e, v in rows]


FRAMES = {
    "EarningsPerShareDiluted": _frame(AAPL_EPS_Q + AAPL_EPS_Y, AAPL)
    + [{"cik": MSFT, "start": "2026-07-01", "end": "2026-09-30", "val": 3.7},
       {"cik": 1, "start": "bad", "end": "2026-09-30", "val": 1}],
    "Revenues": _frame(AAPL_REV_Q + AAPL_REV_Y, AAPL),
}


class FakeSec:
    def __init__(self, frames=None, tickers=None, fail=()):
        self.frames = frames if frames is not None else FRAMES
        self.tickers = tickers if tickers is not None else [(AAPL, "AAPL"), (MSFT, "MSFT"), (9, "ZZZZ")]
        self.fail = set(fail)
        self.calls = []

    def frame(self, concept, unit, period):
        self.calls.append((concept, period))
        if (concept, period) in self.fail:
            raise SecError("HTTP 503")
        # Serve every fact from the CY2026Q2 frame; other frames are empty.
        return self.frames.get(concept, []) if period == "CY2026Q2" else []

    def company_tickers(self):
        if isinstance(self.tickers, Exception):
            raise self.tickers
        return self.tickers


@pytest.fixture
def factory():
    engine = sa.create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine, tables=[
        StockUniverse.__table__, StockFundamental.__table__, UsSecFact.__table__,
        UsSecFrameFetch.__table__, UsDerivedGrowth.__table__, UsFinnhubMetrics.__table__,
        TwDerivedGrowth.__table__, TwOfficialValuation.__table__,
    ])
    factory = sessionmaker(bind=engine)
    db = factory()
    for symbol in ("AAPL", "MSFT"):
        db.add(StockUniverse(symbol=symbol, market="US", exchange="XNAS", is_active=True,
                             currency="USD", timezone="America/New_York"))
    db.add(StockFundamental(symbol="AAPL", roe=1.5, field_provenance={"roe": "yfinance"}))
    db.commit()
    db.close()
    return factory


def _d(value):
    return date.fromisoformat(value)


def test_frame_periods_and_due_order(factory):
    periods = svc.frame_periods(NOW.date())
    assert periods[0] == "CY2019Q1" and "CY2026Q4" in periods and "CY2027Q1" not in periods
    assert periods[-1] == "CY2026" and len(periods) == 32 + 8
    db = factory()
    concepts = len(svc.CONCEPT_UNITS)
    assert len(svc.frames_due(db, NOW)) == 40 * concepts

    def fetched(period, age, status="ok"):
        db.merge(UsSecFrameFetch(concept="Revenues", period=period, fetched_at=NOW - age,
                                 status=status, rows=1))

    fetched("CY2026Q3", timedelta(hours=21))       # recent: due after 20 h
    fetched("CY2026Q2", timedelta(hours=2))
    fetched("CY2020Q1", timedelta(days=10))        # old: due after 30 days
    fetched("CY2021Q1", timedelta(days=31))
    fetched("CY2022Q1", timedelta(hours=7), "error")
    db.commit()
    due = svc.frames_due(db, NOW)
    revenue_due = {p for c, p in due if c == "Revenues"}
    assert {"CY2026Q3", "CY2021Q1", "CY2022Q1"} <= revenue_due
    assert not {"CY2026Q2", "CY2020Q1"} & revenue_due
    assert due[-1][0] == "Revenues"                # refetches after never-fetched frames


def test_derived_q4_and_metrics_match_reported_quarters():
    facts = {
        "EarningsPerShareDiluted": [(_d(s), _d(e), v) for s, e, v in AAPL_EPS_Q + AAPL_EPS_Y],
        "Revenues": [(_d(s), _d(e), v) for s, e, v in AAPL_REV_Q + AAPL_REV_Y],
    }
    metrics, quarter_end = svc.derive_company_metrics(facts, NOW.date())
    assert quarter_end == date(2026, 6, 27)
    # Q2 FY2026 vs Q1: 1.80 vs 1.85, revenue 104.9 vs 104.0.
    assert metrics["eps_growth_qq"] == pytest.approx(-2.7, abs=0.01)
    assert metrics["sales_growth_qq"] == pytest.approx(0.87, abs=0.01)
    # Year over year: 1.80 vs 1.57.
    assert metrics["eps_growth_yy"] == pytest.approx(14.65, abs=0.01)
    assert metrics["growth_reporting_cadence"] == "quarterly"

    quarters, years = svc._split(facts["Revenues"])
    with_q4 = svc.with_derived_q4(quarters, years)
    q4 = with_q4[date(2025, 9, 27)]
    assert q4[0] == date(2025, 6, 29) and q4[2] == pytest.approx(416.2e9 - 124.3e9 - 95.4e9 - 94.0e9)
    # A year with fewer than three reported quarters gets no derived Q4.
    eps_q, eps_y = svc._split(facts["EarningsPerShareDiluted"])
    assert date(2024, 9, 28) not in svc.with_derived_q4(eps_q, eps_y)


def test_concept_choice_keeps_one_definition():
    old = [(date(2019, 1, 1) + timedelta(days=91 * i), date(2019, 3, 31) + timedelta(days=91 * i), 10.0)
           for i in range(4)]
    recent = [(_d(s), _d(e), v) for s, e, v in AAPL_REV_Q]
    facts = {"Revenues": old, "RevenueFromContractWithCustomerExcludingAssessedTax": recent,
             "EarningsPerShareBasic": [(_d(s), _d(e), v) for s, e, v in AAPL_EPS_Q]}
    metrics, _ = svc.derive_company_metrics(facts, NOW.date())
    assert metrics["sales_growth_qq"] == pytest.approx(0.87, abs=0.01)
    assert svc.derive_company_metrics({}, NOW.date()) is None


def test_run_fetches_derives_ranks_and_applies(factory):
    client = FakeSec(fail={("Revenues", "CY2019Q1")})
    db = factory()
    result = svc.UsSecGrowthService(client, clock=lambda: NOW).run(db, 1000)
    summary = result.summary()
    assert summary["frames_requested"] == 40 * len(svc.CONCEPT_UNITS)
    assert (summary["frames_fetched"], summary["frames_failed"], summary["status"]) == (2, 1, "partial")
    assert summary["facts_stored"] == 8 + 1 + 7
    assert (summary["mapped_symbols"], summary["derived"]) == (2, 2)
    aapl = db.get(UsDerivedGrowth, "AAPL")
    assert (aapl.cik, aapl.source, aapl.quarter_end) == (AAPL, "sec_edgar", date(2026, 6, 27))
    assert aapl.metrics["eps_rating"] is not None
    stored = db.query(StockFundamental).filter_by(symbol="AAPL").one()
    assert stored.eps_growth_quarterly == pytest.approx(-2.7, abs=0.01)
    assert stored.eps_growth_annual == pytest.approx(14.65, abs=0.01)
    assert stored.field_provenance["eps_growth_qq"] == "sec_edgar"
    assert stored.field_provenance["roe"] == "yfinance" and stored.roe == 1.5
    assert result.changed_symbols == ["AAPL"]
    states = {(f.concept, f.period): f.status for f in db.query(UsSecFrameFetch)}
    assert states[("Revenues", "CY2019Q1")] == "error"
    assert states[("Revenues", "CY2026Q2")] == "ok" and states[("Revenues", "CY2026Q1")] == "empty"

    # Second run: nothing due, a symbol that no longer maps is removed.
    client2 = FakeSec(tickers=[(AAPL, "AAPL")])
    again = svc.UsSecGrowthService(client2, clock=lambda: NOW).run(db, 1000)
    # Nothing is due yet (the failed frame retries after 6 h); MSFT no longer maps.
    assert again.frames_requested == 0 and again.removed == 1
    assert db.get(UsDerivedGrowth, "MSFT") is None


def test_ticker_map_failure_keeps_stored_growth(factory):
    db = factory()
    svc.UsSecGrowthService(FakeSec(), clock=lambda: NOW).run(db, 1000)
    before = db.get(UsDerivedGrowth, "AAPL").metrics
    result = svc.UsSecGrowthService(FakeSec(tickers=SecError("HTTP 503")),
                                    clock=lambda: NOW + timedelta(days=1)).run(db, 0)
    assert result.status == "ticker_map_unavailable"
    assert db.get(UsDerivedGrowth, "AAPL").metrics == before


def test_ticker_normalization_and_universe_filter(factory):
    db = factory()
    db.add(StockUniverse(symbol="BRK-B", market="US", exchange="XNYS", is_active=True,
                         currency="USD", timezone="America/New_York"))
    db.commit()
    mapping = svc.us_symbols_by_cik(db, [(1067983, "BRK.B"), (AAPL, "aapl"), (5, "NOPE")])
    assert mapping == {1067983: ["BRK-B"], AAPL: ["AAPL"]}


def test_provider_write_keeps_sec_growth(factory):
    from app.services.fundamentals_cache_service import FundamentalsCacheService

    db = factory()
    db.add(UsDerivedGrowth(symbol="AAPL", cik=AAPL, source="sec_edgar",
                           quarter_end=date.today() - timedelta(days=80),
                           metrics={"eps_growth_qq": 12.0, "eps_rating": 80}, computed_at=NOW))
    db.commit()
    service = FundamentalsCacheService(redis_client=None, session_factory=factory)
    prepared, _ = service._prepare_for_storage(
        "AAPL", {"eps_growth_qq": None, "pe_ratio": 30.0, "roe": 1.5}, "US")
    assert (prepared["eps_growth_qq"], prepared["eps_rating"], prepared["pe_ratio"]) == (12.0, 80, 30.0)
    assert prepared["field_provenance"].get("eps_growth_qq") == "sec_edgar"
    plain, _ = service._prepare_for_storage("MSFT", {"eps_growth_qq": 4.0}, "US")
    assert plain["eps_growth_qq"] == 4.0


def test_client_user_agent_rules_and_errors():
    assert usable_user_agent(UA)
    assert not usable_user_agent("StockScanner/1.0 (contact@example.com)")
    assert not usable_user_agent("")
    with pytest.raises(ValueError):
        SecFramesClient("StockScanner/1.0 (contact@example.com)")

    class Response:
        def __init__(self, status, payload=None):
            self.status_code, self._payload = status, payload

        def json(self):
            return self._payload

    class Session:
        def __init__(self, responses):
            self.responses, self.calls = list(responses), []

        def get(self, url, headers=None, timeout=None):
            self.calls.append((url, headers))
            response = self.responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response

    session = Session([Response(200, {"data": [{"cik": 1}]})])
    client = SecFramesClient(UA, session=session, sleep=lambda s: None)
    assert client.frame("Revenues", "USD", "CY2026Q3") == [{"cik": 1}]
    url, headers = session.calls[0]
    assert url.endswith("/us-gaap/Revenues/USD/CY2026Q3.json") and headers["User-Agent"] == UA
    assert SecFramesClient(UA, session=Session([Response(404)])).frame("R", "USD", "CY2030Q1") == []
    retried = Session([requests.Timeout("t"), Response(429), Response(200, {"0": {"cik_str": 7, "ticker": "abc"}})])
    assert SecFramesClient(UA, session=retried, sleep=lambda s: None).company_tickers() == [(7, "ABC")]
    for responses in ([Response(403)], [Response(200, {"nodata": 1})], [Response(503)] * 3):
        with pytest.raises(SecError):
            SecFramesClient(UA, session=Session(responses), sleep=lambda s: None).frame("R", "USD", "P")


def test_task_skips_without_user_agent_and_invalidates(factory, monkeypatch):
    from app.tasks import us_fundamentals_tasks as tasks

    run = tasks.refresh_us_sec_growth.__wrapped__.__wrapped__
    monkeypatch.setattr(tasks, "get_sec_frames_client", lambda: None)
    assert run(None, market="US")["reason_codes"] == ["sec_user_agent_missing"]
    with pytest.raises(ValueError):
        run(None, market="TW")

    invalidated = []

    class Cache:
        def invalidate_symbols(self, symbols, market=None):
            invalidated.append((tuple(symbols), market))

    monkeypatch.setattr(tasks, "get_sec_frames_client", lambda: FakeSec())
    monkeypatch.setattr(tasks, "SessionLocal", factory)
    monkeypatch.setattr(tasks, "get_fundamentals_cache", lambda: Cache())
    summary = run(None, market="US")
    assert summary["derived"] == 2 and invalidated == [(("AAPL",), "US")]


def test_beat_entry_needs_a_real_user_agent(monkeypatch):
    from app.celery_app import _build_cache_warmup_beat_schedule, settings

    monkeypatch.setattr(settings, "sec_user_agent", "StockScanner/1.0 (contact@example.com)")
    assert "us-sec-growth-refresh" not in _build_cache_warmup_beat_schedule(["US"])
    monkeypatch.setattr(settings, "sec_user_agent", UA)
    entry = _build_cache_warmup_beat_schedule(["US"])["us-sec-growth-refresh"]
    assert entry["kwargs"] == {"market": "US"} and entry["options"]["queue"] == "data_fetch_us"
    assert "us-sec-growth-refresh" not in _build_cache_warmup_beat_schedule(["TW"])


def test_migration_matches_models_and_downgrades():
    engine = sa.create_engine("sqlite://")
    metadata = sa.MetaData()
    for model in (UsSecFact, UsSecFrameFetch, UsDerivedGrowth, UsFinnhubMetrics):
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
    assert (module.revision, module.down_revision) == ("20261222_0096", "20261222_0095")
    assert [d for d in diff if d[0] != "modify_default"] == []
    assert not tables & {"us_sec_facts", "us_sec_frame_fetches", "us_derived_growth", "us_finnhub_metrics"}


# ------------------------------------------------------------------ Finnhub

from app.services import us_finnhub_metrics_service as fh  # noqa: E402
from app.services.finnhub_client import FinnhubClient, FinnhubError, FinnhubQuotaError  # noqa: E402

AAPL_METRIC = {"peTTM": 37.47, "pbQuarterly": 44.06, "roeTTM": 127.61, "grossMarginTTM": 48.79,
               "totalDebt/totalEquityQuarterly": 0.7147, "currentDividendYieldTTM": 0.3174,
               "pfcfShareTTM": 36.4042, "beta": None, "52WeekHigh": "nan"}


class FakeFinnhub:
    def __init__(self, responses):
        self.responses, self.calls = responses, []

    def metrics(self, symbol):
        self.calls.append(symbol)
        response = self.responses.get(symbol, {})
        if isinstance(response, Exception):
            raise response
        return response


def _add_common(db, symbol, common=True):
    db.add(StockUniverse(symbol=symbol, market="US", exchange="XNYS", is_active=True,
                         is_common_stock=common, currency="USD", timezone="America/New_York"))


def test_finnhub_map_units_and_skip_bad_values():
    mapped = fh.map_metrics(AAPL_METRIC)
    assert mapped == {"pe_ratio": 37.47, "price_to_book": 44.06, "roe": 127.61, "gross_margin": 48.79,
                      "debt_to_equity": 0.7147, "dividend_yield": 0.3174, "price_to_fcf": 36.4042}


def test_finnhub_run_fills_only_empty_fields(factory):
    db = factory()
    _add_common(db, "SPY", common=False)
    db.add(StockFundamental(symbol="MSFT", pe_ratio=30.0, field_provenance={"pe_ratio": "yfinance"}))
    db.commit()
    client = FakeFinnhub({"AAPL": AAPL_METRIC, "MSFT": {"peTTM": 35.0, "roeTTM": 30.0}})
    result = fh.UsFinnhubMetricsService(client, clock=lambda: NOW).run(db, 10)
    assert "SPY" not in client.calls
    assert result.summary() == {"status": "ok", "requested": 2, "fetched": 2, "empty": 0,
                                "failed": 0, "quota_exhausted": False, "changed": 2}
    aapl = db.query(StockFundamental).filter_by(symbol="AAPL").one()
    # AAPL's own ROE (1.5, from the provider) stays; empty fields fill.
    assert (aapl.roe, aapl.pe_ratio, aapl.gross_margin) == (1.5, 37.47, 48.79)
    assert aapl.field_provenance["pe_ratio"] == "finnhub" and aapl.field_provenance["roe"] == "yfinance"
    msft = db.query(StockFundamental).filter_by(symbol="MSFT").one()
    assert (msft.pe_ratio, msft.roe) == (30.0, 30.0)

    # A later Finnhub figure replaces the earlier Finnhub fill.
    later = NOW + timedelta(days=8)
    fh.UsFinnhubMetricsService(FakeFinnhub({"AAPL": {"peTTM": 40.0}, "MSFT": {}}),
                               clock=lambda: later).run(db, 10)
    assert db.query(StockFundamental).filter_by(symbol="AAPL").one().pe_ratio == 40.0
    assert db.get(UsFinnhubMetrics, "MSFT").status == "empty"


def test_finnhub_selection_quota_and_errors(factory):
    db = factory()
    db.add(UsFinnhubMetrics(symbol="AAPL", fetched_at=NOW - timedelta(days=8), status="ok", metrics={}))
    db.add(UsFinnhubMetrics(symbol="MSFT", fetched_at=NOW - timedelta(hours=1), status="error"))
    _add_common(db, "NVDA")
    db.commit()
    service = fh.UsFinnhubMetricsService(FakeFinnhub({}), clock=lambda: NOW)
    assert service.select_symbols(db, 10) == ["NVDA", "AAPL"]
    quota = FakeFinnhub({"NVDA": FinnhubQuotaError("429")})
    result = fh.UsFinnhubMetricsService(quota, clock=lambda: NOW).run(db, 10)
    assert result.status == "quota_exhausted" and quota.calls == ["NVDA"]
    failing = FakeFinnhub({"NVDA": FinnhubError("HTTP 500")})
    assert fh.UsFinnhubMetricsService(failing, clock=lambda: NOW).run(db, 10).failed == 1
    assert db.get(UsFinnhubMetrics, "NVDA").status == "error"


def test_provider_write_takes_finnhub_fill(factory):
    from app.services.fundamentals_cache_service import FundamentalsCacheService

    db = factory()
    db.add(UsFinnhubMetrics(symbol="AAPL", fetched_at=datetime.now(timezone.utc), status="ok",
                            metrics={"roic": 70.12, "roe": 127.6}))
    db.add(UsFinnhubMetrics(symbol="MSFT", fetched_at=datetime.now(timezone.utc) - timedelta(days=40),
                            status="ok", metrics={"roic": 20.0}))
    db.commit()
    service = FundamentalsCacheService(redis_client=None, session_factory=factory)
    prepared, _ = service._prepare_for_storage("AAPL", {"roe": 140.0, "roic": None}, "US")
    assert (prepared["roe"], prepared["roic"]) == (140.0, 70.12)
    assert prepared["field_provenance"].get("roic") == "finnhub"
    stale, _ = service._prepare_for_storage("MSFT", {"roic": None}, "US")
    assert stale.get("roic") is None


def test_finnhub_client_header_and_errors():
    class Response:
        def __init__(self, status, payload=None):
            self.status_code, self._payload = status, payload

        def json(self):
            return self._payload

    class Session:
        def __init__(self, responses):
            self.responses, self.calls = list(responses), []

        def get(self, url, params=None, headers=None, timeout=None):
            self.calls.append((url, params, headers))
            response = self.responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response

    session = Session([Response(200, {"metric": {"peTTM": 1}})])
    assert FinnhubClient("k3y", session=session).metrics("AAPL") == {"peTTM": 1}
    url, params, headers = session.calls[0]
    assert headers["X-Finnhub-Token"] == "k3y" and "k3y" not in url + str(params)
    assert FinnhubClient("k", session=Session([Response(200, {"metric": []})])).metrics("X") == {}
    with pytest.raises(FinnhubQuotaError):
        FinnhubClient("k", session=Session([Response(429)])).metrics("X")
    for responses in ([Response(401)], [requests.Timeout("t"), Response(502), Response(502)]):
        with pytest.raises(FinnhubError):
            FinnhubClient("k", session=Session(responses), sleep=lambda s: None).metrics("X")
    with pytest.raises(ValueError):
        FinnhubClient("")


def test_finnhub_task_and_beat(factory, monkeypatch):
    from app.celery_app import _build_cache_warmup_beat_schedule, settings
    from app.tasks import us_fundamentals_tasks as tasks

    run = tasks.refresh_us_finnhub_metrics.__wrapped__.__wrapped__
    monkeypatch.setattr(tasks, "get_finnhub_client", lambda: None)
    assert run(None, market="US")["reason_codes"] == ["finnhub_key_missing"]

    monkeypatch.setattr(settings, "finnhub_api_key", "")
    assert "us-finnhub-metrics-refresh" not in _build_cache_warmup_beat_schedule(["US"])
    monkeypatch.setattr(settings, "finnhub_api_key", "x")
    entry = _build_cache_warmup_beat_schedule(["US"])["us-finnhub-metrics-refresh"]
    assert entry["options"]["queue"] == "data_fetch_us"
    assert 16 not in entry["schedule"].hour and 20 in entry["schedule"].hour
