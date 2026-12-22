"""Research-priority order, data provenance, completeness and risk notes of a strategy run."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import app.services.screening_strategy_service as strategy_service
from app.infra.db.models.feature_store import FeatureRun, FeatureRunPointer, StockFeatureDaily
from app.interfaces.mcp.market_copilot import MarketCopilotService
from app.models.screening_strategy import ScreeningStrategy
from app.models.stock import StockFundamental, StockPrice
from app.models.stock_universe import StockUniverse
from app.services.screening_strategy_service import ScreeningStrategyService
from app.services.strategy_candidate_report import completeness, data_risk_notes
from tests.helpers.mcp_fixture import _details, create_mcp_test_session_factory

DAY = date(2026, 12, 22)
PUBLISHED = datetime(2026, 12, 22, 22, 0, tzinfo=timezone.utc)


def _cond(cid, field, minimum, role="required"):
    return {"id": cid, "label": cid, "role": role, "rules": [{"field": field, "min": minimum}]}


def _row(symbol, rs, **extra):
    details = _details(symbol, 80.0, "Buy", 2, rs, "Semiconductors", 50.0, 1, 1, 10.0, 10.0)
    return StockFeatureDaily(
        run_id=9, symbol=symbol, as_of_date=DAY, composite_score=80, overall_rating=4, passes_count=1,
        details_json={**details, "data_status": "complete", "history_bars": 480, **extra},
    )


@pytest.fixture()
def run():
    factory, engine = create_mcp_test_session_factory()
    ScreeningStrategy.__table__.create(bind=engine)

    def seed(rows, *, conditions=None, extra=()):
        with factory() as db:
            db.add(FeatureRun(
                id=9, as_of_date=DAY, run_type="daily_snapshot", status="published", published_at=PUBLISHED,
                config_json={"market": "US", "universe_type": "market", "universe": {"market": "US"}},
            ))
            db.add(FeatureRunPointer(key="latest_published_market:US", run_id=9))
            db.add_all([StockUniverse(symbol=r.symbol, name=f"{r.symbol} Inc.", market="US", exchange="NASDAQ",
                                      is_active=True, status="active", source="t") for r in rows])
            db.add_all([*rows, *extra])
            ScreeningStrategyService(db).create(key="s", name="S", definition={
                "sort": {"field": "rs_rating", "order": "desc"},
                "conditions": conditions or [
                    _cond("rs", "rs_rating", 70),
                    _cond("eps", "eps_growth_qq", 25, "bonus"),
                    _cond("rsi", "rsi_14", 50, "bonus"),
                    _cond("hot", "rsi_14", 80, "risk"),
                ],
            })

        def call(**args):
            copilot = MarketCopilotService(factory, SimpleNamespace(mcp_server_name="t"))
            result = copilot.call_tool("run_strategy", {"strategy": "s", "market": "US", **args})
            assert result.get("isError") is not True, result
            return result["structuredContent"]

        return call

    return seed


def test_order_is_bonus_passes_then_the_strategy_sort(run):
    call = run([
        _row("NONE", 99, eps_growth_qq=5, rsi_14=40),
        _row("HOT", 71, eps_growth_qq=30, rsi_14=85),
        _row("BOTH", 80, eps_growth_qq=30, rsi_14=60),
        _row("ONEB", 75, eps_growth_qq=30, rsi_14=None),
        _row("ONEA", 90, eps_growth_qq=5, rsi_14=60),
    ])
    payload = call()

    # HOT keeps its place: a risk note informs, it does not lower the priority.
    assert [(c["priority_rank"], c["symbol"]) for c in payload["candidates"]] == [
        (1, "BOTH"), (2, "HOT"), (3, "ONEA"), (4, "ONEB"), (5, "NONE")]
    assert payload["ranking"] == {
        "name": "優先研究", "order": ["bonus conditions passed", "rs_rating desc", "symbol"],
        "considered": 5, "complete": True}
    assert "優先研究" in payload["summary"]
    # The limit cuts the ranked list, not the list the ranking looked at.
    assert [c["symbol"] for c in call(limit=1)["candidates"]] == ["BOTH"]


def test_a_ranking_that_could_not_read_every_match_says_so(run, monkeypatch):
    monkeypatch.setattr(strategy_service, "MAX_RANKED", 2)
    payload = run([_row(f"S{i}", 80 + i, eps_growth_qq=30) for i in range(4)])()
    assert (payload["matched_total"], payload["returned"]) == (4, 2)
    assert payload["ranking"]["considered"] == 2 and payload["ranking"]["complete"] is False


def test_candidate_names_its_data_sources_dates_and_completeness(run):
    def price(symbol, day, source=None):
        return StockPrice(symbol=symbol, date=day, close=50.0, source=source)

    call = run(
        [
            _row("AAA", 90, eps_growth_qq=30, rsi_14=60, fundamental_sources={"eps_growth_qq": "sec_edgar"}),
            _row("OLD", 85, eps_growth_qq=30, eps_growth_qq_reliable=False,
                 growth_quality={"eps_growth_qq": "negative_base", "sales_growth_qq": "low_base"},
                 data_status="insufficient_history"),
        ],
        extra=[
            price("AAA", DAY - timedelta(days=1)), price("AAA", DAY, "twse_openapi"),
            price("AAA", DAY + timedelta(days=1)), price("OLD", DAY - timedelta(days=4)),
            StockFundamental(symbol="AAA", recent_quarter_date="2026-09-30 00:00:00",
                             updated_at=PUBLISHED + timedelta(hours=3)),
        ],
    )
    first, old = call()["candidates"]

    assert (first["company_name"], first["market"], first["industry"], first["close"]) == (
        "AAA Inc.", "US", "Semiconductors", 50.0)
    assert first["data"]["price"] == {"source": "twse_openapi", "date": "2026-12-22", "status": "end_of_day"}
    fundamentals = first["data"]["fundamentals"]
    assert fundamentals["sources"] == {"eps_growth_qq": "sec_edgar"}
    assert fundamentals["latest_quarter"] == "2026-09-30"
    assert fundamentals["updated_since_run"] is True
    assert first["completeness"] == {
        "status": "complete", "conditions_with_data": 4, "conditions_total": 4, "missing_fields": [],
        "price_history": "complete", "price_bars": 480}
    assert first["risk_notes"] == []

    assert old["data"]["price"] == {"source": "yahoo", "date": "2026-12-18", "status": "stale"}
    assert old["data"]["fundamentals"]["updated_since_run"] is None
    assert old["completeness"]["status"] == "partial"
    assert old["completeness"]["missing_fields"] == ["rsi_14"]
    assert old["missing_conditions"] == ["rsi"]
    # Sales growth is flagged too, but this strategy does not read it.
    assert old["risk_notes"] == [
        "Quarterly EPS growth is measured from a loss",
        "Too little price history for some measures",
        "Last price bar is from 2026-12-18, before the run's session",
    ]


def test_conditions_can_be_left_out_without_losing_the_outcome(run):
    call = run([_row("AAA", 90, eps_growth_qq=5)])
    (candidate,) = call(include_conditions=False)["candidates"]
    assert "conditions" not in candidate
    assert (candidate["failed_conditions"], candidate["missing_conditions"]) == (["eps"], ["rsi"])


def test_a_price_that_is_not_stored_is_missing_not_dated(run):
    (candidate,) = run([_row("AAA", 90)])()["candidates"]
    assert candidate["data"]["price"] == {"source": None, "date": None, "status": "missing"}


def test_completeness_needs_both_condition_data_and_price_history():
    ok = {"status": "pass", "values": {"rs_rating": 1}}
    assert completeness({"data_status": "complete"}, [ok])["status"] == "complete"
    assert completeness({"data_status": "insufficient_history"}, [ok])["status"] == "partial"
    assert completeness({}, [ok])["status"] == "partial"


def test_reliability_flag_alone_brings_in_the_growth_note():
    notes = data_risk_notes({"growth_quality": {"sales_growth_yy": "low_base"}},
                            ["sales_growth_yy_reliable"], {}, [])
    assert notes == ["Year-over-year sales growth is measured from a very small base"]


def test_every_restriction_kind_has_a_label():
    from app.services import tw_trading_restriction_service as restrictions

    kinds = [restrictions.ALTERED, restrictions.PERIODIC, restrictions.MANAGED, restrictions.SUSPENDED]
    assert len(data_risk_notes({}, [], {}, [{"kind": kind} for kind in kinds])) == 4
