"""Screening strategies: definitions, evaluation, storage, API-facing service and MCP tools."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.domain.scanning.filter_expression_evaluator import evaluate_expression
from app.domain.strategies.builtin import BUILTIN_BY_KEY, BUILTIN_STRATEGIES
from app.domain.strategies.model import (
    StrategyDefinitionError,
    apply_condition_patches,
    compile_expression,
    evaluate_definition,
    parse_definition,
)
from app.infra.db.models.feature_store import FeatureRun, FeatureRunPointer, StockFeatureDaily
from app.interfaces.mcp.market_copilot import MarketCopilotService
from app.models.screening_strategy import ScreeningStrategy
from app.services.screening_strategy_service import (
    ScreeningStrategyService,
    StrategyConflict,
    StrategyNotFound,
)
from tests.helpers.mcp_fixture import create_mcp_test_session_factory, seed_market_copilot_data


def _definition(*conditions, sort=None):
    out = {"version": 1, "conditions": list(conditions)}
    if sort is not None:
        out["sort"] = sort
    return out


def _cond(cid, *rules, role="required", match="all", enabled=True):
    return {"id": cid, "label": cid, "role": role, "match": match, "enabled": enabled, "rules": list(rules)}


# -- built-ins -------------------------------------------------------------


def test_builtins_parse_and_compile():
    assert [item["key"] for item in BUILTIN_STRATEGIES] == [
        "canslim", "minervini", "momentum", "trend_following",
        "breakout", "volume_surge", "value", "growth",
        "preset_a_us_trend", "preset_b_tw_trend",
    ]
    for item in BUILTIN_STRATEGIES:
        definition = parse_definition(item["definition"])
        assert any(c.role == "required" for c in definition.conditions), item["key"]
        compile_expression(definition)
        # A round trip through to_dict is stable, so a stored copy compares equal.
        assert parse_definition(definition.to_dict()).to_dict() == definition.to_dict()


@pytest.mark.parametrize("key", ["canslim", "growth"])
def test_growth_conditions_require_a_reliable_base(key):
    """Phase 3 decision: low- or negative-base growth is kept but excluded by default."""
    definition = parse_definition(BUILTIN_BY_KEY[key]["definition"])
    required_fields = {
        rule.field for c in definition.conditions if c.role == "required" for rule in c.rules
    }
    assert {"eps_growth_qq", "eps_growth_qq_reliable"} <= required_fields


# -- parsing ---------------------------------------------------------------


@pytest.mark.parametrize(
    "conditions, message",
    [
        ([_cond("a", {"field": "no_such_field", "min": 1})], "unknown field"),
        ([_cond("a", {"field": "rs_rating", "equals": True})], "not a boolean field"),
        ([_cond("a", {"field": "breakout_20d", "min": 1})], "not a range field"),
        ([_cond("a", {"field": "rs_rating", "min": 90, "max": 10})], "min cannot exceed max"),
        ([_cond("a", {"field": "rs_rating"})], "a rule sets"),
        ([_cond("a", {"field": "rs_rating", "min": True})], "must be a number"),
        ([_cond("a", {"field": "rs_rating", "min": float("nan")})], "finite"),
        ([_cond("a", {"field": "gics_sector", "in": []})], "non-empty list"),
        ([_cond("a", {"field": "rs_rating", "min": 1}), _cond("a", {"field": "rs_rating", "min": 2})], "Duplicate"),
        ([_cond("a", {"field": "rs_rating", "min": 1}, role="maybe")], "role"),
        ([_cond("a", {"field": "tw_trading_restricted", "min": 1})], "true or false only"),
        ([_cond("a", {"field": "tw_trading_restricted", "equals": True})], "equals false"),
        ([_cond("a", {"field": "tw_trading_restricted", "equals": False}, {"field": "rs_rating", "min": 1}, match="any")], "one rule"),
        ([_cond("a", {"field": ["rs_rating"], "min": 1})], "unknown field"),
        # A display-only percentile the scan query cannot filter on.
        ([_cond("a", {"field": "pct_day", "min": 90})], "not a range field"),
        ([], "non-empty"),
    ],
)
def test_malformed_definitions_are_rejected(conditions, message):
    with pytest.raises(StrategyDefinitionError, match=message):
        parse_definition(_definition(*conditions))


def test_unsortable_sort_field_is_rejected():
    with pytest.raises(StrategyDefinitionError, match="not sortable"):
        parse_definition(_definition(_cond("a", {"field": "rs_rating", "min": 1}), sort={"field": "symbol_x"}))


def test_too_many_any_groups_hit_the_scan_expression_limit():
    conditions = [
        _cond(f"g{i}", {"field": "rs_rating", "min": i}, {"field": "perf_3m", "min": i}, match="any")
        for i in range(9)
    ]
    with pytest.raises(StrategyDefinitionError, match="at most 8"):
        parse_definition(_definition(*conditions))


# -- compile and evaluate ---------------------------------------------------


_MIXED = _definition(
    _cond("rs", {"field": "rs_rating", "min": 80}),
    _cond("brk", {"field": "breakout_20d", "equals": True}, {"field": "breakout_55d", "equals": True}, match="any"),
    _cond("off", {"field": "perf_3m", "min": 1000}, enabled=False),
    _cond("eps", {"field": "eps_growth_qq", "min": 25}, role="bonus"),
    _cond("hot", {"field": "rsi_14", "min": 80}, role="risk"),
)


def test_compile_keeps_enabled_required_conditions_only():
    expression = compile_expression(parse_definition(_MIXED))
    assert [c.field for c in expression.required_conditions] == ["rs_rating"]
    assert [g.id for g in expression.groups] == ["brk"]
    assert expression.group_join.value == "all"


@pytest.mark.parametrize(
    "row",
    [
        {"rs_rating": 85, "breakout_20d": False, "breakout_55d": True},
        {"rs_rating": 85, "breakout_20d": False, "breakout_55d": False},
        {"rs_rating": 70, "breakout_20d": True},
        {"rs_rating": None, "breakout_20d": True},
        {"rs_rating": 99},
    ],
)
def test_the_compiled_cut_agrees_with_the_required_results(row):
    definition = parse_definition(_MIXED)
    results = evaluate_definition(row, definition)
    required_pass = all(r.status == "pass" for r in results if r.role == "required")
    assert evaluate_expression(row, compile_expression(definition)) is required_pass


def test_results_tell_missing_from_fail_and_flag_risk():
    definition = parse_definition(_MIXED)
    row = {"rs_rating": 90, "breakout_20d": None, "breakout_55d": True, "eps_growth_qq": None, "rsi_14": 85}
    by_id = {r.id: r for r in evaluate_definition(row, definition)}

    assert "off" not in by_id  # disabled conditions are not evaluated
    assert by_id["rs"].status == "pass"
    assert by_id["brk"].status == "pass"  # any: one rule passing is enough
    assert by_id["eps"].status == "missing"
    assert by_id["hot"].status == "pass"  # a passing risk condition is a risk note
    assert by_id["rs"].values == {"rs_rating": 90}

    row = {"rs_rating": 50, "breakout_20d": None, "breakout_55d": False, "eps_growth_qq": 10, "rsi_14": 50}
    by_id = {r.id: r for r in evaluate_definition(row, definition)}
    assert by_id["rs"].status == "fail"
    assert by_id["brk"].status == "missing"  # any: no pass, one missing
    assert by_id["eps"].status == "fail"
    assert by_id["hot"].status == "fail"


def test_all_match_reports_fail_before_missing():
    definition = parse_definition(
        _definition(_cond("c", {"field": "eps_growth_qq", "min": 25}, {"field": "eps_growth_qq_reliable", "equals": True}))
    )
    (fail,) = evaluate_definition({"eps_growth_qq": 10}, definition)
    (missing,) = evaluate_definition({"eps_growth_qq": 30}, definition)
    (flagged,) = evaluate_definition({"eps_growth_qq": 3000, "eps_growth_qq_reliable": False}, definition)
    assert (fail.status, missing.status, flagged.status) == ("fail", "missing", "fail")


def test_alias_fields_read_the_value_the_query_filters_on():
    definition = parse_definition(_definition(_cond("v", {"field": "listing_aware_volume", "min": 100})))
    (result,) = evaluate_definition({"volume": 500}, definition)
    assert (result.status, result.values) == ("pass", {"listing_aware_volume": 500})


def test_volume_surge_needs_an_up_close_not_a_flat_one():
    definition = parse_definition(BUILTIN_BY_KEY["volume_surge"]["definition"])
    status = lambda change: {  # noqa: E731
        r.id: r.status for r in evaluate_definition({"price_change_1d": change}, definition)
    }["up_day"]
    assert (status(0.0), status(0.5)) == ("fail", "pass")


# -- patches ---------------------------------------------------------------


def test_condition_patches_toggle_and_rethreshold():
    patched = apply_condition_patches(
        _MIXED,
        [
            {"id": "off", "enabled": True},
            {"id": "rs", "rules": [{"field": "rs_rating", "min": 90}]},
            {"id": "eps", "role": "required"},
        ],
    )
    by_id = {c["id"]: c for c in patched["conditions"]}
    assert by_id["off"]["enabled"] is True
    assert by_id["rs"]["rules"] == [{"field": "rs_rating", "min": 90}]
    assert by_id["eps"]["role"] == "required"
    assert _MIXED["conditions"][0]["rules"] == [{"field": "rs_rating", "min": 80}]  # input untouched


@pytest.mark.parametrize(
    "patch, message",
    [
        ({"id": "nope", "enabled": False}, "no condition"),
        ({"id": "rs", "colour": "red"}, "unknown keys"),
        ({"id": "rs", "rules": [{"field": "rs_rating", "min": "high"}]}, "number"),
    ],
)
def test_bad_patches_are_rejected(patch, message):
    with pytest.raises(StrategyDefinitionError, match=message):
        apply_condition_patches(_MIXED, [patch])


# -- service ---------------------------------------------------------------


@pytest.fixture()
def session():
    engine = sa.create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    ScreeningStrategy.__table__.create(bind=engine)
    with sessionmaker(bind=engine, expire_on_commit=False)() as db:
        yield db


def test_builtins_are_seeded_once_and_edits_survive(session):
    service = ScreeningStrategyService(session)
    assert service.ensure_builtins() == len(BUILTIN_STRATEGIES)
    assert service.ensure_builtins() == 0

    service.update("momentum", fields={"condition_patches": [{"id": "perf_3m", "enabled": False}]})
    session.query(ScreeningStrategy).filter_by(key="value").delete()
    session.commit()
    assert service.ensure_builtins() == 1  # a deleted built-in comes back

    record = service.get("momentum")
    assert record.modified_from_builtin is True
    perf = next(c for c in record.definition["conditions"] if c["id"] == "perf_3m")
    assert perf["enabled"] is False
    assert service.get("value").modified_from_builtin is False


def test_reset_restores_the_shipped_definition(session):
    service = ScreeningStrategyService(session)
    service.update("growth", fields={"name": "Mine", "sort": {"field": "rs_rating", "order": "asc"}})
    record = service.reset("growth")
    assert record.name == "Growth"
    assert record.definition == parse_definition(BUILTIN_BY_KEY["growth"]["definition"]).to_dict()
    assert record.modified_from_builtin is False


def test_custom_strategies_can_be_created_and_deleted(session):
    service = ScreeningStrategyService(session)
    definition = _definition(_cond("rs", {"field": "rs_rating", "min": 90}))
    record = service.create(key="tw_leaders", name="TW leaders", market="tw", definition=definition)
    assert (record.market, record.is_builtin) == ("TW", False)

    with pytest.raises(StrategyConflict):
        service.create(key="tw_leaders", name="again", definition=definition)
    with pytest.raises(StrategyConflict):
        service.create(key="canslim", name="clash", definition=definition)
    with pytest.raises(StrategyDefinitionError):
        service.create(key="Bad Key", name="x", definition=definition)
    with pytest.raises(StrategyConflict, match="built in"):
        service.delete("canslim")
    with pytest.raises(StrategyConflict, match="not built in"):
        service.reset("tw_leaders")

    service.delete("tw_leaders")
    with pytest.raises(StrategyNotFound):
        service.get("tw_leaders")


def test_update_rejects_invalid_changes_without_writing(session):
    service = ScreeningStrategyService(session)
    before = service.get("breakout").definition
    with pytest.raises(StrategyDefinitionError):
        service.update("breakout", fields={"condition_patches": [{"id": "volume", "rules": []}]})
    with pytest.raises(StrategyDefinitionError):
        service.update("breakout", fields={"definition": before, "condition_patches": []})
    with pytest.raises(StrategyDefinitionError):
        service.update("breakout", fields={"owner": "me"})
    session.rollback()
    assert service.get("breakout").definition == before


# -- migration -------------------------------------------------------------


def test_migration_creates_and_drops_the_table():
    from alembic.operations import Operations
    from alembic.runtime.migration import MigrationContext

    path = Path(__file__).resolve().parents[2] / "alembic" / "versions" / "20261223_0098_screening_strategies.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        module.op = Operations(MigrationContext.configure(connection))
        module.upgrade()
        inspector = sa.inspect(connection)
        columns = {c["name"] for c in inspector.get_columns("screening_strategies")}
        indexes = {i["name"]: i["unique"] for i in inspector.get_indexes("screening_strategies")}
        module.downgrade()
        tables_after = sa.inspect(connection).get_table_names()

    assert (module.revision, module.down_revision) == ("20261223_0098", "20261222_0097")
    assert {c.name for c in ScreeningStrategy.__table__.columns} == columns
    assert indexes == {"ix_screening_strategies_key": 1}
    assert "screening_strategies" not in tables_after


# -- MCP -------------------------------------------------------------------


@pytest.fixture()
def mcp_factory():
    factory, engine = create_mcp_test_session_factory()
    ScreeningStrategy.__table__.create(bind=engine)
    seed_market_copilot_data(factory)
    with factory() as db:
        db.get(FeatureRun, 2).config_json = {
            "market": "US", "universe_type": "market", "universe": {"market": "US"},
        }
        db.add(FeatureRunPointer(key="latest_published_market:US", run_id=2))
        ScreeningStrategyService(db).create(
            key="leaders",
            name="Leaders",
            definition=_definition(
                _cond("rs", {"field": "rs_rating", "min": 90}),
                _cond("eps", {"field": "eps_growth_qq", "min": 30}, role="bonus"),
                _cond("rsi", {"field": "rsi_14", "min": 50}, role="bonus"),
                _cond("top", {"field": "rs_rating", "min": 95}, role="risk"),
                sort={"field": "rs_rating", "order": "desc"},
            ),
        )
    return factory


def _service(factory, *, writes=False):
    return MarketCopilotService(
        factory,
        SimpleNamespace(
            mcp_watchlist_writes_enabled=False,
            mcp_strategy_writes_enabled=writes,
            mcp_server_name="stockscreen-market-copilot",
        ),
    )


def _payload(result):
    assert result.get("isError") is not True, result
    return result["structuredContent"]


def test_run_strategy_reports_each_condition(mcp_factory):
    payload = _payload(_service(mcp_factory).call_tool("run_strategy", {"strategy": "leaders", "market": "us"}))

    assert payload["matched_total"] == 4
    assert [c["symbol"] for c in payload["candidates"]][0] == "NVDA"
    assert {c["symbol"] for c in payload["candidates"]} == {"NVDA", "MSFT", "AVGO", "PANW"}
    nvda = payload["candidates"][0]
    statuses = {c["id"]: c["status"] for c in nvda["conditions"]}
    assert statuses == {"rs": "pass", "eps": "pass", "rsi": "missing", "top": "pass"}
    assert nvda["bonus_passed"] == 1 and nvda["bonus_total"] == 2
    assert nvda["risk_notes"] == ["top"]
    assert nvda["missing_conditions"] == ["rsi"]
    assert payload["run"]["id"] == 2
    assert "not a buy or sell recommendation" in payload["notice"]


# details_json as the scan stores it; the 52-week keys differ from the API names.
_STRONG_DETAILS = {
    "canslim_score": 90, "minervini_score": 90, "passes_template": True, "ma_alignment": True,
    "rs_rating": 95, "perf_3m": 30, "from_52w_high_pct": 5, "above_52w_low_pct": 60,
    "eps_growth_qq": 40, "eps_growth_qq_reliable": True,
    "sales_growth_qq": 30, "sales_growth_qq_reliable": True,
    "sma_50_distance": 5, "sma_50_slope_20d": 2, "sma_200_slope_20d": 1,
    "sma_stack_bullish": True, "adx_14": 30, "di_spread_14": 10,
    "breakout_20d": True, "breakout_55d": False, "volume_surge": 2.5, "price_change_1d": 3,
    "pe_ratio": 12, "price_to_book": 2, "roe": 20,
    "bar_count": 500, "traded_value_20d": 90_000_000, "ibd_group_rank": 10,
    "volume_ratio_20_50": 1.3, "macd_hist": 0.5,
}


@pytest.mark.parametrize("key", [item["key"] for item in BUILTIN_STRATEGIES if item["market"] != "TW"])
def test_each_builtin_selects_a_strong_stored_row_and_only_that_row(mcp_factory, key):
    with mcp_factory() as db:
        row = db.query(StockFeatureDaily).filter_by(run_id=2, symbol="NVDA").one()
        row.details_json = {**row.details_json, **_STRONG_DETAILS}
        db.commit()

    payload = _payload(_service(mcp_factory).call_tool("run_strategy", {"strategy": key, "market": "US"}))

    assert [c["symbol"] for c in payload["candidates"]] == ["NVDA"]
    required = [c for c in payload["candidates"][0]["conditions"] if c["role"] == "required"]
    assert required and all(c["status"] == "pass" for c in required)


@pytest.mark.parametrize("limit", [1, 99, 100, 101, 150, 200])
def test_every_allowed_limit_returns_that_many_rows_in_order(mcp_factory, limit):
    with mcp_factory() as db:
        base = db.query(StockFeatureDaily).filter_by(run_id=2, symbol="NVDA").one()
        db.add_all([
            StockFeatureDaily(
                run_id=2, symbol=f"X{i:03d}", as_of_date=base.as_of_date, composite_score=80,
                overall_rating=4, passes_count=1,
                details_json={**base.details_json, "symbol": f"X{i:03d}", "rs_rating": 91 + i / 1000},
            )
            for i in range(180)
        ])
        db.commit()

    payload = _payload(_service(mcp_factory).call_tool(
        "run_strategy", {"strategy": "leaders", "market": "US", "limit": limit}
    ))

    ratings = [c["values"]["rs_rating"] for c in payload["candidates"]]
    assert payload["matched_total"] == 184
    assert len(ratings) == min(limit, 184)
    assert len({c["symbol"] for c in payload["candidates"]}) == len(ratings)
    assert ratings == sorted(ratings, reverse=True)


def test_disabling_a_required_condition_widens_the_cut(mcp_factory):
    with mcp_factory() as db:
        ScreeningStrategyService(db).update(
            "leaders", fields={"condition_patches": [{"id": "rs", "enabled": False}]}
        )
    payload = _payload(_service(mcp_factory).call_tool("run_strategy", {"strategy": "leaders", "market": "US"}))
    assert payload["matched_total"] == 5
    assert payload["disabled_conditions"] == ["rs"]


def test_run_strategy_fails_closed_without_a_market_run(mcp_factory):
    result = _service(mcp_factory).call_tool("run_strategy", {"strategy": "leaders", "market": "TW"})
    assert result["structuredContent"]["error"]["code"] == "market_run_unavailable"


def test_market_bound_strategy_refuses_another_market(mcp_factory):
    with mcp_factory() as db:
        ScreeningStrategyService(db).update("leaders", fields={"market": "TW"})
    result = _service(mcp_factory).call_tool("run_strategy", {"strategy": "leaders", "market": "US"})
    assert result["structuredContent"]["error"]["code"] == "invalid_arguments"


def test_unknown_strategy_is_an_argument_error(mcp_factory):
    result = _service(mcp_factory).call_tool("run_strategy", {"strategy": "nope", "market": "US"})
    assert result["structuredContent"]["error"]["code"] == "invalid_arguments"


def test_update_strategy_is_off_unless_enabled(mcp_factory):
    args = {"strategy": "leaders", "condition_patches": [{"id": "rs", "enabled": False}]}
    payload = _payload(_service(mcp_factory).call_tool("update_strategy", args))
    assert payload["writes_enabled"] is False
    with mcp_factory() as db:
        assert ScreeningStrategyService(db).get("leaders").definition["conditions"][0]["enabled"] is True

    payload = _payload(_service(mcp_factory, writes=True).call_tool("update_strategy", args))
    assert payload["strategy"]["conditions"][0]["enabled"] is False


def test_update_strategy_resets_a_builtin(mcp_factory):
    service = _service(mcp_factory, writes=True)
    _payload(service.call_tool(
        "update_strategy", {"strategy": "value", "sort_field": "price_to_book", "sort_order": "asc"}
    ))
    payload = _payload(service.call_tool("update_strategy", {"strategy": "value", "reset": True}))
    assert payload["strategy"]["sort"] == {"field": "pe_ratio", "order": "asc"}
    assert payload["strategy"]["modified_from_builtin"] is False


def test_list_strategies_includes_builtins_and_custom(mcp_factory):
    payload = _payload(_service(mcp_factory).call_tool("list_strategies", {}))
    keys = [s["key"] for s in payload["strategies"]]
    assert keys[:10] == [item["key"] for item in BUILTIN_STRATEGIES]
    assert "leaders" in keys
