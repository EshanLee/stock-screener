"""Screening strategy tools: list, run and (when enabled) edit strategies."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from app.domain.strategies.model import StrategyDefinitionError
from app.services.screening_strategy_service import (
    ScreeningStrategyService,
    StrategyConflict,
    StrategyNotFound,
    run_strategy as run_strategy_on_run,
)

from app.services.strategy_candidate_report import RANKING_NAME

from ..models import ListStrategiesArgs, RunStrategyArgs, ToolEnvelope, UpdateStrategyArgs
from ..run_resolver import resolve_strict_market_run
from .envelope import InvalidToolArguments, citation, envelope, fact

if TYPE_CHECKING:
    from ..market_copilot import MarketCopilotService


def _summary(record: Any) -> dict[str, Any]:
    conditions = record.definition.get("conditions", [])
    return {
        "key": record.key,
        "name": record.name,
        "description": record.description,
        "market": record.market,
        "is_builtin": record.is_builtin,
        "modified_from_builtin": record.modified_from_builtin,
        "sort": record.definition.get("sort"),
        "conditions": [
            {
                "id": c["id"],
                "label": c["label"],
                "role": c["role"],
                "enabled": c["enabled"],
                "match": c["match"],
                "rules": c["rules"],
            }
            for c in conditions
        ],
    }


def list_strategies(copilot: MarketCopilotService, args: ListStrategiesArgs) -> ToolEnvelope:
    with copilot._session_scope() as db:
        records = ScreeningStrategyService(db).list()
    strategies = [_summary(record) for record in records]
    return envelope(
        f"{len(strategies)} screening strategies.",
        facts=[fact("strategy_count", len(strategies), "screening_strategies")],
        citations=[
            citation("screening_strategy", s["name"], f"screening_strategies:{s['key']}")
            for s in strategies[:8]
        ],
        next_actions=["Pass a strategy key and a market to run_strategy."],
        freshness=copilot._freshness(screening_strategies="current"),
        strategies=strategies,
        writes_enabled=bool(getattr(copilot._settings, "mcp_strategy_writes_enabled", False)),
    )


def run_strategy(copilot: MarketCopilotService, args: RunStrategyArgs) -> ToolEnvelope:
    with copilot._session_scope() as db:
        try:
            record, definition = ScreeningStrategyService(db).definition(args.strategy)
        except StrategyNotFound as exc:
            raise InvalidToolArguments(f"{exc}; use list_strategies for keys") from exc
        except StrategyDefinitionError as exc:
            raise InvalidToolArguments(str(exc)) from exc
    with copilot._uow_scope() as uow:
        run = resolve_strict_market_run(uow, args.market)
        try:
            result = run_strategy_on_run(
                uow, record, definition, run, market=args.market, limit=args.limit
            )
        except StrategyDefinitionError as exc:
            raise InvalidToolArguments(str(exc)) from exc
    if not args.include_conditions:
        for candidate in result["candidates"]:
            candidate.pop("conditions", None)
    count = result["returned"]
    next_actions = []
    if not count:
        next_actions.append(
            "No row passed every required condition: relax a threshold or switch a "
            "condition to bonus with update_strategy."
        )
    else:
        next_actions.append("Use explain_symbol or stock_snapshot on a candidate for its full context.")
    return envelope(
        f"{count} of {result['matched_total']} rows in the {args.market} run pass "
        f"{record.name}'s required conditions, in {RANKING_NAME} (research priority) order; "
        "not advice.",
        facts=[
            fact("matched_total", result["matched_total"], "feature_runs", run.as_of_date),
            fact("run_id", run.id, "feature_runs", run.as_of_date),
        ],
        citations=[
            citation("feature_run", f"Feature run {run.id}", f"feature_runs:{run.id}", run.as_of_date),
            citation("screening_strategy", record.name, f"screening_strategies:{record.key}"),
        ],
        next_actions=next_actions,
        freshness=copilot._freshness(
            as_of_date=run.as_of_date,
            feature_run=run.published_at.isoformat() if run.published_at else None,
        ),
        **{key: value for key, value in result.items() if key != "candidates"},
        candidates=result["candidates"],
    )


def update_strategy(copilot: MarketCopilotService, args: UpdateStrategyArgs) -> ToolEnvelope:
    writes_enabled = bool(getattr(copilot._settings, "mcp_strategy_writes_enabled", False))
    if not writes_enabled:
        return envelope(
            "Strategy writes are disabled for this MCP server.",
            facts=[fact("writes_enabled", False, "settings")],
            citations=[],
            next_actions=[
                "Set MCP_STRATEGY_WRITES_ENABLED=true to allow update_strategy, or edit "
                "the strategy through PATCH /api/v1/strategies/{key}."
            ],
            freshness=copilot._freshness(),
            strategy=None,
            writes_enabled=False,
        )
    if args.reset and (args.condition_patches or args.sort_field or args.sort_order):
        raise InvalidToolArguments("reset cannot be combined with other changes")
    with copilot._session_scope() as db:
        service = ScreeningStrategyService(db)
        try:
            if args.reset:
                record = service.reset(args.strategy)
            else:
                fields: dict[str, Any] = {}
                if args.condition_patches:
                    fields["condition_patches"] = [
                        patch.model_dump(exclude_none=True) for patch in args.condition_patches
                    ]
                if args.sort_field or args.sort_order:
                    current = service.get(args.strategy).definition.get("sort") or {}
                    fields["sort"] = {
                        "field": args.sort_field or current.get("field", "composite_score"),
                        "order": args.sort_order or current.get("order", "desc"),
                    }
                if not fields:
                    raise InvalidToolArguments("Nothing to change: pass condition_patches, a sort or reset")
                record = service.update(args.strategy, fields=fields)
        except (StrategyNotFound, StrategyConflict, StrategyDefinitionError) as exc:
            raise InvalidToolArguments(str(exc)) from exc
    return envelope(
        f"Strategy {record.name} {'reset to its shipped definition' if args.reset else 'updated'}.",
        facts=[fact("writes_enabled", True, "settings")],
        citations=[citation("screening_strategy", record.name, f"screening_strategies:{record.key}")],
        next_actions=["Run it with run_strategy to see the effect."],
        freshness=copilot._freshness(screening_strategies="current"),
        strategy=_summary(record),
        writes_enabled=True,
    )
