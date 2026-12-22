"""Store, edit and run screening strategies.

Strategies live in ``screening_strategies``. The built-in set is seeded on
first read (``ensure_builtins``) with insert-if-absent, so a stored edit is
never overwritten and concurrent first reads cannot collide.

``run_strategy`` reads one published feature run: the enabled required
conditions compile to the shared scan ``FilterExpression`` (SQL does the
cut), then every enabled condition is evaluated on each returned row for
per-condition pass/fail/missing, bonus counts and risk notes. Nothing is
fetched from a provider and nothing is recomputed.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.domain.common.query import PageSpec
from app.domain.feature_store.models import FeatureRunDomain
from app.domain.scanning.filter_expression_evaluator import scan_result_values
from app.domain.scanning.filter_expression_model import QuerySpec
from app.domain.strategies.builtin import BUILTIN_BY_KEY, BUILTIN_STRATEGIES
from app.domain.strategies.model import (
    StrategyDefinition,
    StrategyDefinitionError,
    apply_condition_patches,
    compile_expression,
    evaluate_definition,
    parse_definition,
    validate_key,
)
from app.models.screening_strategy import ScreeningStrategy

MAX_RUN_LIMIT = 200
_MAX_NAME_LENGTH = 100
_MAX_DESCRIPTION_LENGTH = 2000
# Row fields every strategy result carries besides the ones its rules read.
_CONTEXT_FIELDS = (
    "company_name",
    "current_price",
    "rs_rating",
    "gics_sector",
    "ibd_industry_group",
    "indicator_as_of",
)


class StrategyNotFound(LookupError):
    pass


class StrategyConflict(ValueError):
    pass


@dataclass(frozen=True)
class StrategyRecord:
    key: str
    name: str
    description: str | None
    market: str | None
    is_builtin: bool
    definition: dict[str, Any]
    modified_from_builtin: bool
    updated_at: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "description": self.description,
            "market": self.market,
            "is_builtin": self.is_builtin,
            "modified_from_builtin": self.modified_from_builtin,
            "definition": self.definition,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


def _normalize_market(market: object) -> str | None:
    if market is None:
        return None
    if not isinstance(market, str) or not market.strip() or len(market.strip()) > 8:
        raise StrategyDefinitionError("market must be a market code such as US or TW, or null")
    return market.strip().upper()


def _text(value: object, where: str, limit: int, *, required: bool) -> str | None:
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value.strip():
        raise StrategyDefinitionError(f"{where} must be a non-empty string")
    if len(value) > limit:
        raise StrategyDefinitionError(f"{where} allows at most {limit} characters")
    return value.strip()


def _builtin_definition(key: str) -> dict[str, Any] | None:
    builtin = BUILTIN_BY_KEY.get(key)
    if builtin is None:
        return None
    return parse_definition(builtin["definition"]).to_dict()


def _record(row: ScreeningStrategy) -> StrategyRecord:
    definition = row.definition if isinstance(row.definition, dict) else {}
    builtin = _builtin_definition(row.key) if row.is_builtin else None
    modified = False
    if builtin is not None:
        reference = BUILTIN_BY_KEY[row.key]
        modified = (
            definition != builtin
            or row.name != reference["name"]
            or row.description != reference["description"]
            or row.market != reference["market"]
        )
    return StrategyRecord(
        key=row.key,
        name=row.name,
        description=row.description,
        market=row.market,
        is_builtin=bool(row.is_builtin),
        definition=deepcopy(definition),
        modified_from_builtin=modified,
        updated_at=row.updated_at,
    )


class ScreeningStrategyService:
    def __init__(self, session: Session) -> None:
        self._session = session

    # -- seeding ---------------------------------------------------------

    def ensure_builtins(self) -> int:
        """Insert built-in strategies whose key is absent; returns how many."""

        existing = set(self._session.scalars(select(ScreeningStrategy.key)))
        missing = [item for item in BUILTIN_STRATEGIES if item["key"] not in existing]
        if not missing:
            return 0
        table = ScreeningStrategy.__table__
        dialect = self._session.get_bind().dialect.name
        if dialect == "postgresql":
            from sqlalchemy.dialects.postgresql import insert
        elif dialect == "sqlite":
            from sqlalchemy.dialects.sqlite import insert
        else:  # pragma: no cover - PostgreSQL is the supported database
            raise RuntimeError(f"Unsupported database dialect {dialect!r}")
        rows = [
            {
                "key": item["key"],
                "name": item["name"],
                "description": item["description"],
                "market": item["market"],
                "is_builtin": True,
                "definition": parse_definition(item["definition"]).to_dict(),
            }
            for item in missing
        ]
        self._session.execute(
            insert(table).values(rows).on_conflict_do_nothing(index_elements=["key"])
        )
        self._session.commit()
        return len(rows)

    # -- reads -----------------------------------------------------------

    def list(self) -> list[StrategyRecord]:
        self.ensure_builtins()
        rows = self._session.scalars(
            select(ScreeningStrategy).order_by(
                ScreeningStrategy.is_builtin.desc(), ScreeningStrategy.id.asc()
            )
        )
        return [_record(row) for row in rows]

    def _row(self, key: str) -> ScreeningStrategy:
        self.ensure_builtins()
        row = self._session.scalars(
            select(ScreeningStrategy).where(ScreeningStrategy.key == key)
        ).first()
        if row is None:
            raise StrategyNotFound(f"Strategy {key!r} was not found")
        return row

    def get(self, key: str) -> StrategyRecord:
        return _record(self._row(key))

    def definition(self, key: str) -> tuple[StrategyRecord, StrategyDefinition]:
        record = self.get(key)
        try:
            return record, parse_definition(record.definition)
        except StrategyDefinitionError as exc:
            raise StrategyDefinitionError(
                f"Stored strategy {key!r} is invalid ({exc}); reset or replace it"
            ) from exc

    # -- writes ----------------------------------------------------------

    def create(
        self,
        *,
        key: str,
        name: str,
        definition: Mapping[str, Any],
        description: str | None = None,
        market: str | None = None,
    ) -> StrategyRecord:
        key = validate_key(key)
        self.ensure_builtins()
        if key in BUILTIN_BY_KEY or self._session.scalars(
            select(ScreeningStrategy.id).where(ScreeningStrategy.key == key)
        ).first() is not None:
            raise StrategyConflict(f"Strategy {key!r} already exists")
        row = ScreeningStrategy(
            key=key,
            name=_text(name, "name", _MAX_NAME_LENGTH, required=True),
            description=_text(description, "description", _MAX_DESCRIPTION_LENGTH, required=False),
            market=_normalize_market(market),
            is_builtin=False,
            definition=parse_definition(definition).to_dict(),
        )
        self._session.add(row)
        self._session.commit()
        self._session.refresh(row)
        return _record(row)

    def update(
        self,
        key: str,
        *,
        fields: Mapping[str, Any],
    ) -> StrategyRecord:
        """Apply any of name, description, market, definition, condition_patches, sort."""

        allowed = {"name", "description", "market", "definition", "condition_patches", "sort"}
        unknown = set(fields) - allowed
        if unknown:
            raise StrategyDefinitionError(f"Unknown update fields {sorted(unknown)}")
        if "definition" in fields and "condition_patches" in fields:
            raise StrategyDefinitionError("Send either definition or condition_patches, not both")
        row = self._row(key)
        definition = deepcopy(row.definition) if isinstance(row.definition, dict) else {}
        if "definition" in fields:
            definition = parse_definition(fields["definition"]).to_dict()
        if "condition_patches" in fields:
            patches = fields["condition_patches"]
            if not isinstance(patches, list):
                raise StrategyDefinitionError("condition_patches must be a list")
            definition = apply_condition_patches(definition, patches)
        if "sort" in fields:
            definition = parse_definition({**definition, "sort": fields["sort"]}).to_dict()
        if "name" in fields:
            row.name = _text(fields["name"], "name", _MAX_NAME_LENGTH, required=True)
        if "description" in fields:
            row.description = _text(
                fields["description"], "description", _MAX_DESCRIPTION_LENGTH, required=False
            )
        if "market" in fields:
            row.market = _normalize_market(fields["market"])
        row.definition = definition
        self._session.commit()
        self._session.refresh(row)
        return _record(row)

    def reset(self, key: str) -> StrategyRecord:
        row = self._row(key)
        builtin = BUILTIN_BY_KEY.get(key)
        if not row.is_builtin or builtin is None:
            raise StrategyConflict(f"Strategy {key!r} is not built in; nothing to reset to")
        row.name = builtin["name"]
        row.description = builtin["description"]
        row.market = builtin["market"]
        row.definition = parse_definition(builtin["definition"]).to_dict()
        self._session.commit()
        self._session.refresh(row)
        return _record(row)

    def delete(self, key: str) -> None:
        row = self._row(key)
        if row.is_builtin:
            raise StrategyConflict(
                f"Strategy {key!r} is built in; disable its conditions or reset it instead"
            )
        self._session.delete(row)
        self._session.commit()


def _risk_notes(results: Iterable[Mapping[str, Any]]) -> list[str]:
    return [r["label"] for r in results if r["role"] == "risk" and r["status"] == "pass"]


def run_strategy(
    uow: Any,
    record: StrategyRecord,
    definition: StrategyDefinition,
    run: FeatureRunDomain,
    *,
    market: str,
    limit: int = 50,
) -> dict[str, Any]:
    """Evaluate a strategy on *market*'s published run; returns a JSON-ready dict."""

    if record.market is not None and record.market != market:
        raise StrategyDefinitionError(
            f"Strategy {record.key!r} is tuned for {record.market}, not {market}"
        )
    if not 1 <= limit <= MAX_RUN_LIMIT:
        raise StrategyDefinitionError(f"limit must be between 1 and {MAX_RUN_LIMIT}")
    expression = compile_expression(definition)
    page = uow.feature_store.query_run_as_scan_results(
        run.id,
        QuerySpec(
            expression=expression,
            sort=definition.sort,
            page=PageSpec(page=1, per_page=limit),
        ),
        include_sparklines=False,
        include_setup_payload=False,
        include_counts=True,
    )
    shown_fields = tuple(dict.fromkeys((*_CONTEXT_FIELDS, *definition.referenced_fields)))
    bonus_total = sum(1 for c in definition.enabled_conditions if c.role == "bonus")
    candidates = []
    for item in page.items:
        row = scan_result_values(item)
        results = [result.to_dict() for result in evaluate_definition(row, definition)]
        considered = [r for r in results if r["role"] != "risk"]
        missing = [r["id"] for r in considered if r["status"] == "missing"]
        candidates.append(
            {
                "symbol": row.get("symbol"),
                "values": {field: row.get(field) for field in shown_fields},
                "bonus_passed": sum(
                    1 for r in results if r["role"] == "bonus" and r["status"] == "pass"
                ),
                "bonus_total": bonus_total,
                "risk_notes": _risk_notes(results),
                "missing_conditions": missing,
                "conditions": results,
                "sources": row.get("fundamental_sources"),
            }
        )
    return {
        "strategy": {"key": record.key, "name": record.name, "market": record.market},
        "run": {
            "id": run.id,
            "as_of_date": run.as_of_date.isoformat(),
            "published_at": run.published_at.isoformat() if run.published_at else None,
        },
        "sort": {"field": definition.sort.field, "order": definition.sort.order.value},
        "market": market,
        "matched_total": page.total,
        "returned": len(candidates),
        "candidates": candidates,
        "disabled_conditions": [c.id for c in definition.conditions if not c.enabled],
        "notice": (
            "A research-priority candidate list from end-of-day data, not a buy or sell "
            "recommendation. Required conditions filter; bonus conditions only annotate; "
            "risk notes flag matched risk conditions."
        ),
    }


__all__ = [
    "MAX_RUN_LIMIT",
    "ScreeningStrategyService",
    "StrategyConflict",
    "StrategyNotFound",
    "StrategyRecord",
    "run_strategy",
]
