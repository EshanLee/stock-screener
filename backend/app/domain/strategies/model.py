"""Screening strategies: named, editable sets of conditions over scan-row fields.

A strategy is stored as a JSON definition (see ``parse_definition``)::

    {
      "version": 1,
      "sort": {"field": "rs_rating", "order": "desc"},
      "conditions": [
        {"id": "rs", "label": "RS rating >= 80", "role": "required",
         "enabled": true, "match": "all",
         "rules": [{"field": "rs_rating", "min": 80}]}
      ]
    }

Each condition holds one or more rules on canonical scan-filter fields and a
``match`` of ``all`` or ``any``. A rule is one of

* ``{"field": f, "min": x, "max": y}`` (range; either bound may be omitted),
* ``{"field": f, "equals": true|false}`` (boolean),
* ``{"field": f, "in": [...]}`` or ``{"field": f, "not_in": [...]}`` (categorical).

The ``role`` decides what a condition does:

* ``required``: rows must pass it. Enabled required conditions compile to the
  same ``FilterExpression`` every scan read path uses, so SQL does the cut.
* ``bonus``: never filters; each one passed raises the row's research priority.
* ``risk``: never filters; a row that matches it carries a risk note
  (for example RSI 14 at or above 80, marked as overheated).

``LIVE_FIELDS`` are not on scan rows: the caller looks them up when the
strategy runs and adds them to each row. A required condition on one compiles
to nothing here (see ``excludes_restricted``); the caller leaves those symbols
out of the query.

Missing values follow the filter evaluator's policy: a rule on a null field
does not pass. Per-row results keep "missing" apart from "fail" so a reader
can tell a failed test from absent data.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Literal, Mapping

from app.domain.common.query import (
    BooleanFilter,
    CategoricalFilter,
    FilterMode,
    RangeFilter,
    SortOrder,
    SortSpec,
)
from app.domain.scanning.filter_capabilities import FIELD_CAPABILITIES, SORT_FIELDS
from app.domain.scanning.filter_expression_evaluator import evaluate_condition, row_value
from app.domain.scanning.filter_expression_model import (
    FilterCondition,
    FilterExpression,
    FilterGroup,
    MatchOperator,
)

DEFINITION_VERSION = 1
ROLES = ("required", "bonus", "risk")
MAX_CONDITIONS = 30
MAX_RULES_PER_CONDITION = 10
MAX_LABEL_LENGTH = 120
MAX_NOTE_LENGTH = 500
KEY_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_CONDITION_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")

# TWSE / TPEx disposition, altered-trading (full delivery) or suspension list.
TW_RESTRICTED_FIELD = "tw_trading_restricted"
LIVE_FIELDS = frozenset({TW_RESTRICTED_FIELD})

Role = Literal["required", "bonus", "risk"]
Status = Literal["pass", "fail", "missing"]


class StrategyDefinitionError(ValueError):
    """A strategy definition or patch is malformed."""


@dataclass(frozen=True)
class StrategyRule:
    field: str
    filter: FilterCondition

    def to_dict(self) -> dict[str, Any]:
        condition = self.filter
        if isinstance(condition, RangeFilter):
            out: dict[str, Any] = {"field": self.field}
            if condition.min_value is not None:
                out["min"] = condition.min_value
            if condition.max_value is not None:
                out["max"] = condition.max_value
            return out
        if isinstance(condition, BooleanFilter):
            return {"field": self.field, "equals": condition.value}
        assert isinstance(condition, CategoricalFilter)
        key = "not_in" if condition.mode == FilterMode.EXCLUDE else "in"
        return {"field": self.field, key: list(condition.values)}


@dataclass(frozen=True)
class StrategyCondition:
    id: str
    label: str
    role: Role
    enabled: bool
    match: MatchOperator
    rules: tuple[StrategyRule, ...]
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "label": self.label,
            "role": self.role,
            "enabled": self.enabled,
            "match": self.match.value,
            "rules": [rule.to_dict() for rule in self.rules],
        }
        if self.note:
            out["note"] = self.note
        return out


@dataclass(frozen=True)
class StrategyDefinition:
    conditions: tuple[StrategyCondition, ...]
    sort: SortSpec
    version: int = DEFINITION_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "sort": {"field": self.sort.field, "order": self.sort.order.value},
            "conditions": [condition.to_dict() for condition in self.conditions],
        }

    @property
    def enabled_conditions(self) -> tuple[StrategyCondition, ...]:
        return tuple(c for c in self.conditions if c.enabled)

    @property
    def referenced_fields(self) -> tuple[str, ...]:
        seen: dict[str, None] = {}
        for condition in self.conditions:
            for rule in condition.rules:
                seen.setdefault(rule.field, None)
        return tuple(seen)


@dataclass(frozen=True)
class ConditionResult:
    id: str
    label: str
    role: Role
    status: Status
    values: dict[str, Any]
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "label": self.label,
            "role": self.role,
            "status": self.status,
            "values": self.values,
        }
        if self.note:
            out["note"] = self.note
        return out


def validate_key(key: object) -> str:
    if not isinstance(key, str) or not KEY_PATTERN.match(key):
        raise StrategyDefinitionError(
            "Strategy keys are 1-64 lowercase letters, digits, '_' or '-', starting with a letter or digit"
        )
    return key


def _number(value: object, where: str) -> float | int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StrategyDefinitionError(f"{where} must be a number")
    if not math.isfinite(float(value)):
        raise StrategyDefinitionError(f"{where} must be finite")
    return value


def _parse_rule(raw: object, where: str) -> StrategyRule:
    if not isinstance(raw, Mapping):
        raise StrategyDefinitionError(f"{where} must be an object")
    field = raw.get("field")
    if isinstance(field, str) and field in LIVE_FIELDS:
        if set(raw) != {"field", "equals"} or not isinstance(raw["equals"], bool):
            raise StrategyDefinitionError(f"{where}: {field} takes equals true or false only")
        return StrategyRule(field=field, filter=BooleanFilter(field=field, value=raw["equals"]))
    capability = FIELD_CAPABILITIES.get(field) if isinstance(field, str) else None
    if capability is None:
        raise StrategyDefinitionError(f"{where}: unknown field {field!r}")
    keys = set(raw) - {"field"}
    condition: FilterCondition
    if keys and keys <= {"min", "max"}:
        if not capability.supports_api("range"):
            raise StrategyDefinitionError(f"{where}: {field} is not a range field")
        low = None if raw.get("min") is None else _number(raw["min"], f"{where}.min")
        high = None if raw.get("max") is None else _number(raw["max"], f"{where}.max")
        if low is None and high is None:
            raise StrategyDefinitionError(f"{where}: a range rule needs min or max")
        if low is not None and high is not None and low > high:
            raise StrategyDefinitionError(f"{where}: min cannot exceed max")
        condition = RangeFilter(field=field, min_value=low, max_value=high)
    elif keys == {"equals"}:
        if not capability.supports_api("boolean"):
            raise StrategyDefinitionError(f"{where}: {field} is not a boolean field")
        if not isinstance(raw["equals"], bool):
            raise StrategyDefinitionError(f"{where}.equals must be true or false")
        condition = BooleanFilter(field=field, value=raw["equals"])
    elif keys in ({"in"}, {"not_in"}):
        if not capability.supports_api("categorical"):
            raise StrategyDefinitionError(f"{where}: {field} is not a categorical field")
        (key,) = keys
        values = raw[key]
        if (
            not isinstance(values, list)
            or not values
            or any(not isinstance(v, str) or not v.strip() for v in values)
        ):
            raise StrategyDefinitionError(f"{where}.{key} must be a non-empty list of strings")
        mode = FilterMode.EXCLUDE if key == "not_in" else FilterMode.INCLUDE
        condition = CategoricalFilter(field=field, values=tuple(values), mode=mode)
    else:
        raise StrategyDefinitionError(
            f"{where}: a rule sets min/max, equals, in or not_in (got {sorted(keys)})"
        )
    return StrategyRule(field=field, filter=condition)


def _parse_text(raw: object, where: str, limit: int, *, required: bool) -> str | None:
    if raw is None and not required:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise StrategyDefinitionError(f"{where} must be a non-empty string")
    if len(raw) > limit:
        raise StrategyDefinitionError(f"{where} allows at most {limit} characters")
    return raw.strip()


def _parse_condition(raw: object, where: str) -> StrategyCondition:
    if not isinstance(raw, Mapping):
        raise StrategyDefinitionError(f"{where} must be an object")
    unknown = set(raw) - {"id", "label", "role", "enabled", "match", "rules", "note"}
    if unknown:
        raise StrategyDefinitionError(f"{where}: unknown keys {sorted(unknown)}")
    condition_id = raw.get("id")
    if not isinstance(condition_id, str) or not _CONDITION_ID_PATTERN.match(condition_id):
        raise StrategyDefinitionError(f"{where}.id must be 1-64 letters, digits, '_' or '-'")
    role = raw.get("role", "required")
    if role not in ROLES:
        raise StrategyDefinitionError(f"{where}.role must be one of {', '.join(ROLES)}")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise StrategyDefinitionError(f"{where}.enabled must be true or false")
    match = raw.get("match", "all")
    if match not in ("all", "any"):
        raise StrategyDefinitionError(f"{where}.match must be 'all' or 'any'")
    rules_raw = raw.get("rules")
    if not isinstance(rules_raw, list) or not rules_raw:
        raise StrategyDefinitionError(f"{where}.rules must be a non-empty list")
    if len(rules_raw) > MAX_RULES_PER_CONDITION:
        raise StrategyDefinitionError(
            f"{where} allows at most {MAX_RULES_PER_CONDITION} rules"
        )
    rules = tuple(
        _parse_rule(rule, f"{where}.rules[{index}]") for index, rule in enumerate(rules_raw)
    )
    if role == "required" and any(rule.field in LIVE_FIELDS for rule in rules):
        if len(rules) != 1 or rules[0].filter.value is not False:
            raise StrategyDefinitionError(
                f"{where}: a required condition on {TW_RESTRICTED_FIELD} must be that one rule with "
                "equals false; put other rules in their own condition"
            )
    return StrategyCondition(
        id=condition_id,
        label=_parse_text(raw.get("label"), f"{where}.label", MAX_LABEL_LENGTH, required=True),
        role=role,
        enabled=enabled,
        match=MatchOperator(match),
        rules=rules,
        note=_parse_text(raw.get("note"), f"{where}.note", MAX_NOTE_LENGTH, required=False),
    )


def parse_definition(raw: object) -> StrategyDefinition:
    """Validate a stored or submitted definition; raises StrategyDefinitionError."""

    if not isinstance(raw, Mapping):
        raise StrategyDefinitionError("A strategy definition must be an object")
    unknown = set(raw) - {"version", "sort", "conditions"}
    if unknown:
        raise StrategyDefinitionError(f"Unknown definition keys {sorted(unknown)}")
    version = raw.get("version", DEFINITION_VERSION)
    if type(version) is not int or version != DEFINITION_VERSION:
        raise StrategyDefinitionError(f"Unsupported definition version {version!r}")
    conditions_raw = raw.get("conditions")
    if not isinstance(conditions_raw, list) or not conditions_raw:
        raise StrategyDefinitionError("conditions must be a non-empty list")
    if len(conditions_raw) > MAX_CONDITIONS:
        raise StrategyDefinitionError(f"A strategy allows at most {MAX_CONDITIONS} conditions")
    conditions = tuple(
        _parse_condition(item, f"conditions[{index}]")
        for index, item in enumerate(conditions_raw)
    )
    ids = [condition.id for condition in conditions]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise StrategyDefinitionError(f"Duplicate condition ids {duplicates}")

    sort_raw = raw.get("sort") or {}
    if not isinstance(sort_raw, Mapping):
        raise StrategyDefinitionError("sort must be an object")
    sort_field = sort_raw.get("field", "composite_score")
    if sort_field not in SORT_FIELDS:
        raise StrategyDefinitionError(f"sort.field {sort_field!r} is not sortable")
    sort_order = sort_raw.get("order", "desc")
    if sort_order not in ("asc", "desc"):
        raise StrategyDefinitionError("sort.order must be 'asc' or 'desc'")

    definition = StrategyDefinition(
        conditions=conditions,
        sort=SortSpec(field=sort_field, order=SortOrder(sort_order)),
    )
    # Compiling enforces the scan expression's own limits (groups, conditions).
    try:
        compile_expression(definition)
    except ValueError as exc:
        raise StrategyDefinitionError(str(exc)) from exc
    return definition


def compile_expression(definition: StrategyDefinition) -> FilterExpression:
    """The SQL-side cut: enabled required conditions, ANDed together."""

    required: list[FilterCondition] = []
    groups: list[FilterGroup] = []
    for condition in definition.enabled_conditions:
        if condition.role != "required":
            continue
        if any(rule.field in LIVE_FIELDS for rule in condition.rules):
            continue
        leaves = tuple(rule.filter for rule in condition.rules)
        if condition.match == MatchOperator.ALL or len(leaves) == 1:
            required.extend(leaves)
        else:
            groups.append(
                FilterGroup(
                    id=condition.id,
                    name=condition.label[:60],
                    match=MatchOperator.ANY,
                    conditions=leaves,
                )
            )
    return FilterExpression(
        required_conditions=tuple(required),
        group_join=MatchOperator.ALL,
        groups=tuple(groups),
    )


def excludes_restricted(definition: StrategyDefinition) -> bool:
    """Whether an enabled required condition drops stocks on a TW restriction list."""

    return any(
        condition.role == "required"
        and any(rule.field == TW_RESTRICTED_FIELD for rule in condition.rules)
        for condition in definition.enabled_conditions
    )


def _rule_status(row: Mapping[str, Any], rule: StrategyRule) -> Status:
    if row_value(row, rule.field) is None:
        return "missing"
    return "pass" if evaluate_condition(row, rule.filter) else "fail"


def evaluate_condition_result(
    row: Mapping[str, Any], condition: StrategyCondition
) -> ConditionResult:
    statuses = [_rule_status(row, rule) for rule in condition.rules]
    if condition.match == MatchOperator.ANY:
        status: Status = (
            "pass" if "pass" in statuses else "missing" if "missing" in statuses else "fail"
        )
    else:
        status = (
            "fail" if "fail" in statuses else "missing" if "missing" in statuses else "pass"
        )
    return ConditionResult(
        id=condition.id,
        label=condition.label,
        role=condition.role,
        status=status,
        values={rule.field: row_value(row, rule.field) for rule in condition.rules},
        note=condition.note,
    )


def evaluate_definition(
    row: Mapping[str, Any], definition: StrategyDefinition
) -> list[ConditionResult]:
    """Per-condition results for every enabled condition, in definition order."""

    return [evaluate_condition_result(row, c) for c in definition.enabled_conditions]


_PATCH_KEYS = {"id", "label", "role", "enabled", "match", "rules", "note"}


def apply_condition_patches(
    definition: Mapping[str, Any], patches: list[Mapping[str, Any]]
) -> dict[str, Any]:
    """Merge per-condition changes (matched by id) into a definition dict.

    A patch may change ``enabled``, ``role``, ``match``, ``label``, ``note``
    or replace ``rules``; it cannot add or remove conditions. The result is
    validated before it is returned.
    """

    current = parse_definition(definition).to_dict()
    by_id = {condition["id"]: condition for condition in current["conditions"]}
    for index, patch in enumerate(patches):
        if not isinstance(patch, Mapping):
            raise StrategyDefinitionError(f"patches[{index}] must be an object")
        unknown = set(patch) - _PATCH_KEYS
        if unknown:
            raise StrategyDefinitionError(f"patches[{index}]: unknown keys {sorted(unknown)}")
        target = by_id.get(patch.get("id"))
        if target is None:
            raise StrategyDefinitionError(
                f"patches[{index}]: no condition with id {patch.get('id')!r}"
            )
        for key, value in patch.items():
            if key == "id":
                continue
            if key == "note" and value is None:
                target.pop("note", None)
                continue
            target[key] = value
    return parse_definition(current).to_dict()


__all__ = [
    "ConditionResult",
    "DEFINITION_VERSION",
    "LIVE_FIELDS",
    "ROLES",
    "StrategyCondition",
    "StrategyDefinition",
    "StrategyDefinitionError",
    "StrategyRule",
    "TW_RESTRICTED_FIELD",
    "apply_condition_patches",
    "compile_expression",
    "evaluate_condition_result",
    "evaluate_definition",
    "excludes_restricted",
    "parse_definition",
    "validate_key",
]
