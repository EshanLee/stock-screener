"""Screening strategy endpoints: list, edit, reset and run strategies.

- GET    /strategies                  every strategy (built-ins seeded on first read)
- GET    /strategies/{key}            one strategy
- POST   /strategies                  create a custom strategy
- PATCH  /strategies/{key}            change name, description, market, sort,
                                      the whole definition, or conditions by id
- POST   /strategies/{key}/reset      restore a built-in to its shipped definition
- DELETE /strategies/{key}            delete a custom strategy
- GET    /strategies/{key}/run        evaluate on a market's latest published run
"""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from ...database import get_db
from ...domain.strategies.model import StrategyDefinitionError
from ...interfaces.mcp.run_resolver import (
    MarketRunUnavailable,
    StoredFeatureRunInvalid,
    resolve_strict_market_run,
)
from ...services.screening_strategy_service import (
    MAX_RUN_LIMIT,
    ScreeningStrategyService,
    StrategyConflict,
    StrategyNotFound,
    run_strategy,
)
from ...wiring.bootstrap import get_uow

router = APIRouter()


class StrategyCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=100)
    description: Optional[str] = Field(None, max_length=2000)
    market: Optional[str] = Field(None, max_length=8)
    definition: dict[str, Any]


class StrategyUpdate(BaseModel):
    """Every field is optional; only the fields sent change."""

    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = Field(None, min_length=1, max_length=100)
    description: Optional[str] = Field(None, max_length=2000)
    market: Optional[str] = Field(None, max_length=8)
    sort: Optional[dict[str, Any]] = None
    definition: Optional[dict[str, Any]] = None
    condition_patches: Optional[list[dict[str, Any]]] = None


def _service(db: Session = Depends(get_db)) -> ScreeningStrategyService:
    return ScreeningStrategyService(db)


def _http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, StrategyNotFound):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, StrategyConflict):
        return HTTPException(status_code=409, detail=str(exc))
    return HTTPException(status_code=422, detail=str(exc))


@router.get("", include_in_schema=False)
@router.get("/")
def list_strategies(service: ScreeningStrategyService = Depends(_service)) -> dict[str, Any]:
    strategies = [record.to_dict() for record in service.list()]
    return {"strategies": strategies, "total": len(strategies)}


@router.post("", include_in_schema=False, status_code=201)
@router.post("/", status_code=201)
def create_strategy(
    body: StrategyCreate, service: ScreeningStrategyService = Depends(_service)
) -> dict[str, Any]:
    try:
        return service.create(
            key=body.key,
            name=body.name,
            description=body.description,
            market=body.market,
            definition=body.definition,
        ).to_dict()
    except (StrategyDefinitionError, StrategyConflict) as exc:
        raise _http_error(exc) from exc


@router.get("/{key}")
def get_strategy(key: str, service: ScreeningStrategyService = Depends(_service)) -> dict[str, Any]:
    try:
        return service.get(key).to_dict()
    except StrategyNotFound as exc:
        raise _http_error(exc) from exc


@router.patch("/{key}")
def update_strategy(
    key: str, body: StrategyUpdate, service: ScreeningStrategyService = Depends(_service)
) -> dict[str, Any]:
    try:
        return service.update(key, fields=body.model_dump(exclude_unset=True)).to_dict()
    except (StrategyDefinitionError, StrategyConflict, StrategyNotFound) as exc:
        raise _http_error(exc) from exc


@router.post("/{key}/reset")
def reset_strategy(key: str, service: ScreeningStrategyService = Depends(_service)) -> dict[str, Any]:
    try:
        return service.reset(key).to_dict()
    except (StrategyConflict, StrategyNotFound) as exc:
        raise _http_error(exc) from exc


@router.delete("/{key}")
def delete_strategy(key: str, service: ScreeningStrategyService = Depends(_service)) -> dict[str, Any]:
    try:
        service.delete(key)
    except (StrategyConflict, StrategyNotFound) as exc:
        raise _http_error(exc) from exc
    return {"status": "deleted", "key": key}


@router.get("/{key}/run")
def run_strategy_endpoint(
    key: str,
    market: str = Query(..., min_length=2, max_length=8, description="Market code, e.g. US or TW"),
    limit: int = Query(50, ge=1, le=MAX_RUN_LIMIT),
    service: ScreeningStrategyService = Depends(_service),
    uow: Any = Depends(get_uow),
) -> dict[str, Any]:
    market = market.strip().upper()
    try:
        record, definition = service.definition(key)
    except (StrategyNotFound, StrategyDefinitionError) as exc:
        raise _http_error(exc) from exc
    with uow:
        try:
            run = resolve_strict_market_run(uow, market)
        except MarketRunUnavailable as exc:
            raise HTTPException(
                status_code=404, detail=f"No valid published run for {market}: {exc}"
            ) from exc
        except StoredFeatureRunInvalid as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        try:
            return run_strategy(uow, record, definition, run, market=market, limit=limit)
        except StrategyDefinitionError as exc:
            raise _http_error(exc) from exc
