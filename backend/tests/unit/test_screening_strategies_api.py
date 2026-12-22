"""HTTP surface of /api/v1/strategies."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from fastapi import FastAPI

from app.api.v1 import screening_strategies
from app.database import get_db
from app.infra.db.models.feature_store import FeatureRun, FeatureRunPointer
from app.infra.db.uow import SqlUnitOfWork
from app.models.screening_strategy import ScreeningStrategy
from app.wiring.bootstrap import get_uow
from tests.helpers.mcp_fixture import create_mcp_test_session_factory, seed_market_copilot_data


@pytest.fixture()
def client():
    factory, engine = create_mcp_test_session_factory()
    ScreeningStrategy.__table__.create(bind=engine)
    seed_market_copilot_data(factory)
    with factory() as db:
        db.get(FeatureRun, 2).config_json = {
            "market": "US", "universe_type": "market", "universe": {"market": "US"},
        }
        db.add(FeatureRunPointer(key="latest_published_market:US", run_id=2))
        db.commit()

    app = FastAPI()
    app.include_router(screening_strategies.router, prefix="/api/v1/strategies")

    def _db():
        with factory() as db:
            yield db

    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_uow] = lambda: SqlUnitOfWork(factory)
    return _SyncClient(app)


class _SyncClient:
    """Drive the ASGI app through httpx.ASGITransport, as the other endpoint tests do."""

    def __init__(self, app):
        self._app = app

    def _request(self, method, path, **kwargs):
        async def send():
            transport = httpx.ASGITransport(app=self._app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
                return await c.request(method, path, **kwargs)

        return asyncio.run(send())

    def get(self, path, **kwargs):
        return self._request("GET", path, **kwargs)

    def post(self, path, **kwargs):
        return self._request("POST", path, **kwargs)

    def patch(self, path, **kwargs):
        return self._request("PATCH", path, **kwargs)

    def delete(self, path, **kwargs):
        return self._request("DELETE", path, **kwargs)


def test_router_is_mounted_behind_server_auth():
    from app.api.v1.router import router

    routes = {route.path: route for route in router.routes}
    assert "/strategies/{key}/run" in routes
    assert any(
        getattr(dep.dependency, "__name__", "") == "require_server_session"
        for dep in routes["/strategies/{key}"].dependencies
    )


def test_list_seeds_the_builtins(client):
    body = client.get("/api/v1/strategies").json()
    assert body["total"] == 10
    assert body["strategies"][0]["key"] == "canslim"


def test_patch_reset_and_errors(client):
    response = client.patch(
        "/api/v1/strategies/momentum",
        json={"condition_patches": [{"id": "rs", "rules": [{"field": "rs_rating", "min": 90}]}]},
    )
    assert response.status_code == 200
    assert response.json()["modified_from_builtin"] is True

    assert client.patch("/api/v1/strategies/momentum", json={"condition_patches": [{"id": "zz"}]}).status_code == 422
    assert client.patch("/api/v1/strategies/momentum", json={"owner": "x"}).status_code == 422
    assert client.patch("/api/v1/strategies/nope", json={"name": "x"}).status_code == 404

    reset = client.post("/api/v1/strategies/momentum/reset").json()
    assert reset["modified_from_builtin"] is False
    assert client.delete("/api/v1/strategies/momentum").status_code == 409


def test_create_run_and_delete_a_custom_strategy(client):
    definition = {
        "version": 1,
        "sort": {"field": "rs_rating", "order": "desc"},
        "conditions": [
            {"id": "rs", "label": "RS >= 90", "rules": [{"field": "rs_rating", "min": 90}]},
        ],
    }
    created = client.post(
        "/api/v1/strategies", json={"key": "rs90", "name": "RS 90", "definition": definition}
    )
    assert created.status_code == 201
    assert client.post(
        "/api/v1/strategies", json={"key": "rs90", "name": "RS 90", "definition": definition}
    ).status_code == 409

    run = client.get("/api/v1/strategies/rs90/run", params={"market": "us", "limit": 2})
    assert run.status_code == 200
    body = run.json()
    assert body["matched_total"] == 4 and body["returned"] == 2
    assert body["candidates"][0]["conditions"][0]["status"] == "pass"

    assert client.get("/api/v1/strategies/rs90/run", params={"market": "TW"}).status_code == 404
    assert client.delete("/api/v1/strategies/rs90").status_code == 200
    assert client.get("/api/v1/strategies/rs90").status_code == 404
