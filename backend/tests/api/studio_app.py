"""A test app with the Model Studio routers, stores in a temp folder, and the project and caller taken from headers.

The real app sets ``request.state.project_id`` and ``principal`` in the auth middleware; this one reads them from
``X-Project-Id`` and ``X-User`` so tests can act in two projects as two people without the identity store.
"""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI, Request, Response, WebSocket

from backend.api.routes import collaboration
from backend.api.routes import model_studio as routes
from backend.core.engines.datasets.store import DatasetStore
from backend.core.engines.model_studio.custom_components import CustomComponentStore
from backend.core.engines.model_studio.store import ModelGraphStore
from backend.core.engines.model_studio.templates import get_template
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.platform.config import settings
from backend.core.tenancy.identity.auth import require_websocket_token
from backend.core.tenancy.identity.store import Principal


def template(name: str = "mlp_regressor") -> dict[str, Any]:
    found = get_template(name)
    assert found is not None
    return copy.deepcopy(found["package"])


def run_store_url(tmp_path: Path) -> str:
    return f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}"


def seed_runs(tmp_path: Path, snapshots: list[dict[str, Any]]) -> None:
    """Write run snapshots to the temp run store (migrating it first)."""

    async def scenario() -> None:
        store = RunStore(run_store_url(tmp_path))
        await store.start()
        for snapshot in snapshots:
            await store.save(snapshot)
        await store.close()

    asyncio.run(scenario())


def studio_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    app = FastAPI()

    @app.middleware("http")
    async def caller(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request.state.project_id = request.headers.get("x-project-id", "default")
        user = request.headers.get("x-user", "asha")
        request.state.principal = Principal(
            subject=f"user:{user}", name=user.capitalize(), role="admin", via="token", user_id=f"u_{user}"
        )
        return await call_next(request)

    monkeypatch.setattr(routes._controller, "store", ModelGraphStore(tmp_path / "graphs"))
    monkeypatch.setattr(routes._controller, "dataset_store", DatasetStore(tmp_path / "uploads", 2**24))
    monkeypatch.setattr(routes._controller, "custom_store", CustomComponentStore(tmp_path / "components"))
    app.include_router(routes.studio_router, prefix="/api/v1")
    app.include_router(routes.graphs_router, prefix="/api/v1")
    app.include_router(collaboration.router, prefix="/api/v1")  # the generic /comments the graph threads live in
    monkeypatch.setattr(settings, "RUN_STORE_URL", run_store_url(tmp_path))  # comments are stored in the run-store db
    app.include_router(routes.live_router, prefix="/api/v1")

    async def socket_caller(websocket: WebSocket) -> None:
        """WebSockets: the caller from X-User (role from X-Role), the project from ?project= as the real check."""
        user = websocket.headers.get("x-user", "asha")
        websocket.state.principal = Principal(
            subject=f"user:{user}",
            name=user.capitalize(),
            role=websocket.headers.get("x-role", "admin"),  # type: ignore[arg-type]
            via="token",
            user_id=f"u_{user}",
        )
        websocket.state.project_id = websocket.query_params.get("project") or "default"

    app.dependency_overrides[require_websocket_token] = socket_caller
    seed_runs(tmp_path, [])  # creates the schema
    store = RunStore(run_store_url(tmp_path))
    app.dependency_overrides[routes.get_run_store] = lambda: store
    return app
