"""POST /pipelines/validate reports what POST /execute would refuse a run for (ISS-0538): every step's settings, by
step and field, for a pipeline on the canvas or a saved one (``{"pipeline_id": ...}``)."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.routes import pipeline as pipeline_routes
from backend.controllers.pipeline_controller import PipelineController
from backend.core.features.workspace import store as workspace_store
from backend.core.pipeline.engine.optimizer import PipelineOptimizer
from backend.core.platform.config import settings
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity import store as identity
from backend.dependencies import controller as controller_deps
from backend.dependencies.controller import get_pipeline_controller

PATTERN = "String should match pattern"


class FakeOrchestrator:
    """What validation reads from the orchestrator: the graph optimizer and the owners of run outputs."""

    pipeline_optimizer = PipelineOptimizer()

    async def path_projects(self, path: str) -> set[str]:
        return set()


def _release(node_id: str, model_name: str) -> dict[str, Any]:
    return {"id": node_id, "type": "release", "name": f"Release {node_id}", "config": {"model_name": model_name}}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """The pipeline routes with authentication off and the saved-pipeline store in ``tmp_path``."""
    asyncio.run(identity.reset_identity_store())
    asyncio.run(workspace_store.reset_workspace_store())
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "API_TOKENS", "")
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    orchestrator = FakeOrchestrator()
    monkeypatch.setattr(controller_deps, "get_orchestrator", lambda: orchestrator)
    app = FastAPI()
    app.add_middleware(auth.TokenAuthMiddleware, prefix="/api/v1")
    app.include_router(pipeline_routes.router, prefix="/api/v1")
    app.dependency_overrides[get_pipeline_controller] = lambda: PipelineController(orchestrator)  # type: ignore[arg-type]
    with TestClient(app) as test_client:
        yield test_client
    asyncio.run(identity.reset_identity_store())
    asyncio.run(workspace_store.reset_workspace_store())


def test_every_invalid_step_is_reported_by_step_and_field(client: TestClient) -> None:
    body = {"nodes": [_release("a", "TestModel"), _release("b", "Bad Name"), _release("c", "good-name")], "edges": []}
    result = client.post("/api/v1/pipelines/validate", json=body).json()

    assert result["valid"] is False and result["status"] == "error"
    assert [(p["step_id"], p["step"], p["field"]) for p in result["problems"]] == [
        ("a", "Release a", "model_name"),
        ("b", "Release b", "model_name"),
    ]
    assert all(PATTERN in p["message"] for p in result["problems"])
    assert result["errors"][0].startswith("Step 'Release a': model_name: ")
    assert len(result["errors"]) == 2


def test_a_valid_pipeline_passes(client: TestClient) -> None:
    body = {"nodes": [_release("a", "test-model")], "edges": []}
    result = client.post("/api/v1/pipelines/validate", json=body).json()

    assert result["valid"] is True and result["problems"] == [] and result["errors"] is None
    assert (result["nodes"], result["edges"]) == (1, 0)


def test_a_saved_pipeline_is_validated_by_its_id(client: TestClient) -> None:
    """Saved documents keep settings under ``settings``; validating by id reads them as a run of it would."""
    document = {
        "nodes": [
            {
                "id": "r",
                "type": "release",
                "name": "Release",
                "settings": {"model_name": "TestModel"},
                "position": {"x": 0, "y": 0},
            }
        ],
        "edges": [],
    }
    saved = client.post("/api/v1/pipelines/definitions", json={"name": "ship", "document": document})
    assert saved.status_code == 201, saved.text

    result = client.post("/api/v1/pipelines/validate", json={"pipeline_id": saved.json()["id"]}).json()

    assert result["valid"] is False
    assert [(p["step_id"], p["field"]) for p in result["problems"]] == [("r", "model_name")]


def test_an_unknown_saved_pipeline_is_404(client: TestClient) -> None:
    assert client.post("/api/v1/pipelines/validate", json={"pipeline_id": "pl_missing"}).status_code == 404


def test_a_step_with_a_registered_job_is_not_rechecked(client: TestClient) -> None:
    """A Builder step that carries a job id was checked by the stage's own route when the job was made."""
    node = {**_release("a", "TestModel"), "job_id": "not-a-uuid"}
    result = client.post("/api/v1/pipelines/validate", json={"nodes": [node], "edges": []}).json()

    assert all(p["step_id"] != "a" or p["field"] != "model_name" for p in result["problems"])


def test_a_cycle_is_a_problem_of_the_whole_pipeline(client: TestClient) -> None:
    body = {
        "nodes": [_release("a", "x"), _release("b", "y")],
        "edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "a"}],
    }
    result = client.post("/api/v1/pipelines/validate", json=body).json()

    assert result["valid"] is False
    assert [p["step_id"] for p in result["problems"]] == [None]
