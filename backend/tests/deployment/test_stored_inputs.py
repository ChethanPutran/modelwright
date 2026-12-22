"""Stored inputs (D26 §5.4, ISS-0548): sampling in the model server, the collector taking them into daily files,
retention, and the route that lists them."""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.core.engines.ml.serving.metrics import server_metrics_source
from backend.core.features.deployment import inputs
from backend.core.platform.config import settings

DEPLOYMENT = "0f9e8d7c-6b5a-4321-9876-543210fedcba"
TOKEN = {"X-Routing-Token": "routing-secret-0123"}


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "server_metrics.py").write_text(server_metrics_source(), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("ROUTING_TOKEN", TOKEN["X-Routing-Token"])

    def make(policy: dict[str, Any]) -> tuple[Any, TestClient]:
        monkeypatch.setenv("POLICY_JSON", json.dumps(policy))
        sys.modules.pop("server_metrics", None)
        module = importlib.import_module("server_metrics")
        app = FastAPI()
        module.install(app)

        @app.post("/predict")
        def predict() -> dict[str, list[int]]:
            return {"predictions": []}

        @app.get("/info")
        def info() -> dict[str, str]:
            return {"ok": "yes"}

        return module, TestClient(app)

    yield make
    sys.modules.pop("server_metrics", None)


def test_nothing_is_kept_unless_asked(server) -> None:
    _, client = server({})
    client.post("/predict", json={"text": "hi"})
    assert client.get("/_inputs", headers=TOKEN).json() == {"items": [], "dropped": 0}


def test_sampled_requests_wait_for_the_collector_which_empties_the_buffer(server) -> None:
    _, client = server({"store_inputs": True, "store_inputs_sample_rate": 1.0})
    client.post("/predict", json={"text": "hello"})
    client.get("/info")  # not a prediction route
    assert client.get("/_inputs").status_code == 403  # the routing token is needed
    taken = client.get("/_inputs", headers=TOKEN).json()
    assert [(i["route"], i["status"], json.loads(i["body"])) for i in taken["items"]] == [
        ("/predict", 200, {"text": "hello"})
    ]
    assert client.get("/_inputs", headers=TOKEN).json()["items"] == []


def test_the_sample_rate_is_a_share_and_the_buffer_is_bounded(server, monkeypatch: pytest.MonkeyPatch) -> None:
    module, client = server({"store_inputs": True, "store_inputs_sample_rate": 0.5})
    draws = iter([0.1, 0.9, 0.1, 0.9])
    monkeypatch.setattr(module.random, "random", lambda: next(draws))
    for _ in range(4):
        client.post("/predict", json={})
    assert len(client.get("/_inputs", headers=TOKEN).json()["items"]) == 2
    module.INPUTS.items = type(module.INPUTS.items)(maxlen=2)
    for _ in range(3):
        module.INPUTS.add({"at": 1})
    taken = module.INPUTS.take()
    assert len(taken["items"]) == 2 and taken["dropped"] == 1


def test_files_are_daily_and_old_ones_are_swept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "RUNTIME_PATH", tmp_path)
    monkeypatch.setattr(inputs, "deployment_root", lambda project: tmp_path / "deployments" / project)
    day = lambda y, m, d: datetime(y, m, d, 12, tzinfo=UTC).timestamp()
    inputs.append(
        "default",
        DEPLOYMENT,
        [
            {"at": day(2026, 11, 1), "body": "a"},
            {"at": day(2026, 12, 20), "body": "b"},
            {"at": day(2026, 12, 21), "body": "c"},
        ],
    )
    inputs.append("default", DEPLOYMENT, [{"at": day(2026, 12, 21), "body": "d"}])
    folder = inputs.inputs_dir("default", DEPLOYMENT)
    assert sorted(p.name for p in folder.iterdir()) == ["2026-11-01.jsonl", "2026-12-20.jsonl", "2026-12-21.jsonl"]
    assert [r["body"] for r in inputs.read("default", DEPLOYMENT)] == ["d", "c", "b", "a"]
    assert inputs.sweep("default", DEPLOYMENT, 30, datetime(2026, 12, 22, tzinfo=UTC)) == ["2026-11-01.jsonl"]
    assert [r["body"] for r in inputs.read("default", DEPLOYMENT, limit=2)] == ["d", "c"]
    with pytest.raises(ValueError):
        inputs.inputs_dir("default", "../../etc")


def test_collect_files_what_every_replica_sampled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inputs, "deployment_root", lambda project: tmp_path / "deployments" / project)
    monkeypatch.setattr(inputs, "secret_file", lambda step, suffix: "routing-token-0123456789")
    now = datetime.now(UTC).timestamp()

    class Answer:
        status_code = 200

        def __init__(self, items: list[dict[str, Any]]) -> None:
            self.items = items

        def json(self) -> dict[str, Any]:
            return {"items": self.items}

    class Deployer:
        def call_model(
            self, replica: dict[str, Any], method: str, path: str, body: Any, headers: dict[str, str], timeout: float
        ) -> Answer:
            assert (method, path, headers["X-Routing-Token"]) == ("GET", "/_inputs", "routing-token-0123456789")
            return Answer([{"at": now + (1 if replica["container"] == "r1" else 0), "body": replica["container"]}])

    class Service:
        async def replicas(self, step: dict[str, Any]) -> list[dict[str, Any]]:
            return [{"container": "r0"}, {"container": "r1"}]

    monkeypatch.setattr(inputs, "get_deployer", lambda: Deployer())
    step = {"project_id": "default", "job_id": DEPLOYMENT}
    assert asyncio.run(inputs.collect(Service(), step)) == 2  # type: ignore[arg-type]
    assert [r["body"] for r in inputs.read("default", DEPLOYMENT)] == ["r1", "r0"]


def test_the_route_lists_the_stored_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.api.routes import deployment as routes
    from backend.core.tenancy.identity import auth
    from backend.dependencies.ship import get_deployments

    monkeypatch.setattr(inputs, "deployment_root", lambda project: tmp_path / "deployments" / project)
    monkeypatch.setattr(settings, "API_TOKENS", "")
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    inputs.append("default", DEPLOYMENT, [{"at": 1_800_000_000, "body": "x"}])

    class Service:
        async def step(self, project: str, deployment: str) -> dict[str, Any]:
            return {"job_id": DEPLOYMENT, "settings": {"store_inputs": True, "store_inputs_retention_days": 7}}

    app = FastAPI()
    app.add_middleware(auth.TokenAuthMiddleware, prefix="/api/v1")
    app.include_router(routes.router, prefix="/api/v1")
    app.dependency_overrides[get_deployments] = lambda: Service()
    body = TestClient(app).get(f"/api/v1/deployment/deployments/{DEPLOYMENT}/inputs").json()
    assert body["enabled"] and body["retention_days"] == 7 and body["items"] == [{"at": 1_800_000_000, "body": "x"}]
