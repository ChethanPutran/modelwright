"""Changing a deployment's limits, CORS and stored inputs without deploying again (D26 §5, ISS-0552): the run store
keeps the change apart from the run, every reader of the deployment step sees it, the route checks the values against
the stage's limits and pushes the new policy to the replicas. No Docker: the replicas' policy endpoint is a fake."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.routes import deployment as deployment_routes
from backend.core.features.deployment.deployments import DeploymentRequestError, Deployments
from backend.core.features.deployment.keys import get_key_store, reset_key_store
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.platform.config import settings
from backend.core.tenancy.audit.events import RULES
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity import store as identity
from backend.dependencies.ship import get_deployments

DEPLOYMENT = "0f9e8d7c-6b5a-4321-9876-543210fedcba"


class FakeRunStore:
    """One deployment step, made with a rate limit of 60 and CORS for one origin; the changed settings in memory."""

    def __init__(self, target: str = "local") -> None:
        self.settings = {"deployment_target": target, "rate_limit_per_minute": 60, "cors_origins": ["https://a.test"]}
        self.policies: dict[str, dict[str, Any]] = {}

    async def steps(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        return [{"job_id": DEPLOYMENT, "project_id": "default", "settings": dict(self.settings)}]

    async def deployment_policies(self, job_ids: list[str]) -> dict[str, dict[str, Any]]:
        return {j: dict(self.policies[j]) for j in job_ids if j in self.policies}

    async def set_deployment_policy(self, job_id: str, project_id: str, policy: dict[str, Any], user: str) -> None:
        self.policies[job_id] = dict(policy)


def test_the_run_store_keeps_and_replaces_a_deployments_changed_settings(tmp_path: Path) -> None:
    async def run() -> None:
        store = RunStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
        await store.start()
        try:
            assert await store.deployment_policies([DEPLOYMENT]) == {}
            await store.set_deployment_policy(DEPLOYMENT, "default", {"rate_limit_per_minute": 10}, "Alice")
            await store.set_deployment_policy(DEPLOYMENT, "default", {"rate_limit_per_minute": 20}, "Bob")
            assert await store.deployment_policies([DEPLOYMENT, "other"]) == {DEPLOYMENT: {"rate_limit_per_minute": 20}}
            assert await store.deployment_policies([]) == {}
        finally:
            await store.close()

    asyncio.run(run())


def test_a_change_is_checked_kept_and_seen_by_every_reader_of_the_step() -> None:
    async def run() -> None:
        runs = FakeRunStore()
        service = Deployments(runs, registry=None)  # type: ignore[arg-type]
        policy = await service.update_policy("default", DEPLOYMENT, {"rate_limit_per_minute": 600}, "Alice")
        assert policy["rate_limit_per_minute"] == 600 and policy["cors_origins"] == ["https://a.test"]
        policy = await service.update_policy("default", DEPLOYMENT, {"cors_origins": "https://b.test, *"}, "Alice")
        assert policy["cors_origins"] == ["https://b.test", "*"] and policy["rate_limit_per_minute"] == 600
        assert runs.policies[DEPLOYMENT] == {"rate_limit_per_minute": 600, "cors_origins": ["https://b.test", "*"]}

        step = await service.step("default", DEPLOYMENT)
        assert step["settings"]["rate_limit_per_minute"] == 600 and step["policy_changed"] is True
        assert step["settings"]["deployment_target"] == "local"  # the rest of the step's settings are kept

        with pytest.raises(DeploymentRequestError, match="rate_limit_per_minute"):
            await service.update_policy("default", DEPLOYMENT, {"rate_limit_per_minute": -1}, "Alice")
        with pytest.raises(DeploymentRequestError, match="replicas"):
            await service.update_policy("default", DEPLOYMENT, {"replicas": 3}, "Alice")
        assert runs.policies[DEPLOYMENT]["rate_limit_per_minute"] == 600  # a refused change keeps nothing

        cloud = Deployments(FakeRunStore("hf_inference_endpoints"), registry=None)  # type: ignore[arg-type]
        with pytest.raises(DeploymentRequestError, match="cloud endpoint"):
            await cloud.update_policy("default", DEPLOYMENT, {"max_body_mb": 5}, "Alice")

    asyncio.run(run())


@pytest.fixture
def api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, list[list[str]], FakeRunStore]]:
    asyncio.run(reset_key_store())
    asyncio.run(identity.reset_identity_store())
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "API_TOKENS", "")
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    pushed: list[list[str]] = []

    async def fake_push(service: Any, project: str, deployment: str, keys: list[dict[str, Any]]) -> list[str]:
        step = await service.step(project, deployment)
        pushed.append([f"{k}={step['settings'].get(k)}" for k in ("rate_limit_per_minute", "max_body_mb")])
        return ["model-0"]

    monkeypatch.setattr(deployment_routes, "push_policy", fake_push)
    runs = FakeRunStore()
    app = FastAPI()
    app.add_middleware(auth.TokenAuthMiddleware, prefix="/api/v1")
    app.include_router(deployment_routes.router, prefix="/api/v1")
    app.dependency_overrides[get_deployments] = lambda: Deployments(runs, registry=None)  # type: ignore[arg-type]
    with TestClient(app) as client:
        yield client, pushed, runs
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_key_store())


def test_the_route_changes_the_policy_and_pushes_it_to_the_replicas(
    api: tuple[TestClient, list[list[str]], FakeRunStore],
) -> None:
    client, pushed, runs = api
    url = f"/api/v1/deployment/deployments/{DEPLOYMENT}/policy"
    answer = client.patch(url, json={"rate_limit_per_minute": 120, "max_body_mb": 4})
    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert body["policy"]["rate_limit_per_minute"] == 120 and body["policy"]["max_body_mb"] == 4
    assert body["applied_to"] == ["model-0"] and body["problem"] is None
    assert pushed == [["rate_limit_per_minute=120", "max_body_mb=4"]]  # the replicas got the new settings

    too_big = client.patch(url, json={"max_body_mb": 10_000})
    assert too_big.status_code == 400 and "max_body_mb" in too_big.json()["detail"]
    assert client.patch(url, json={}).status_code == 400
    assert client.patch(url, json={"replicas": 2}).status_code == 422  # not a serving setting
    assert client.patch("/api/v1/deployment/deployments/nope/policy", json={"max_body_mb": 4}).status_code == 404
    assert runs.policies[DEPLOYMENT] == {"rate_limit_per_minute": 120, "max_body_mb": 4}


def test_a_policy_change_is_audited_and_needs_the_deploy_role() -> None:
    assert "deployment_policy_changed" in {rule.action for rule in RULES}
    assert auth.action_for("PATCH", f"/deployment/deployments/{DEPLOYMENT}/policy") == "deploy"


def test_the_collector_gives_a_restarted_replica_the_changed_policy_without_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.features.monitoring.collector import MetricsCollector

    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    pushed: list[str] = []

    async def fake_push(service: Any, project: str, deployment: str, keys: list[dict[str, Any]]) -> list[str]:
        pushed.append(deployment)
        return ["r0"]

    monkeypatch.setattr("backend.core.features.deployment.deployments.push_policy", fake_push)

    async def run() -> None:
        await reset_key_store()
        get_key_store()
        collector = object.__new__(MetricsCollector)
        collector.deployments = object()  # type: ignore[assignment]
        await collector._give_keys_again({"project_id": "default", "job_id": DEPLOYMENT})
        assert pushed == []  # nothing changed since the deploy: the container's own policy is right
        await collector._give_keys_again({"project_id": "default", "job_id": DEPLOYMENT, "policy_changed": True})
        assert pushed == [DEPLOYMENT]
        await reset_key_store()

    asyncio.run(run())
