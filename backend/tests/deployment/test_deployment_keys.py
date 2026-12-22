"""Per-user API keys of deployments (D26 §5.2, ISS-0548): the store keeps only hashes, the routes create, list and
revoke them and give the replicas the active ones; a restart gives them again. No Docker: the deployments service and
the replicas' policy endpoint are fakes."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.routes import deployment as deployment_routes
from backend.core.features.deployment import deployments as deployments_module
from backend.core.features.deployment.deployments import DeploymentNotFoundError, DeploymentRequestError
from backend.core.features.deployment.keys import (
    KeyLimitError,
    KeyNotFoundError,
    get_key_store,
    hash_key,
    reset_key_store,
)
from backend.core.platform.config import settings
from backend.core.tenancy.audit.events import RULES
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity import store as identity
from backend.dependencies.ship import get_deployments

DEPLOYMENT = "0f9e8d7c-6b5a-4321-9876-543210fedcba"


@pytest.fixture
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    asyncio.run(reset_key_store())
    url = f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}"
    monkeypatch.setattr(settings, "RUN_STORE_URL", url)
    yield url
    asyncio.run(reset_key_store())


def test_the_store_keeps_a_hash_and_shows_the_key_once(database: str) -> None:
    async def run() -> None:
        store = get_key_store()
        view, key = await store.create("default", DEPLOYMENT, "u1", "Alice", "notebook", expires_in_days=30)
        assert key.startswith("mw_") and view["prefix"] == key[:8] and "key" not in view and "hash" not in view
        assert view["state"] == "active" and view["expires_at"] > datetime.now(UTC) + timedelta(days=29)
        policy = await store.policy_keys("default", DEPLOYMENT)
        assert policy[0]["hash"] == hash_key(key) and key not in str(policy)
        assert [k["id"] for k in await store.for_deployment("default", DEPLOYMENT, "u1")] == [view["id"]]
        assert (
            await store.for_deployment("default", DEPLOYMENT, "u2") == []
            and await store.for_deployment("p_other", DEPLOYMENT) == []
        )

        revoked = await store.revoke("default", DEPLOYMENT, view["id"], "u1")
        assert revoked["state"] == "revoked"
        assert await store.policy_keys("default", DEPLOYMENT) == []
        first = revoked["revoked_at"]
        assert (await store.revoke("default", DEPLOYMENT, view["id"]))["revoked_at"] == first  # keeps the first time
        for who, project in (("u2", "default"), ("u1", "p_other")):
            with pytest.raises(KeyNotFoundError):
                await store.revoke(project, DEPLOYMENT, view["id"], who)

    asyncio.run(run())


def test_expired_keys_do_not_reach_the_policy_and_the_count_is_limited(
    database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.features.deployment import keys

    async def run() -> None:
        store = get_key_store()
        view, _ = await store.create("default", DEPLOYMENT, "u1", "Alice", "short")
        await store.create("default", DEPLOYMENT, "u1", "Alice", "kept")
        assert len(await store.policy_keys("default", DEPLOYMENT)) == 2
        monkeypatch.setattr(keys, "MAX_ACTIVE_KEYS", 2)
        with pytest.raises(KeyLimitError):
            await store.create("default", DEPLOYMENT, "u1", "Alice", "one too many")
        await store.revoke("default", DEPLOYMENT, view["id"])
        await store.create("default", DEPLOYMENT, "u1", "Alice", "fits again")

    asyncio.run(run())


def test_last_use_only_moves_forward(database: str) -> None:
    async def run() -> None:
        store = get_key_store()
        view, _ = await store.create("default", DEPLOYMENT, "u1", "Alice", "n")
        later, earlier = datetime(2026, 12, 22, 10, tzinfo=UTC), datetime(2026, 12, 22, 9, tzinfo=UTC)
        await store.note_use(view["id"], later)
        await store.note_use(view["id"], earlier)
        assert (await store.for_deployment("default", DEPLOYMENT))[0]["last_used_at"] == later

    asyncio.run(run())


class FakeDeployments:
    def __init__(self, require_key: bool = True) -> None:
        self.require_key = require_key

    async def step(self, project_id: str, deployment_id: str) -> dict[str, Any]:
        if deployment_id not in (DEPLOYMENT, "latest"):
            raise DeploymentNotFoundError(f"Deployment {deployment_id} not found")
        return {"job_id": DEPLOYMENT, "settings": {"require_api_key": self.require_key}}

    async def restart(self, project_id: str, deployment_id: str) -> dict[str, Any]:
        return {
            "deployment_id": DEPLOYMENT,
            "model_uri": "m",
            "target": "docker",
            "status": "healthy",
            "replicas_ready": 1,
            "replicas_desired": 1,
        }


@pytest.fixture
def api(
    database: str, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[TestClient, list[list[str]], FakeDeployments]]:
    asyncio.run(identity.reset_identity_store())
    monkeypatch.setattr(settings, "API_TOKENS", "")
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    pushed: list[list[str]] = []

    async def fake_push(service: Any, project: str, deployment: str, keys: list[dict[str, Any]]) -> list[str]:
        pushed.append([k["prefix"] for k in keys])
        if not service.require_key:
            raise DeploymentRequestError("no replicas")
        return ["llm-model-0"]

    monkeypatch.setattr(deployment_routes, "push_policy", fake_push)
    fake = FakeDeployments()
    app = FastAPI()
    app.add_middleware(auth.TokenAuthMiddleware, prefix="/api/v1")
    app.include_router(deployment_routes.router, prefix="/api/v1")
    app.dependency_overrides[get_deployments] = lambda: fake
    with TestClient(app) as client:
        yield client, pushed, fake
    asyncio.run(identity.reset_identity_store())


def test_create_list_and_revoke_through_the_routes(api: tuple[TestClient, list[list[str]], FakeDeployments]) -> None:
    client, pushed, _ = api
    base = f"/api/v1/deployment/deployments/{DEPLOYMENT}/keys"
    created = client.post(base, json={"name": "notebook", "expires_in_days": 7, "rate_limit_per_minute": 30})
    assert created.status_code == 201
    body = created.json()
    assert body["key"].startswith("mw_") and body["applied_to"] == ["llm-model-0"] and body["state"] == "active"
    assert pushed == [[body["prefix"]]]

    listed = client.get(base).json()
    assert [k["id"] for k in listed] == [body["id"]] and "key" not in listed[0] and "hash" not in listed[0]

    revoked = client.delete(f"{base}/{body['id']}")
    assert revoked.status_code == 200 and revoked.json()["state"] == "revoked"
    assert pushed[-1] == []  # the replicas were told to forget it
    assert client.delete(f"{base}/nope").status_code == 404
    assert client.post("/api/v1/deployment/deployments/other/keys", json={"name": "x"}).status_code == 404


def test_keys_need_a_deployment_made_with_an_api_key(api: tuple[TestClient, list[list[str]], FakeDeployments]) -> None:
    client, _, fake = api
    fake.require_key = False
    response = client.post(f"/api/v1/deployment/deployments/{DEPLOYMENT}/keys", json={"name": "x"})
    assert response.status_code == 400 and "require_api_key" in response.json()["detail"]


def test_restart_gives_the_replicas_the_keys_again(api: tuple[TestClient, list[list[str]], FakeDeployments]) -> None:
    client, pushed, _ = api
    created = client.post(f"/api/v1/deployment/deployments/{DEPLOYMENT}/keys", json={"name": "x"}).json()
    pushed.clear()
    assert client.post(f"/api/v1/deployment/deployments/{DEPLOYMENT}/restart").status_code in (200, 202)
    assert pushed == [[created["prefix"]]]


def test_key_changes_are_audited_and_need_the_deploy_role() -> None:
    actions = {rule.action for rule in RULES}
    assert {"deployment_key_created", "deployment_key_revoked"} <= actions
    assert auth.action_for("POST", f"/deployment/deployments/{DEPLOYMENT}/keys") == "deploy"
    assert auth.action_for("DELETE", f"/deployment/deployments/{DEPLOYMENT}/keys/abc") == "deploy"
    assert auth.action_for("GET", f"/deployment/deployments/{DEPLOYMENT}/keys") == "read"


def test_push_policy_sends_settings_and_hashes_to_every_replica(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, dict[str, Any], dict[str, str]]] = []

    class Answer:
        status_code = 200
        body = b"{}"

    class Deployer:
        def call_model(
            self, replica: dict[str, Any], method: str, path: str, body: bytes, headers: dict[str, str], timeout: float
        ) -> Answer:
            import json

            calls.append((replica["container"], path, json.loads(body), headers))
            return Answer()

    class Service:
        async def step(self, project: str, deployment: str) -> dict[str, Any]:
            return {"job_id": DEPLOYMENT, "settings": {"require_api_key": True, "rate_limit_per_minute": 90}}

        async def replicas(self, step: dict[str, Any]) -> list[dict[str, Any]]:
            return [{"container": "r0"}, {"container": "r1"}]

    monkeypatch.setattr(deployments_module, "get_deployer", lambda: Deployer())
    monkeypatch.setattr(deployments_module, "secret_file", lambda step, suffix: "routing-token-0123456789")
    keys = [{"id": "k1", "prefix": "mw_abcd", "hash": "h"}]
    taken = asyncio.run(deployments_module.push_policy(Service(), "default", DEPLOYMENT, keys))  # type: ignore[arg-type]
    assert taken == ["r0", "r1"]
    _, path, policy, headers = calls[0]
    assert path == "/_policy" and headers["X-Routing-Token"] == "routing-token-0123456789"
    assert policy["keys"] == keys and policy["require_key"] is True and policy["rate_limit_per_minute"] == 90


def test_the_collector_records_key_use_and_gives_keys_again_after_a_restart(
    database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.features.monitoring.collector import MetricsCollector

    pushed: list[tuple[str, str, list[str]]] = []

    async def fake_push(service: Any, project: str, deployment: str, keys: list[dict[str, Any]]) -> list[str]:
        pushed.append((project, deployment, [k["prefix"] for k in keys]))
        return ["r0"]

    monkeypatch.setattr("backend.core.features.deployment.deployments.push_policy", fake_push)

    async def run() -> None:
        store = get_key_store()
        view, _ = await store.create("default", DEPLOYMENT, "u1", "Alice", "n")
        collector = object.__new__(MetricsCollector)
        collector.deployments = object()  # type: ignore[assignment]
        await collector._note_key_use(
            {"keys": {view["id"]: {"requests": 3, "last_used_at": 1_800_000_000.0}, "deployment": {"last_used_at": 5}}},
            DEPLOYMENT,
        )
        assert (await store.for_deployment("default", DEPLOYMENT))[0]["last_used_at"] == datetime.fromtimestamp(
            1_800_000_000, UTC
        )
        await collector._give_keys_again({"project_id": "default", "job_id": DEPLOYMENT})
        assert pushed == [("default", DEPLOYMENT, [view["prefix"]])]

    asyncio.run(run())
