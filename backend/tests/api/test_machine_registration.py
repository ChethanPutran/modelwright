"""Machine registration (d21 "Compute", ISS-0083): a one-time join token, the worker command, and the redeem on the
worker's first heartbeat."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient

from backend.core.pipeline.compute import join
from backend.core.pipeline.compute.nodes import Node, NodeKind
from backend.core.pipeline.compute.registration_store import (
    RegistrationStore,
    get_registration_store,
    reset_registration_store,
)
from backend.core.pipeline.engine.orchestration.models import WorkerHeartbeat
from backend.core.pipeline.engine.orchestration.shared_memory import SharedMemoryStore
from backend.core.pipeline.engine.orchestration.worker import SharedMemoryWorker
from backend.core.platform.config import settings
from backend.core.tenancy.audit.store import reset_audit_store
from backend.core.tenancy.identity import store as identity
from backend.dependencies.admin import get_node_publisher
from backend.main import app

TOKEN = re.compile(r"MW_JOIN_TOKEN=(mwj_\S+)")


class FakeRedis:
    """The heartbeats and shared values the join protocol reads and writes."""

    def __init__(self) -> None:
        self.heartbeats: list[WorkerHeartbeat] = []
        self.values: dict[tuple[str, str], Any] = {}

    async def list_worker_heartbeats(self) -> list[WorkerHeartbeat]:
        return self.heartbeats

    async def get_shared_value(self, namespace: str, key: str) -> Any | None:
        return self.values.get((namespace, key))

    async def set_shared_value(self, namespace: str, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        self.values[(namespace, key)] = value

    def beat(self, machine_id: str, token: str) -> None:
        self.heartbeats.append(
            WorkerHeartbeat(
                worker_id=f"w-{machine_id}",
                machine_id=machine_id,
                last_seen=datetime.now(UTC),
                metadata={join.HEARTBEAT_KEY: join.token_hash(token)},
            )
        )


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    asyncio.run(reset_registration_store())
    for name, value in (
        ("RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}"),
        ("API_TOKENS", ""),
        ("OIDC_ISSUER", ""),
        ("ORCHESTRATION_BACKEND", "shared_memory"),
        ("REDIS_URL", "redis://:s3cret@10.0.4.2:6379/0"),
    ):
        monkeypatch.setattr(settings, name, value)
    yield TestClient(app)
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    asyncio.run(reset_registration_store())


def _register(client: TestClient) -> tuple[dict[str, Any], str]:
    created = client.post("/api/v1/compute/machines/registrations")
    assert created.status_code == 201, created.text
    body = created.json()
    found = TOKEN.search(body["command"])
    assert found is not None
    return body, found.group(1)


def test_registration_returns_a_command_with_a_one_time_token_and_masks_the_redis_password(client: TestClient) -> None:
    body, token = _register(client)
    assert "s3cret" not in body["command"] and "REDIS_URL=redis://***@10.0.4.2:6379/0" in body["command"]
    assert body["command"].endswith("python -m backend.core.pipeline.engine.orchestration.runner node-agent")
    assert "password is hidden" in body["instructions"]
    expires = datetime.fromisoformat(body["token_expires_at"])
    assert timedelta(minutes=59) < expires - datetime.now(UTC) <= timedelta(minutes=60)
    assert _register(client)[1] != token
    events = client.get("/api/v1/audit/events", params={"action": "machine_registered"}).json()["items"]
    assert len(events) == 2 and events[0]["resource_id"].startswith("mr_")


def test_registration_offers_an_install_command_when_a_worker_package_is_set(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _register(client)[0]["install_command"] == ""
    monkeypatch.setattr(settings, "COMPUTE_WORKER_PACKAGE", "backend[cu] @ https://files.example.com/backend-0.1.0.whl")
    body, _ = _register(client)
    assert body["install_command"].endswith("pip install 'backend[cu] @ https://files.example.com/backend-0.1.0.whl'")
    assert "no checkout needed" in body["instructions"]


def test_registration_says_where_the_object_store_settings_go(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """ISS-0661: a worker without them fell back to a local store and could not read its inputs."""
    monkeypatch.setattr(settings, "ARTIFACT_STORE", "local")
    assert "artifact store" not in _register(client)[0]["instructions"]
    monkeypatch.setattr(settings, "ARTIFACT_STORE", "s3")
    assert "into backend/.env" in _register(client)[0]["instructions"]
    monkeypatch.setattr(settings, "COMPUTE_WORKER_PACKAGE", "backend[cu]")
    assert "into ~/.modelwright/.env" in _register(client)[0]["instructions"]


def test_registration_gives_new_machines_the_worker_redis_address(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Compose REDIS_URL names the `redis` container; a machine elsewhere joins by COMPUTE_WORKER_REDIS_URL."""
    assert "replace the host" in _register(client)[0]["instructions"]
    monkeypatch.setattr(settings, "REDIS_URL", "redis://redis:6379/0")
    monkeypatch.setattr(settings, "COMPUTE_WORKER_REDIS_URL", "redis://:s3cret@gpu-gateway.example.com:6380/0")
    body, _ = _register(client)
    assert body["command"].startswith("REDIS_URL=redis://***@gpu-gateway.example.com:6380/0 ")
    assert "redis:6379" not in body["command"] and "s3cret" not in body["command"]
    assert "replace the host" not in body["instructions"] and "password is hidden" in body["instructions"]


def test_registration_needs_shared_workers(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "ORCHESTRATION_BACKEND", "local")
    refused = client.post("/api/v1/compute/machines/registrations")
    assert refused.status_code == 409 and "shared_memory" in refused.json()["detail"]


def test_the_first_heartbeat_redeems_the_token_once(client: TestClient) -> None:
    _, token = _register(client)
    redis = FakeRedis()
    redis.beat("lab-3", token)
    store = get_registration_store()

    async def scenario() -> None:
        assert await join.redeem_pending(redis, store) == 1
        await join.wait_for_verdict(redis, join.token_hash(token), join.worker_key(token), wait_seconds=0)
        assert await join.redeem_pending(redis, store) == 0  # answered already
        assert await store.registered_machines() == {"lab-3"}
        # Another machine with the same token is refused; the same machine again (a restart) is accepted.
        assert await store.redeem(join.token_hash(token), "lab-4") == "join token was already used by another machine"
        assert await store.redeem(join.token_hash(token), "lab-3") is None
        await store.close()

    asyncio.run(scenario())


async def _verdict(redis: FakeRedis, token: str) -> None:
    await join.wait_for_verdict(redis, join.token_hash(token), join.worker_key(token), wait_seconds=0)


def test_unknown_and_expired_tokens_are_refused(tmp_path: Path) -> None:
    async def scenario() -> None:
        store = RegistrationStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
        await store.add("mr_old", join.token_hash("mwj_old"), "admin", datetime.now(UTC) - timedelta(minutes=1))
        redis = FakeRedis()
        redis.beat("lab-5", "mwj_old")
        redis.beat("lab-6", "mwj_never_issued")
        assert await join.redeem_pending(redis, store) == 2
        with pytest.raises(join.JoinRefusedError, match="expired"):
            await _verdict(redis, "mwj_old")
        with pytest.raises(join.JoinRefusedError, match="unknown join token"):
            await _verdict(redis, "mwj_never_issued")
        with pytest.raises(join.JoinRefusedError, match="No answer"):
            await _verdict(redis, "mwj_nobody_asked")
        await store.close()

    asyncio.run(scenario())


def test_a_worker_with_a_token_sends_its_hash_in_the_heartbeat_not_the_token() -> None:
    written: list[WorkerHeartbeat] = []

    class Store:
        consumer_group = "g"

        async def write_heartbeat(self, heartbeat: WorkerHeartbeat) -> None:
            written.append(heartbeat)
            worker._running = False

    worker = SharedMemoryWorker(
        store=cast(SharedMemoryStore, Store()),
        worker_id="w1",
        machine_id="lab-7",
        heartbeat_interval_seconds=0,
        join_token="mwj_secret",
    )
    worker._running = True
    asyncio.run(worker._heartbeat_loop())
    [beat] = written
    assert beat.metadata[join.HEARTBEAT_KEY] == join.token_hash("mwj_secret")
    assert "mwj_secret" not in beat.model_dump_json()


# ---------------------------------------------------------------- access control (ISS-0186)


def test_a_forged_or_unsigned_accepted_verdict_is_refused_by_the_worker(client: TestClient) -> None:
    _, token = _register(client)
    hashed, key = join.token_hash(token), join.worker_key(token)
    redis = FakeRedis()

    async def scenario() -> None:
        redis.values[(join.NAMESPACE, hashed)] = {"accepted": True, "reason": None, "machine_id": "evil"}
        with pytest.raises(join.JoinRefusedError, match="not signed by the API"):
            await join.wait_for_verdict(redis, hashed, key, wait_seconds=0)
        # Signed with a key derived from another token: refused too.
        forged = join._verdict_signature(join.worker_key("mwj_attacker"), hashed, True, "evil")
        redis.values[(join.NAMESPACE, hashed)] = {"accepted": True, "machine_id": "evil", "signature": forged}
        with pytest.raises(join.JoinRefusedError, match="not signed by the API"):
            await join.wait_for_verdict(redis, hashed, key, wait_seconds=0)
        # The API's own verdict passes.
        del redis.values[(join.NAMESPACE, hashed)]
        redis.beat("lab-8", token)
        await join.redeem_pending(redis, get_registration_store())
        await join.wait_for_verdict(redis, hashed, key, wait_seconds=0)

    asyncio.run(scenario())


def test_registrations_are_listed_and_revoked(client: TestClient) -> None:
    _, token = _register(client)
    _register(client)
    redis = FakeRedis()
    redis.beat("lab-9", token)
    store = get_registration_store()
    asyncio.run(join.redeem_pending(redis, store))

    listed = client.get("/api/v1/compute/machines/registrations").json()
    assert sorted(r["state"] for r in listed) == ["active", "pending"]
    active = next(r for r in listed if r["state"] == "active")
    assert active["machine_id"] == "lab-9" and active["used_at"] and active["revoked_at"] is None

    revoked = client.delete(f"/api/v1/compute/machines/registrations/{active['id']}")
    assert revoked.status_code == 200 and revoked.json()["state"] == "revoked"
    assert client.delete("/api/v1/compute/machines/registrations/mr_nope").status_code == 404
    assert asyncio.run(store.registered_machines()) == set()
    # The machine cannot rejoin with the revoked token, and its signed results no longer pass.
    refused = asyncio.run(store.redeem(join.token_hash(token), "lab-9"))
    assert refused is not None and "revoked" in refused
    output = {"result": {"ok": 1}}
    signed = {**output, join.ATTESTATION_KEY: join.sign_result(join.worker_key(token), join.token_hash(token), "lab-9",
                                                               "t1", output)}
    reason = asyncio.run(join.verify_result(store, "t1", signed))
    assert reason is not None and "no active registration" in reason
    events = client.get("/api/v1/audit/events", params={"action": "machine_revoked"}).json()["items"]
    done = [e for e in events if e["outcome"] == "success"]
    assert len(done) == 1 and done[0]["resource_label"] == "lab-9"


def test_only_results_signed_by_a_registered_machine_pass(client: TestClient) -> None:
    _, token = _register(client)
    redis = FakeRedis()
    redis.beat("lab-10", token)
    store = get_registration_store()
    asyncio.run(join.redeem_pending(redis, store))
    hashed, key = join.token_hash(token), join.worker_key(token)
    output = {"result": {"accuracy": 0.9}, "job": {"kind": "node_proxy"}}

    def attested(machine: str, task_id: str, body: dict[str, Any]) -> dict[str, Any]:
        return {**body, join.ATTESTATION_KEY: join.sign_result(key, hashed, machine, task_id, body)}

    assert asyncio.run(join.verify_result(store, "t1", attested("lab-10", "t1", output))) is None
    tampered = {**attested("lab-10", "t1", output), "result": {"accuracy": 1.0}}
    assert "does not match" in (asyncio.run(join.verify_result(store, "t1", tampered)) or "")
    replayed = attested("lab-10", "t1", output)  # a signature for another task
    assert "does not match" in (asyncio.run(join.verify_result(store, "t2", replayed)) or "")
    other_machine = attested("lab-11", "t1", output)
    assert "no active registration" in (asyncio.run(join.verify_result(store, "t1", other_machine)) or "")
    assert "not signed" in (asyncio.run(join.verify_result(store, "t1", output)) or "")


def test_a_worker_without_a_token_refuses_to_start_when_registration_is_required(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "COMPUTE_REQUIRE_REGISTRATION", True)
    worker = SharedMemoryWorker(store=cast(SharedMemoryStore, object()), worker_id="w0")
    with pytest.raises(join.JoinRefusedError, match="MW_JOIN_TOKEN"):
        asyncio.run(worker.start())


def test_a_registered_worker_keeps_naming_its_registration_and_signs_its_results() -> None:
    worker = SharedMemoryWorker(
        store=cast(SharedMemoryStore, object()), worker_id="w1", machine_id="lab-7", join_token="mwj_secret"
    )
    from backend.core.pipeline.engine.orchestration.models import OrchestrationTask

    task = OrchestrationTask(name="pipeline.node")
    signed = worker._signed(task, {"result": {"loss": float("inf")}})
    # Signed as stored in Redis: inf becomes null, so the API's check sees the same value.
    assert signed["result"] == {"loss": None}
    attestation = signed[join.ATTESTATION_KEY]
    assert attestation["machine_id"] == "lab-7" and attestation["registration"] == join.token_hash("mwj_secret")
    unsigned = SharedMemoryWorker(store=cast(SharedMemoryStore, object()), worker_id="w2")
    assert unsigned._signed(task, {"result": 1}) == {"result": 1}


def test_machines_say_whether_they_are_registered(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _, token = _register(client)
    redis = FakeRedis()
    redis.beat("lab-12", token)
    asyncio.run(join.redeem_pending(redis, get_registration_store()))

    async def machines(orchestrator: Any) -> list[dict[str, Any]]:
        base = {
            "status": "online",
            "last_heartbeat_at": datetime.now(UTC),
            "hardware": {"cpu_count": 4, "memory_gb": 8.0, "gpus": []},
            "usage": None,
            "worker_count": 1,
            "active_steps": 0,
        }
        return [{**base, "id": m, "name": m} for m in ("lab-12", "stranger", "server")]

    from backend.core.pipeline.compute import service

    async def nodes() -> list[Node]:
        return [Node(id="server", kind=NodeKind.LOCAL), Node(id="lab-12")]

    monkeypatch.setattr(service, "machines", machines)
    monkeypatch.setattr(get_node_publisher().store, "nodes", nodes)

    def found() -> dict[str, tuple[bool | None, bool]]:
        listed = client.get("/api/v1/compute/machines").json()
        return {m["id"]: (m["registered"], m["local"]) for m in listed}

    # The server's own machine needs no token (ISS-0676), unless every machine must register.
    assert found() == {"lab-12": (True, False), "stranger": (False, False), "server": (None, True)}
    monkeypatch.setattr(settings, "COMPUTE_REQUIRE_REGISTRATION", True)
    assert found()["server"] == (False, True)
