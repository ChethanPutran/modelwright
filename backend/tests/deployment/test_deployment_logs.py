"""Live deployment logs (D26 §4, ISS-0540): the startup log, then the model servers' output, as server-sent events.

No Docker, kubectl or cloud here: containers, the kubectl process and the run store are fakes; the runner runs for real.
"""

from __future__ import annotations

import asyncio
import io
import json
import socket
import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from first_party_plugins import registered

from backend.api.routes import deployment as deployment_routes
from backend.core.engines.ml.serving import logs as serving_logs
from backend.core.engines.ml.serving.deploy import DeploymentError
from backend.core.features.deployment import deployments as deployments_module
from backend.core.features.deployment import kubernetes as k8s
from backend.core.features.deployment.deployer import LocalDeployer, RunnerDeployer
from backend.core.features.deployment.deployments import Deployments
from backend.core.platform.config import settings
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity import store as identity
from backend.dependencies.ship import get_deployments

DEPLOYMENT_ID = "0f9e8d7c-6b5a-4321-9876-543210fedcba"


# --- reading and merging lines ---------------------------------------------------------------------------------------


def test_a_docker_timestamp_is_split_from_the_text() -> None:
    assert serving_logs.split_timestamp("2026-12-22T07:00:00.123456789Z INFO: ready") == (
        "2026-12-22T07:00:00.123456789Z",
        "INFO: ready",
    )
    assert serving_logs.split_timestamp("no time here") == (None, "no time here")


def test_lines_are_whole_even_when_chunks_split_them() -> None:
    assert list(serving_logs._lines_of([b"one\ntw", b"o\nthr", b"ee"])) == ["one", "two", "three"]


def test_merged_sources_end_when_all_end_and_heartbeat_when_quiet() -> None:
    def slow() -> Iterator[str]:
        time.sleep(0.15)
        yield "late\n"

    found = list(serving_logs.merge_lines([("a", ["x\n"]), ("b", slow())], threading.Event(), heartbeat=0.05))
    texts = [entry["text"] if entry else None for entry in found]
    assert texts[0] == "x" and texts[-1] == "late" and None in texts


def test_stop_ends_a_merged_stream_and_closes_its_sources() -> None:
    stop = threading.Event()
    closed: list[str] = []

    def endless() -> Iterator[str]:
        while True:
            time.sleep(0.01)
            yield "tick\n"

    stream = serving_logs.merge_lines([("a", endless())], stop, closers=[lambda: closed.append("a")], heartbeat=0.05)
    assert next(stream)["text"] == "tick"
    stop.set()
    assert list(stream) == []
    assert closed == ["a"]


class FakeContainer:
    def __init__(self, name: str, lines: list[str]) -> None:
        self.name = name
        self.lines = lines
        self.closed = False

    def logs(self, **kwargs: Any) -> Any:
        assert kwargs["timestamps"] is True
        if kwargs.get("stream"):
            container = self

            class Stream:
                def __iter__(self) -> Iterator[bytes]:
                    for raw in container.lines:
                        yield (raw + "\n").encode()

                def close(self) -> None:
                    container.closed = True

            return Stream()
        return "".join(raw + "\n" for raw in self.lines[-kwargs["tail"] :]).encode()


def _containers(monkeypatch: pytest.MonkeyPatch, containers: list[FakeContainer]) -> None:
    from backend.core.engines.ml.serving import deploy

    monkeypatch.setattr(deploy, "stack_containers", lambda client, deployment_id: containers)


def test_docker_logs_of_every_replica_come_in_time_order(monkeypatch: pytest.MonkeyPatch) -> None:
    _containers(
        monkeypatch,
        [
            FakeContainer("r0", ["2026-12-22T07:00:01Z started", "2026-12-22T07:00:03Z GET /health 200"]),
            FakeContainer("r1", ["2026-12-22T07:00:02Z started"]),
        ],
    )
    found = list(serving_logs.docker_logs(DEPLOYMENT_ID, client=object()))
    assert [(e["replica"], e["text"]) for e in found] == [
        ("r0", "started"),
        ("r1", "started"),
        ("r0", "GET /health 200"),
    ]
    assert [e["replica"] for e in serving_logs.docker_logs(DEPLOYMENT_ID, replica="r1", client=object())] == ["r1"]


def test_followed_docker_logs_close_the_container_streams(monkeypatch: pytest.MonkeyPatch) -> None:
    replica = FakeContainer("r0", ["2026-12-22T07:00:01Z a", "2026-12-22T07:00:02Z b"])
    _containers(monkeypatch, [replica])
    found = [e for e in serving_logs.docker_logs(DEPLOYMENT_ID, follow=True, client=object()) if e]
    assert [e["text"] for e in found] == ["a", "b"] and replica.closed


def test_pod_logs_read_kubectl_with_the_deployment_label_and_name_each_pod(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class Process:
        def __init__(self, args: list[str]) -> None:
            seen["args"] = args
            self.stdout = io.StringIO(
                "[pod/llm-model-p1/server] 2026-12-22T07:00:02Z second\n"
                "[pod/llm-model-p0/server] 2026-12-22T07:00:01Z first\n"
            )

        def kill(self) -> None:
            seen["killed"] = True

    found = list(k8s.pod_logs(DEPLOYMENT_ID, "models", "ctx", tail=50, popen=Process))
    assert [(e["replica"], e["text"]) for e in found] == [("llm-model-p0", "first"), ("llm-model-p1", "second")]
    args = seen["args"]
    assert args[0] == "--context=ctx" and "-n" in args and "models" in args and "-f" not in args
    assert f"{k8s.NAME_LABEL}={k8s.resource_name(DEPLOYMENT_ID)}" in args and "--tail=50" in args
    with pytest.raises(DeploymentError, match="valid Kubernetes name"):
        list(k8s.pod_logs(DEPLOYMENT_ID, "Bad Namespace", popen=Process))
    for bad in ("--all-containers", "pod; rm", "Pod"):
        with pytest.raises(DeploymentError, match="valid pod name"):
            list(k8s.pod_logs(DEPLOYMENT_ID, "models", replica=bad, popen=Process))


# --- the runner ------------------------------------------------------------------------------------------------------


def test_the_runner_streams_logs_with_heartbeats_to_the_api(monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn

    from backend.core.features.deployment.runner import app

    seen: dict[str, Any] = {}

    def fake_logs(
        self: Any, deployment_id: str, kubernetes: Any, replica: Any, tail: int, follow: bool, stop: Any
    ) -> Iterator[Any]:
        seen.update(deployment_id=deployment_id, kubernetes=kubernetes, replica=replica, tail=tail, follow=follow)
        yield {"replica": "r0", "at": "2026-12-22T07:00:01Z", "text": "ready"}
        yield None
        yield {"replica": "r0", "at": None, "text": "GET /predict 200"}

    token = "test-runner-token-0123456789"
    monkeypatch.setattr(settings, "DEPLOY_RUNNER_TOKEN", token)
    monkeypatch.setattr(LocalDeployer, "logs", fake_logs)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    try:
        lines = list(
            RunnerDeployer(f"http://127.0.0.1:{port}", token).logs(
                DEPLOYMENT_ID, {"namespace": "models", "kube_context": ""}, "r0", 20, True
            )
        )
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    assert [e["text"] if e else None for e in lines] == ["ready", None, "GET /predict 200"]
    assert seen == {
        "deployment_id": DEPLOYMENT_ID,
        "kubernetes": {"namespace": "models", "kube_context": ""},
        "replica": "r0",
        "tail": 20,
        "follow": True,
    }


# --- the service: startup log, then the servers' output --------------------------------------------------------------


class FakeRunStore:
    """One deployment step whose status moves through ``statuses`` as it is read, and its run log."""

    def __init__(self, statuses: list[str], target: str = "docker", **settings_: Any) -> None:
        self.statuses = statuses
        self.settings = {"deployment_target": target, **settings_}
        self.entries = [
            {"line": 1, "timestamp": "2026-12-22T07:00:00Z", "level": "info", "message": "Building image"},
        ]

    async def deployment_policies(self, job_ids: list[str]) -> dict[str, dict[str, Any]]:
        return {}

    async def steps(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        if status == "completed" and len(self.entries) == 1:
            self.entries.append(
                {"line": 2, "timestamp": "2026-12-22T07:00:05Z", "level": "info", "message": "Deployed"}
            )
        return [
            {
                "job_id": DEPLOYMENT_ID,
                "execution_id": "run-1",
                "node_id": "deploy",
                "status": status,
                "settings": self.settings,
            }
        ]

    async def log_entries(self, execution_id: str, node_id: str, after: int | None = None, limit: int = 200) -> Any:
        assert (execution_id, node_id) == ("run-1", "deploy")
        items = [e for e in self.entries if after is None or e["line"] > after]
        return {"items": items, "has_more_after": False}


class FakeDeployer:
    def __init__(self, error: str | None = None) -> None:
        self.error = error
        self.calls: list[Any] = []

    def logs(self, deployment_id: str, kubernetes: Any, replica: Any, tail: int, follow: bool, stop: Any) -> Any:
        self.calls.append((deployment_id, kubernetes, replica, tail, follow))
        if self.error:
            raise DeploymentError(self.error)
        return iter([{"replica": "r0", "at": "2026-12-22T07:00:06Z", "text": "Uvicorn running"}, None])


def _events(store: FakeRunStore, deployer: FakeDeployer, monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> list[Any]:
    monkeypatch.setattr(deployments_module, "get_deployer", lambda: deployer)
    monkeypatch.setattr(deployments_module, "STARTUP_POLL_SECONDS", 0.0)
    service = Deployments(store, registry=None)  # type: ignore[arg-type]

    async def collect() -> list[Any]:
        return [e async for e in service.log_events("default", DEPLOYMENT_ID, **kwargs)]

    return asyncio.run(collect())


def test_the_startup_log_is_followed_while_deploying_then_the_servers_output(monkeypatch: pytest.MonkeyPatch) -> None:
    deployer = FakeDeployer()
    events = _events(FakeRunStore(["running", "running", "completed"]), deployer, monkeypatch)
    shown = [(e[0], e[1].get("phase") or e[1].get("text")) if e else None for e in events]
    assert shown == [
        ("phase", "startup"),
        ("line", "Building image"),
        ("line", "Deployed"),
        ("phase", "live"),
        ("line", "Uvicorn running"),
        None,
    ]
    assert events[1][1]["source"] == "startup" and events[4][1]["source"] == "container"
    assert deployer.calls == [(DEPLOYMENT_ID, None, None, 200, True)]


def test_kubernetes_reads_the_pods_of_its_namespace(monkeypatch: pytest.MonkeyPatch) -> None:
    deployer = FakeDeployer()
    store = FakeRunStore(["completed"], "kubernetes", k8s_apply=True, k8s_namespace="models", kube_context="c1")
    _events(store, deployer, monkeypatch, follow=False)
    assert deployer.calls == [(DEPLOYMENT_ID, {"namespace": "models", "kube_context": "c1"}, None, 200, False)]


@pytest.mark.parametrize(
    ("target", "extra", "says"),
    [
        ("hf_inference_endpoints", {}, "not available here"),  # no log reader (ISS-0547)
        ("kubernetes", {"k8s_apply": False}, "not applied"),
    ],
)
def test_targets_without_readable_output_end_with_a_notice(
    target: str, extra: dict[str, Any], says: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    deployer = FakeDeployer()
    with registered("modelwright-cloud"):
        events = _events(FakeRunStore(["completed"], target, **extra), deployer, monkeypatch)
    assert events[-1][0] == "notice" and says in events[-1][1]["text"] and deployer.calls == []


def test_a_failure_to_read_the_servers_is_a_notice(monkeypatch: pytest.MonkeyPatch) -> None:
    events = _events(FakeRunStore(["completed"]), FakeDeployer("Docker is not running"), monkeypatch)
    assert events[-1] == ("notice", {"text": "The model server's output could not be read: Docker is not running"})


# --- the route -------------------------------------------------------------------------------------------------------


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    asyncio.run(identity.reset_identity_store())
    monkeypatch.setattr(settings, "API_TOKENS", "")
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    monkeypatch.setattr(deployments_module, "get_deployer", lambda: FakeDeployer())
    monkeypatch.setattr(deployments_module, "STARTUP_POLL_SECONDS", 0.0)
    app = FastAPI()
    app.add_middleware(auth.TokenAuthMiddleware, prefix="/api/v1")
    app.include_router(deployment_routes.router, prefix="/api/v1")
    app.dependency_overrides[get_deployments] = lambda: Deployments(FakeRunStore(["completed"]), registry=None)  # type: ignore[arg-type]
    with TestClient(app) as test_client:
        yield test_client
    asyncio.run(identity.reset_identity_store())


def test_the_route_sends_server_sent_events(client: TestClient) -> None:
    response = client.get(f"/api/v1/deployment/deployments/{DEPLOYMENT_ID}/logs", params={"follow": "false"})
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/event-stream")
    frames = [block for block in response.text.split("\n\n") if block]
    kinds = [block.split("\n")[0] for block in frames]
    assert kinds == ["event: phase", "event: line", "event: line", "event: phase", "event: line", ": keep-alive"]
    assert json.loads(frames[4].split("data: ", 1)[1])["text"] == "Uvicorn running"


def test_an_unknown_deployment_is_404_before_the_stream_opens(client: TestClient) -> None:
    assert client.get("/api/v1/deployment/deployments/nope/logs").status_code == 404


# --- cloud endpoints (ISS-0547) --------------------------------------------------------------------------------------


def test_the_follower_keeps_only_lines_not_given_before() -> None:
    from backend.core.engines.ml.serving.logs import CloudLogFollower

    timed = CloudLogFollower()
    a = {"replica": "i-1", "at": "2026-12-23T07:00:00.000Z", "text": "a"}
    b = {"replica": "i-1", "at": "2026-12-23T07:00:01.000Z", "text": "b"}
    c = {"replica": "i-2", "at": "2026-12-23T07:00:01.000Z", "text": "c"}  # same millisecond as b
    assert timed.take([a, b]) == [a, b] and timed.since == b["at"]
    assert timed.take([b, c]) == [c]  # the inclusive filter returns b again; c is new at the same time
    assert timed.take([b, c]) == []

    untimed = CloudLogFollower()  # a provider's last N lines, no times
    rows = [{"replica": "blue", "at": None, "text": t} for t in ("x", "y", "y", "z")]
    assert untimed.take(rows[:3]) == rows[:3]
    assert untimed.take(rows[1:]) == [rows[3]]  # the window moved on by one line
    assert untimed.take(rows[1:]) == []


def test_a_cloud_endpoints_output_is_polled_through_its_log_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(deployments_module, "STARTUP_POLL_SECONDS", 0.0)
    monkeypatch.setattr(deployments_module, "CLOUD_LOG_POLL_SECONDS", 0.0)
    stop = threading.Event()
    polls = [
        [{"replica": "i-1", "at": "2026-12-23T07:00:00.000Z", "text": "up"}],
        [
            {"replica": "i-1", "at": "2026-12-23T07:00:00.000Z", "text": "up"},
            {"replica": "i-2", "at": "2026-12-23T07:00:05.000Z", "text": "POST /predict 200"},
        ],
    ]
    asked: list[tuple[str | None, int]] = []

    async def read(since: str | None, limit: int) -> list[dict[str, Any]]:
        asked.append((since, limit))
        if len(asked) == len(polls):
            stop.set()
        return polls[len(asked) - 1]

    class Cloud:
        async def log_reader(self, project_id: str, step: dict[str, Any]) -> Any:
            return read

    service = Deployments(FakeRunStore(["completed"], "aws_sagemaker"), registry=None, cloud=Cloud())  # type: ignore[arg-type]

    async def collect() -> list[Any]:
        return [e async for e in service.log_events("default", DEPLOYMENT_ID, tail=50, stop=stop)]

    events = asyncio.run(collect())
    live = [e[1]["text"] for e in events if e and e[0] == "line" and e[1]["source"] == "container"]
    assert ("phase", {"phase": "live", "status": "completed"}) in events
    assert live == ["up", "POST /predict 200"]  # the second poll's repeat of "up" is not shown again
    assert asked == [(None, 50), ("2026-12-23T07:00:00.000Z", 50)]


def test_a_cloud_endpoint_whose_logs_cannot_be_read_ends_with_a_notice(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.core.engines.ml.serving.cloud.base import CloudTargetError

    monkeypatch.setattr(deployments_module, "STARTUP_POLL_SECONDS", 0.0)

    async def read(since: str | None, limit: int) -> list[dict[str, Any]]:
        raise CloudTargetError("CloudWatch refused: AccessDenied")

    class Cloud:
        async def log_reader(self, project_id: str, step: dict[str, Any]) -> Any:
            return read

    service = Deployments(FakeRunStore(["completed"], "aws_sagemaker"), registry=None, cloud=Cloud())  # type: ignore[arg-type]

    async def collect() -> list[Any]:
        return [e async for e in service.log_events("default", DEPLOYMENT_ID)]

    assert asyncio.run(collect())[-1] == (
        "notice",
        {"text": "The model server's output could not be read: CloudWatch refused: AccessDenied"},
    )
