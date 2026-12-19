"""Reaching model servers beyond a local Docker deployment (ISS-0165).

- Compose: the API's calls to model servers (``/metrics``, ``/_routing``, ``/health``, 'Try it') go through the deploy
  runner, which only calls containers it labelled. A real runner (uvicorn on loopback) and a fake model server
  (``http.server`` on loopback) stand in for the Compose services.
- Kubernetes: pods, candidate manifests and the split, with ``kubectl`` faked. No cluster is used.
- Older Docker deployments: the in-place upgrade with a fake Docker client.

Nothing here runs Docker, Compose or a cluster; those paths are unverified against the real systems.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from subprocess import CompletedProcess
from typing import Any

import pytest
import yaml

from backend.core.engines.ml.serving import deploy as serving
from backend.core.engines.ml.serving.deploy import DeploymentError
from backend.core.features.deployment import kubernetes as k8s
from backend.core.features.deployment.deployer import RunnerDeployer
from backend.core.features.deployment.model_http import ModelAnswer, ModelServerUnreachableError, request_url
from backend.core.platform.config import settings

from .test_deploy_runner import DEPLOYMENT_ID, TOKEN, runner

__all__ = ["runner"]  # the fixture, shared with test_deploy_runner


class _ModelServer(BaseHTTPRequestHandler):
    seen: list[dict[str, Any]] = []

    def _answer(self, status: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        self.seen.append({"method": "GET", "path": self.path, "headers": dict(self.headers)})
        if self.path == "/metrics":
            self._answer(200, {"instance": "i1", "requests": 3})
        else:
            self._answer(404, {"detail": "not here"})

    def do_PUT(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length))
        self.seen.append({"method": "PUT", "path": self.path, "headers": dict(self.headers), "body": body})
        if self.headers.get("X-Routing-Token") != "tok":
            self._answer(403, {"detail": "Missing or wrong routing token"})
        else:
            self._answer(200, body)

    def log_message(self, *args: Any) -> None:
        return None


@pytest.fixture
def model_server() -> Iterator[str]:
    _ModelServer.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ModelServer)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    thread.join(timeout=5)


def _container(endpoint: str, name: str = "llm-model-0f9e8d7c6b5a-0") -> dict[str, Any]:
    return {
        "deployment_id": DEPLOYMENT_ID,
        "container": name,
        "role": "replica",
        "status": "running",
        "endpoint": endpoint,
    }


def test_request_url_passes_only_model_server_headers_and_returns_error_statuses(model_server: str) -> None:
    answer = request_url(model_server, "GET", "/metrics", headers={"X-API-Key": "k", "Cookie": "session=1"})
    assert answer.status_code == 200 and answer.json() == {"instance": "i1", "requests": 3}
    sent = {k.lower() for k in _ModelServer.seen[-1]["headers"]}
    assert "x-api-key" in sent and "cookie" not in sent
    assert request_url(model_server, "GET", "/health").status_code == 404  # an error status is an answer
    with pytest.raises(ValueError, match="not a model server route"):
        request_url(model_server, "GET", "/admin")
    with pytest.raises(ModelServerUnreachableError):
        request_url("http://127.0.0.1:9", "GET", "/metrics", timeout=1)  # discard port: refused


def test_the_runner_calls_only_its_own_containers_on_the_apis_behalf(
    runner: str, model_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "DEPLOY_NETWORK", "")
    monkeypatch.setattr(serving, "list_deployments", lambda: [_container(model_server)])
    client = RunnerDeployer(runner, TOKEN)

    metrics = client.call_model(_container("http://ignored-by-the-runner"), "GET", "/metrics")
    assert metrics.status_code == 200 and metrics.json()["requests"] == 3  # the runner used its own address
    body = json.dumps({"candidate_url": "http://cand:8000", "percent": 10}).encode()
    split = client.call_model(_container(""), "PUT", "/_routing", body, {"X-Routing-Token": "tok"})
    assert split.status_code == 200 and _ModelServer.seen[-1]["body"]["percent"] == 10
    refused = client.call_model(_container(""), "PUT", "/_routing", body, {"X-Routing-Token": "wrong"})
    assert refused.status_code == 403  # the server's own refusal comes back as an answer

    with pytest.raises(ModelServerUnreachableError, match="not a container of deployment"):
        client.call_model(_container("", name="some-other-host"), "GET", "/metrics")
    with pytest.raises(ModelServerUnreachableError, match="not a model server route"):
        client.call_model(_container(""), "GET", "/admin")
    with pytest.raises(ModelServerUnreachableError, match="401"):
        RunnerDeployer(runner, "wrong-token").call_model(_container(""), "GET", "/metrics")


def test_the_scraper_reads_metrics_through_the_runner(
    runner: str, model_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.features.monitoring.scrape import ScrapeError, fetch_metrics

    monkeypatch.setattr(settings, "DEPLOY_NETWORK", "")
    monkeypatch.setattr(settings, "DEPLOY_RUNNER_URL", runner)
    monkeypatch.setattr(serving, "list_deployments", lambda: [_container(model_server)])
    assert fetch_metrics(_container(""))["instance"] == "i1"
    monkeypatch.setattr(serving, "list_deployments", list)
    with pytest.raises(ScrapeError):
        fetch_metrics(_container(""))


# ---------------------------------------------------------------------------------------------------- Kubernetes


def _kubectl(calls: list[list[str]], stdout: str = "") -> Any:
    def run(args: list[str], timeout: float) -> CompletedProcess[str]:
        calls.append(args)
        return CompletedProcess(args, 0, stdout=stdout, stderr="")

    return run


def _pod(name: str, app: str, ip: str, ready: bool = True, version: str | None = None) -> dict[str, Any]:
    labels = {k8s.NAME_LABEL: app, k8s.PART_OF_LABEL: k8s.PART_OF}
    if version:
        labels.update({k8s.ROLE_LABEL: k8s.CANDIDATE_ROLE, k8s.VERSION_LABEL: version})
    return {
        "metadata": {"name": name, "labels": labels},
        "status": {
            "phase": "Running",
            "podIP": ip,
            "startTime": "2026-12-19T10:00:00Z",
            "conditions": [{"type": "Ready", "status": "True" if ready else "False"}],
            "containerStatuses": [{"restartCount": 2}],
        },
    }


def test_pods_are_listed_like_containers_with_their_ip_as_endpoint() -> None:
    base = k8s.resource_name(DEPLOYMENT_ID)
    items = [
        _pod("p0", base, "10.0.0.5"),
        _pod("p1", base, "10.0.0.6", ready=False),
        _pod("c0", f"{base}-v3", "10.0.0.7", version="3"),
        _pod("x0", "llm-model-someoneelse", "10.0.0.8"),
    ]
    calls: list[list[str]] = []
    pods = k8s.list_pods(DEPLOYMENT_ID, "models", "kind-x", run=_kubectl(calls, json.dumps({"items": items})))
    assert calls[0][:2] == ["--context", "kind-x"] and "-n" in calls[0] and "models" in calls[0]
    by_name = {p["container"]: p for p in pods}
    assert set(by_name) == {"p0", "p1", "c0"}  # another deployment's pod is left out
    assert by_name["p0"]["endpoint"] == f"http://10.0.0.5:{serving.CONTAINER_PORT}"
    assert by_name["p0"]["status"] == "running" and by_name["p1"]["status"] != "running"
    assert by_name["c0"]["role"] == "candidate" and by_name["c0"]["model_version"] == 3
    assert by_name["p0"]["restart_count"] == 2 and by_name["p0"]["target"] == "kubernetes"
    with pytest.raises(DeploymentError, match="valid Kubernetes name"):
        k8s.list_pods(DEPLOYMENT_ID, "Bad_NS", run=_kubectl([]))


def test_manifests_carry_the_routing_token_and_a_candidate_gets_its_own_objects(tmp_path: Path) -> None:
    docs = {d["kind"]: d for d in k8s.render_manifests(DEPLOYMENT_ID, "img", routing_token="tok")}
    assert docs["Secret"]["stringData"] == {"ROUTING_TOKEN": "tok"}
    env = docs["Deployment"]["spec"]["template"]["spec"]["containers"][0]["env"]
    assert {"name": "ROUTING_TOKEN", "valueFrom": {"secretKeyRef": {"name": docs["Secret"]["metadata"]["name"],
                                                                    "key": "ROUTING_TOKEN"}}} in env  # fmt: skip

    calls: list[list[str]] = []
    built: list[dict[str, Any]] = []

    def builder(model_path: str, name: str, context_root: Path, report: Any, should_stop: Any, tag: str) -> Any:
        built.append({"name": name, "tag": tag})
        return tag, object(), context_root / name

    started = k8s.start_candidate_kubernetes(
        str(tmp_path), DEPLOYMENT_ID, 3, tmp_path, namespace="models", memory_limit="1g", cpus=1.0, registry="",
        kube_context="", api_key="key", report=lambda p, m: None, builder=builder, run=_kubectl(calls),
    )  # fmt: skip
    candidate = k8s.resource_name(DEPLOYMENT_ID, 3)
    assert started["candidate_url"] == f"http://{candidate}.models.svc.cluster.local"
    assert built[0]["tag"].endswith(":v3") and calls[0][:2] == ["apply", "-f"]
    applied = {d["kind"]: d for d in yaml.safe_load_all(Path(started["manifest"]).read_text())}
    labels = applied["Deployment"]["spec"]["template"]["metadata"]["labels"]
    assert labels[k8s.ROLE_LABEL] == "candidate" and labels[k8s.VERSION_LABEL] == "3"
    assert applied["Service"]["spec"]["selector"] == {k8s.NAME_LABEL: candidate}  # not the replicas' Service
    assert applied["Secret"]["stringData"] == {"API_KEY": "key"}  # a candidate never sets the split itself

    stop_calls: list[list[str]] = []
    k8s.stop_candidate_kubernetes(DEPLOYMENT_ID, 3, "models", "ctx", run=_kubectl(stop_calls))
    assert stop_calls[0][:3] == ["--context", "ctx", "delete"] and candidate in stop_calls[0]


class _ClusterDeployer:
    """Pods of one Kubernetes deployment; records the model server calls and candidate starts."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.started: list[dict[str, Any]] = []

    def kubernetes_pods(self, deployment_id: str, namespace: str, kube_context: str = "") -> list[dict[str, Any]]:
        return [
            {**_container(f"http://10.0.0.{i}:8000", f"p{i}"), "target": "kubernetes", "namespace": namespace}
            for i in (1, 2)
        ] + [{**_container("http://10.0.0.9:8000", "c0"), "role": "candidate", "target": "kubernetes"}]

    def call_model(self, container: dict[str, Any], method: str, path: str, body: bytes | None = None,
                   headers: dict[str, str] | None = None, timeout: float = 10.0) -> ModelAnswer:  # fmt: skip
        self.calls.append((container["container"], path, {**json.loads(body or b"{}"), **(headers or {})}))
        return ModelAnswer(200, b"{}", "application/json", 1.0)

    def start_candidate(self, model_path: str, deployment_id: str, version: int, context_root: Path, report: Any,
                        should_stop: Any, **options: Any) -> dict[str, Any]:  # fmt: skip
        self.started.append(options)
        return {"candidate_url": k8s.candidate_service_url(deployment_id, version, options["namespace"])}

    def list_deployments(self) -> list[dict[str, Any]]:
        return []


def _k8s_step(summary: str) -> dict[str, Any]:
    return {
        "job_id": DEPLOYMENT_ID,
        "status": "completed",
        "summary": summary,
        "settings": {"deployment_target": "kubernetes", "k8s_namespace": "models", "require_api_key": False},
    }


@pytest.mark.asyncio
async def test_a_kubernetes_rollout_starts_a_candidate_and_sets_the_split_on_every_pod(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.features.deployment import deployments as deployments_module
    from backend.core.features.deployment.deployments import ROUTING_TOKEN_SUFFIX, Deployments, new_secret_file
    from backend.core.features.rollouts import traffic as traffic_module
    from backend.core.features.rollouts.traffic import DockerTraffic, TrafficError

    monkeypatch.setattr(settings, "DATA_STORAGE_PATH", tmp_path)
    cluster = _ClusterDeployer()
    monkeypatch.setattr(deployments_module, "get_deployer", lambda: cluster)
    monkeypatch.setattr(traffic_module, "get_deployer", lambda: cluster)
    monkeypatch.setattr("backend.core.features.deployment.deployer.get_deployer", lambda: cluster)
    split = DockerTraffic(Deployments(run_store=None, registry=None))  # type: ignore[arg-type]

    with pytest.raises(TrafficError, match="not applied"):
        split.check(_k8s_step("Kubernetes manifests written for namespace models"))
    step = _k8s_step("Kubernetes manifests applied to namespace models (Deployment/x)")
    with pytest.raises(TrafficError, match="Run its deployment step again"):
        split.check(step)  # deployed before rollouts: no token
    new_secret_file(tmp_path / "deployments", DEPLOYMENT_ID, ROUTING_TOKEN_SUFFIX)
    split.check(step)

    url = await split.start_candidate(step, 3, str(tmp_path), lambda: False)
    assert url == f"http://{k8s.resource_name(DEPLOYMENT_ID, 3)}.models.svc.cluster.local"
    assert cluster.started[0]["target"] == "kubernetes" and cluster.started[0]["namespace"] == "models"
    await split.set_split(step, 3, 25)
    assert [c[0] for c in cluster.calls] == ["p1", "p2"]  # every replica pod, not the candidate
    assert all(c[1] == "/_routing" and c[2]["candidate_url"] == url and c[2]["percent"] == 25 for c in cluster.calls)
    assert all(c[2]["X-Routing-Token"] for c in cluster.calls)


def test_an_older_docker_deployment_is_pointed_at_the_in_place_upgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.features.rollouts.traffic import TrafficError, routing_token

    monkeypatch.setattr(settings, "DATA_STORAGE_PATH", tmp_path)
    with pytest.raises(TrafficError, match=f"deployments/{DEPLOYMENT_ID}/routing-token"):
        routing_token({"job_id": DEPLOYMENT_ID, "settings": {}})


@pytest.mark.asyncio
async def test_the_collector_scrapes_applied_kubernetes_deployments_pod_by_pod(tmp_path: Path) -> None:
    from backend.core.features.monitoring import MetricsCollector, MonitoringStore
    from backend.core.features.monitoring.histogram import empty

    class _Deployments:
        async def containers(self) -> dict[str, list[dict[str, Any]]] | None:
            return None  # no Docker at all: the cluster is still scraped

        async def steps(self, project_id: str | None = None) -> list[dict[str, Any]]:
            return [{**_k8s_step("Kubernetes manifests applied to namespace models"), "project_id": "p"}]

        async def kubernetes_pods(self, step: dict[str, Any]) -> list[dict[str, Any]]:
            return _ClusterDeployer().kubernetes_pods(DEPLOYMENT_ID, "models")

        async def served_version(self, project_id: str, step: dict[str, Any]) -> tuple[None, None]:
            return None, None

    class _Reports:
        async def latest_for_model(self, project_id: str, model_uri: str) -> None:
            return None

    scraped: list[str] = []
    now = datetime.now(UTC)

    def fetch(container: dict[str, Any], api_key: str) -> dict[str, Any]:
        scraped.append(container["container"])
        hist = empty()
        hist[2] = 5
        return {"instance": container["container"], "started_at": now.timestamp(), "requests": 5, "errors": 0,
                "latency_hist": hist, "class_counts": {}}  # fmt: skip

    store = MonitoringStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    try:
        collector = MetricsCollector(_Deployments(), _Reports(), store, fetch=fetch)  # type: ignore[arg-type]
        await collector.collect_once(now)
        assert sorted(scraped) == ["c0", "p1", "p2"]
        buckets = await store.buckets(DEPLOYMENT_ID, now.replace(second=0, microsecond=0))
        assert sum(b["requests"] for b in buckets) == 15
    finally:
        await store.close()


# ------------------------------------------------------------------------------------- older Docker deployments


class _FakeContainer:
    def __init__(self, name: str, port: str, labels: dict[str, str]) -> None:
        self.name = name
        self.labels = labels
        self.removed = False
        self.status = "running"
        self.attrs = {
            "HostConfig": {
                "PortBindings": {f"{serving.CONTAINER_PORT}/tcp": [{"HostIp": "127.0.0.1", "HostPort": port}]},
                "Memory": 1024,
                "NanoCpus": 2_000_000_000,
            },
            "Config": {"Env": ["NUM_THREADS=2", "API_KEY=old"]},
            "NetworkSettings": {"Networks": {"bridge": {}}, "Ports": {}},
            "RestartCount": 0,
        }

    def remove(self, force: bool = False) -> None:
        self.removed = True

    def reload(self) -> None:
        return None


class _FakeDocker:
    def __init__(self, containers: list[_FakeContainer]) -> None:
        self.existing = containers
        self.ran: list[dict[str, Any]] = []
        self.containers = self

    def list(self, all: bool = False, filters: dict[str, str] | None = None) -> list[_FakeContainer]:
        return self.existing

    def run(self, image: str, **kwargs: Any) -> _FakeContainer:
        self.ran.append({"image": image, **kwargs})
        made = _FakeContainer(kwargs["name"], "0", kwargs["labels"])
        made.attrs["NetworkSettings"]["Ports"] = kwargs["ports"] and {
            f"{serving.CONTAINER_PORT}/tcp": [{"HostPort": str(kwargs["ports"][f"{serving.CONTAINER_PORT}/tcp"][1])}]
        }
        return made


def test_an_older_deployment_is_rebuilt_and_its_replicas_recreated_on_the_same_ports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    label = {serving.LABEL: DEPLOYMENT_ID, f"{serving.LABEL}.replica": "0"}
    old = [_FakeContainer("llm-model-0f9e8d7c6b5a-0", "49100", label),
           _FakeContainer("llm-model-0f9e8d7c6b5a-v2", "49101", {**label, serving.ROLE_LABEL: "candidate"})]  # fmt: skip
    docker = _FakeDocker(old)
    probed: list[str] = []
    monkeypatch.setattr(settings, "DEPLOY_NETWORK", "")
    monkeypatch.setattr(serving, "_client", lambda: docker)
    monkeypatch.setattr(
        serving, "build_image", lambda *a, **k: ("llm-platform/model-0f9e8d7c6b5a:latest", None, tmp_path)
    )
    monkeypatch.setattr(serving, "wait_healthy", lambda containers, probes, timeout, stop: probed.extend(probes))

    result = serving.upgrade_replicas(str(tmp_path), DEPLOYMENT_ID, tmp_path, routing_token="tok", api_key="key")
    assert result["upgraded_containers"] == ["llm-model-0f9e8d7c6b5a-0"]  # the candidate is left alone
    assert old[0].removed and not old[1].removed
    (ran,) = docker.ran
    assert ran["name"] == "llm-model-0f9e8d7c6b5a-0" and ran["labels"] == label
    assert ran["ports"] == {f"{serving.CONTAINER_PORT}/tcp": ("127.0.0.1", 49100)}  # the endpoint does not change
    assert ran["environment"] == {"NUM_THREADS": "2", "API_KEY": "key", "ROUTING_TOKEN": "tok"}
    assert ran["mem_limit"] == 1024 and ran["nano_cpus"] == 2_000_000_000
    assert probed == ["http://localhost:49100"]

    docker.existing = [old[1]]
    with pytest.raises(DeploymentError, match="no containers to upgrade"):
        serving.upgrade_replicas(str(tmp_path), DEPLOYMENT_ID, tmp_path, routing_token="tok")
