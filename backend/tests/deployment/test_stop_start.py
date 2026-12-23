"""Stop and Start of a deployment (D26 §5.6, ISS-0548): Docker containers are stopped and kept with their image and
keys; a Kubernetes deployment is scaled to 0 and back (ISS-0551, kubectl faked)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from backend.core.engines.ml.serving import deploy
from backend.core.features.deployment import deployments as deployments_module
from backend.core.features.deployment.deployments import DeploymentRequestError, Deployments
from backend.core.platform.config import settings

DEPLOYMENT = "0f9e8d7c-6b5a-4321-9876-543210fedcba"


class Replica:
    def __init__(self, name: str, role: str | None = None) -> None:
        self.name = name
        self.labels = {deploy.ROLE_LABEL: role} if role else {}
        self.calls: list[tuple[str, Any]] = []

    def update(self, **kwargs: Any) -> None:
        self.calls.append(("update", kwargs["restart_policy"]["Name"]))

    def stop(self, timeout: int) -> None:
        self.calls.append(("stop", timeout))

    def start(self) -> None:
        self.calls.append(("start", None))


def test_stop_keeps_the_replicas_and_leaves_rollout_candidates_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    replicas = [Replica("r0"), Replica("r1"), Replica("cand", "candidate")]
    monkeypatch.setattr(deploy, "_client", lambda: object())
    monkeypatch.setattr(deploy, "stack_containers", lambda client, deployment_id: replicas)
    assert deploy.stop_containers(DEPLOYMENT) == {"deployment_id": DEPLOYMENT, "stopped_containers": ["r0", "r1"]}
    assert replicas[0].calls == [("update", "no"), ("stop", deploy.RESTART_TIMEOUT_SECONDS)]  # no auto-restart
    assert replicas[2].calls == []


def test_start_restores_the_restart_policy_and_waits_for_health(monkeypatch: pytest.MonkeyPatch) -> None:
    replicas = [Replica("r0"), Replica("r1")]
    waited: list[list[str]] = []
    monkeypatch.setattr(settings, "DEPLOY_NETWORK", "")
    monkeypatch.setattr(deploy, "_client", lambda: object())
    monkeypatch.setattr(deploy, "stack_containers", lambda client, deployment_id: replicas)
    ports = {"r0": 8101, "r1": 8102}
    monkeypatch.setattr(deploy, "_published_port", lambda c: ports[c.name])
    monkeypatch.setattr(deploy, "wait_healthy", lambda containers, probes, timeout, should_stop: waited.append(probes))
    assert deploy.start_containers(DEPLOYMENT)["started_containers"] == ["r0", "r1"]
    assert replicas[0].calls == [("update", "unless-stopped"), ("start", None)]
    assert waited == [["http://localhost:8101", "http://localhost:8102"]]


class FakeRunStore:
    def __init__(self, target: str = "docker", status: str = "completed", summary: str = "") -> None:
        self.step = {
            "job_id": DEPLOYMENT,
            "execution_id": "run-1",
            "node_id": "deploy",
            "status": status,
            "settings": {"deployment_target": target, "replicas": 3, "k8s_namespace": "ml"},
            "project_id": "default",
            "outputs": {"endpoint": "http://x"},
            "summary": summary,
            "started_at": None,
            "ended_at": None,
        }

    async def deployment_policies(self, job_ids: list[str]) -> dict[str, dict[str, Any]]:
        return {}

    async def steps(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        return [self.step]


class FakeDeployer:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def stop(self, deployment_id: str) -> dict[str, Any]:
        self.calls.append("stop")
        return {"stopped_containers": ["r0"]}

    def start(self, deployment_id: str) -> dict[str, Any]:
        self.calls.append("start")
        return {"started_containers": ["r0"]}

    def kubernetes_scale(
        self, deployment_id: str, namespace: str, replicas: int, kube_context: str = "", wait: bool = False
    ) -> dict[str, Any]:
        self.calls.append(f"scale {namespace} {replicas}{' wait' if wait else ''}")
        return {"replicas": replicas}


def _service(
    monkeypatch: pytest.MonkeyPatch, store: FakeRunStore, rollout: str | None = None
) -> tuple[Deployments, FakeDeployer]:
    deployer = FakeDeployer()
    monkeypatch.setattr(deployments_module, "get_deployer", lambda: deployer)

    async def containers() -> dict[str, list[dict[str, Any]]]:
        return {DEPLOYMENT: []}

    async def active(deployment_id: str) -> str | None:
        return rollout

    service = Deployments(store, registry=None, active_rollout=active)  # type: ignore[arg-type]
    monkeypatch.setattr(service, "_containers", containers)

    async def summary(project: str, step: dict[str, Any], listed: Any) -> dict[str, Any]:
        return {"deployment_id": DEPLOYMENT, "status": "stopped"}

    monkeypatch.setattr(service, "_summary", summary)
    return service, deployer


def test_the_service_stops_and_starts_a_docker_deployment(monkeypatch: pytest.MonkeyPatch) -> None:
    service, deployer = _service(monkeypatch, FakeRunStore())
    assert asyncio.run(service.stop("default", DEPLOYMENT))["status"] == "stopped"
    assert asyncio.run(service.start("default", DEPLOYMENT))["deployment_id"] == DEPLOYMENT
    assert deployer.calls == ["stop", "start"]


@pytest.mark.parametrize(
    ("store", "rollout", "says"),
    [
        (FakeRunStore("kubernetes"), None, "applied to a Kubernetes cluster"),  # manifests only written
        (FakeRunStore("aws_sagemaker"), None, "running in Docker"),
        (FakeRunStore(status="failed"), None, "running in Docker"),
        (FakeRunStore("kubernetes", summary="applied to ml"), "ro_1", "End the rollout"),
        (FakeRunStore(), "ro_1", "End the rollout"),
    ],
)
def test_stop_is_refused_where_it_does_not_apply(
    store: FakeRunStore, rollout: str | None, says: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, deployer = _service(monkeypatch, store, rollout)
    with pytest.raises(DeploymentRequestError, match=says):
        asyncio.run(service.stop("default", DEPLOYMENT))
    assert deployer.calls == []


def test_the_service_scales_an_applied_kubernetes_deployment_to_zero_and_back(monkeypatch: pytest.MonkeyPatch) -> None:
    service, deployer = _service(monkeypatch, FakeRunStore("kubernetes", summary="Deployment applied to ml"))
    pods: list[dict[str, Any]] = []

    async def kubernetes_pods(step: dict[str, Any]) -> list[dict[str, Any]]:
        return pods

    monkeypatch.setattr(service, "kubernetes_pods", kubernetes_pods)

    async def summary(project: str, step: dict[str, Any], listed: Any) -> dict[str, Any]:
        return {"deployment_id": DEPLOYMENT, "status": "unknown", "replicas_ready": 0, "replicas_desired": 3}

    monkeypatch.setattr(service, "_summary", summary)
    assert asyncio.run(service.stop("default", DEPLOYMENT))["status"] == "stopped"  # no pods left
    pods.extend({"status": "running", "role": None} for _ in range(2))
    pods.append({"status": "running", "role": "candidate"})
    started = asyncio.run(service.start("default", DEPLOYMENT))
    assert started["status"] == "degraded" and started["replicas_ready"] == 2  # 2 of 3 ready; the candidate not counted
    assert deployer.calls == ["scale ml 0", "scale ml 3 wait"]  # Start waits for the rollout before keys are pushed
