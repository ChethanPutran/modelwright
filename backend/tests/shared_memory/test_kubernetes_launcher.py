"""D23 phase 7a: the kubernetes runtime runs each unit as a pod (against a fake CoreV1Api; a real cluster is in
the ``test_a_real_cluster_*`` tests when KUBERNETES_TEST_CONTEXT names one, e.g. ``kind create cluster`` then
KUBERNETES_TEST_CONTEXT=kind-kind; load the test image with ``kind load docker-image python:3.12-slim``)."""

from __future__ import annotations

import copy
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import pytest

from backend.core.pipeline.compute.agent.agent import NodeAgent
from backend.core.pipeline.compute.agent.launchers import kubernetes as k8s
from backend.core.pipeline.compute.agent.launchers import resolve_runtime
from backend.core.pipeline.compute.agent.launchers.base import EXIT_CODE_UNKNOWN, Availability, Handle
from backend.core.pipeline.compute.agent.launchers.kubernetes import KubernetesLauncher, pod_name
from backend.core.pipeline.compute.nodes import ComputeUnit, GpuInfo, Node, NodeKind, Runtime
from backend.core.pipeline.compute.plan import NodePlan
from backend.core.platform.config import settings

NODE = "gpu-cluster"
DNS_LABEL = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")


class ApiError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status


class FakeCoreV1:
    """The part of ``kubernetes.client.CoreV1Api`` the launcher uses, over dicts."""

    def __init__(self) -> None:
        self.pods: dict[str, dict[str, Any]] = {}
        self.deleted: list[tuple[str, int | None]] = []
        self.fail_list = False

    def list_namespaced_pod(self, namespace: str, label_selector: str = "", limit: int | None = None) -> Any:
        if self.fail_list:
            raise ApiError(403)
        key, _, value = label_selector.partition("=")
        items = [p for p in self.pods.values() if not key or p["metadata"]["labels"].get(key) == value]
        return {"items": items}

    def create_namespaced_pod(self, namespace: str, body: dict[str, Any]) -> None:
        pod = copy.deepcopy(body)
        pod["status"] = {"phase": "Pending"}
        self.pods[body["metadata"]["name"]] = pod

    def read_namespaced_pod(self, name: str, namespace: str) -> dict[str, Any]:
        if name not in self.pods:
            raise ApiError(404)
        return self.pods[name]

    def delete_namespaced_pod(self, name: str, namespace: str, grace_period_seconds: int | None = None) -> None:
        self.deleted.append((name, grace_period_seconds))
        if name not in self.pods:
            raise ApiError(404)
        if grace_period_seconds == 0:
            del self.pods[name]
        else:
            self.pods[name]["metadata"]["deletion_timestamp"] = datetime.now(UTC)

    # test helpers
    def run(self, name: str) -> None:
        self.pods[name]["status"] = {"phase": "Running", "container_statuses": [{"state": {"running": {}}}]}

    def end(self, name: str, code: int) -> None:
        phase = "Succeeded" if code == 0 else "Failed"
        state = {"terminated": {"exit_code": code}}
        self.pods[name]["status"] = {"phase": phase, "container_statuses": [{"state": state}]}


@pytest.fixture
def cluster(monkeypatch: pytest.MonkeyPatch) -> FakeCoreV1:
    monkeypatch.setattr(settings, "COMPUTE_WORKER_IMAGE", "registry.example/mw-worker:1")
    monkeypatch.setattr(settings, "ARTIFACT_STORE", "s3")
    monkeypatch.setattr(settings, "COMPUTE_KUBERNETES_PULL_SECRET", "")
    return FakeCoreV1()


def _unit(name: str = "gpu0", **kwargs: Any) -> ComputeUnit:
    return ComputeUnit.make(NODE, name, **kwargs)


COMMAND = [
    "/venv/bin/python",
    "-m",
    "backend.core.pipeline.engine.orchestration.runner",
    "pipeline-worker",
    "--gpus",
    "2,3",
]


def test_a_unit_becomes_a_pod_with_its_gpus_limits_labels_and_spec(cluster: FakeCoreV1) -> None:
    unit = _unit(gpus=[2, 3], cpu_cores=4, memory_gb=16)
    env = {"REDIS_URL": "redis://redis:6379/0", "MW_JOIN": "x", "HOME": "/root", "S3_BUCKET": "runs"}
    launcher = KubernetesLauncher(cluster, namespace="mw")
    handle = launcher.start(unit, COMMAND, env)
    pod = cluster.pods[handle.native]
    assert pod["metadata"]["namespace"] == "mw" and DNS_LABEL.match(pod["metadata"]["name"])
    assert json.loads(pod["metadata"]["annotations"][k8s.SPEC_ANNOTATION]) == unit.model_dump(mode="json")
    assert pod["metadata"]["labels"][k8s.NODE_LABEL] == NODE
    spec = pod["spec"]
    assert spec["restartPolicy"] == "Never" and spec["terminationGracePeriodSeconds"] == 24 * 3600
    container = spec["containers"][0]
    assert container["image"] == "registry.example/mw-worker:1"
    assert container["command"][0] == "python" and container["command"][-1] == "0,1"  # renumbered inside the pod
    assert container["resources"] == {
        "requests": {"cpu": "4.0", "memory": "16384Mi"},
        "limits": {"cpu": "4.0", "memory": "16384Mi", "nvidia.com/gpu": "2"},
    }
    passed = {e["name"]: e["value"] for e in container["env"]}
    assert passed["REDIS_URL"] == env["REDIS_URL"] and passed["S3_BUCKET"] == "runs" and "HOME" not in passed
    assert passed["RUNTIME_PATH"] == "/app/var" and passed["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert spec["volumes"] == [{"name": "runtime", "emptyDir": {}}]
    assert "imagePullSecrets" not in spec


def test_pod_names_are_dns_labels_and_distinct() -> None:
    ids = ["Lab_Box.1/GPU0", "lab-box-1/gpu0", "x" * 80 + "/gpu0", "x" * 80 + "/gpu1", "a/b"]
    names = [pod_name(i) for i in ids]
    assert all(DNS_LABEL.match(n) and len(n) <= 63 for n in names)
    assert len(set(names)) == len(names)


def test_the_pod_status_is_the_workers_exit_code(cluster: FakeCoreV1) -> None:
    launcher = KubernetesLauncher(cluster, namespace="mw")
    handle = launcher.start(_unit(), COMMAND, {})
    assert launcher.status(handle) is None  # pending: waiting to be scheduled
    cluster.run(handle.native)
    assert launcher.status(handle) is None
    cluster.end(handle.native, 3)
    assert launcher.status(handle) == 3
    cluster.end(handle.native, 0)
    assert launcher.status(handle) == 0
    cluster.pods[handle.native]["status"] = {
        "phase": "Pending",
        "container_statuses": [{"state": {"waiting": {"reason": "ImagePullBackOff", "message": "not found"}}}],
    }
    assert launcher.status(handle) == EXIT_CODE_UNKNOWN  # it would never start
    launcher.forget(handle)
    assert handle.native not in cluster.pods and launcher.status(handle) == EXIT_CODE_UNKNOWN


def test_a_graceful_stop_drains_and_a_hard_stop_deletes_at_once(cluster: FakeCoreV1) -> None:
    launcher = KubernetesLauncher(cluster, namespace="mw")
    handle = launcher.start(_unit(), COMMAND, {})
    cluster.run(handle.native)
    launcher.stop(handle, graceful=True)
    assert cluster.deleted[-1] == (handle.native, None)  # the pod's own grace period: SIGTERM, then time to drain
    assert launcher.status(handle) is None  # still finishing its step
    launcher.stop(handle, graceful=False)
    assert cluster.deleted[-1] == (handle.native, 0)
    assert launcher.status(handle) == EXIT_CODE_UNKNOWN
    launcher.stop(handle, graceful=False)  # already gone: no error


def test_a_restarted_agent_adopts_running_pods_of_its_node_only(cluster: FakeCoreV1) -> None:
    launcher = KubernetesLauncher(cluster, namespace="mw")
    running = launcher.start(_unit("gpu0"), COMMAND, {})
    cluster.run(running.native)
    finished = launcher.start(_unit("gpu1"), COMMAND, {})
    cluster.end(finished.native, 1)
    other = KubernetesLauncher(cluster, namespace="mw").start(ComputeUnit.make("other-node", "gpu0"), COMMAND, {})
    cluster.run(other.native)
    clash = copy.deepcopy(cluster.pods[running.native])  # another node whose id maps to the same label
    clash["metadata"]["name"] = "mw-unit-clash"
    clash["metadata"]["annotations"][k8s.NODE_ANNOTATION] = "Gpu_Cluster"
    cluster.pods["mw-unit-clash"] = clash

    adopted = KubernetesLauncher(cluster, namespace="mw").adopt_all(NODE)
    assert [(h.unit_id, h.adopted, u.id) for h, u in adopted] == [(f"{NODE}/gpu0", True, f"{NODE}/gpu0")]
    assert finished.native not in cluster.pods and other.native in cluster.pods


def test_the_runtime_needs_an_image_an_object_store_and_a_reachable_cluster(
    cluster: FakeCoreV1, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = KubernetesLauncher(cluster, namespace="mw")
    assert launcher.availability() == Availability(True)
    monkeypatch.setattr(settings, "ARTIFACT_STORE", "local")
    assert "set ARTIFACT_STORE to s3, gcs or azure" in launcher.availability().reason
    monkeypatch.setattr(settings, "ARTIFACT_STORE", "s3")
    cluster.fail_list = True
    assert "cannot list pods in mw" in launcher.availability().reason
    monkeypatch.setattr(settings, "COMPUTE_WORKER_IMAGE", "")
    assert not launcher.availability().available


def test_without_a_cluster_the_runtime_says_why(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pytest.importorskip("kubernetes")
    from kubernetes.config import kube_config

    monkeypatch.setattr(settings, "COMPUTE_WORKER_IMAGE", "img")
    monkeypatch.setattr(settings, "ARTIFACT_STORE", "s3")
    monkeypatch.setattr(settings, "COMPUTE_KUBERNETES_CONTEXT", "")
    monkeypatch.setenv("KUBECONFIG", str(tmp_path / "missing"))
    # The client read KUBECONFIG when it was imported: point its default at nothing too, or a machine with a cluster
    # configured (a developer's, or CI's kind) finds ~/.kube/config.
    monkeypatch.setattr(kube_config, "KUBE_CONFIG_DEFAULT_LOCATION", str(tmp_path / "missing"))
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    reason = KubernetesLauncher(namespace="mw").availability().reason
    assert "no Kubernetes cluster is configured" in reason


def test_a_pull_secret_is_named_in_the_pod(cluster: FakeCoreV1, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "COMPUTE_KUBERNETES_PULL_SECRET", "registry-creds")
    handle = KubernetesLauncher(cluster, namespace="mw").start(_unit(), COMMAND, {})
    assert cluster.pods[handle.native]["spec"]["imagePullSecrets"] == [{"name": "registry-creds"}]


# -- the agent ------------------------------------------------------------------------------------------------------


class FakeLauncher:
    id: ClassVar[str] = "process"

    def __init__(self) -> None:
        self.started: list[tuple[ComputeUnit, list[str]]] = []

    def availability(self) -> Availability:
        return Availability(True)

    def start(self, unit: ComputeUnit, command: list[str], env: dict[str, str]) -> Handle:
        self.started.append((unit, command))
        return Handle(unit_id=unit.id, pid=1)

    def stop(self, handle: Handle, graceful: bool) -> None:
        pass

    def status(self, handle: Handle) -> int | None:
        return None

    def adopt_all(self, node_id: str) -> list[tuple[Handle, ComputeUnit]]:
        return []

    def forget(self, handle: Handle) -> None:
        pass


class FakeKubernetes(FakeLauncher):
    id: ClassVar[str] = "kubernetes"


def test_auto_runs_a_kubernetes_nodes_units_as_pods_with_the_images_python() -> None:
    assert resolve_runtime(Runtime.AUTO, [], kubernetes_node=True) == Runtime.KUBERNETES
    assert resolve_runtime(Runtime.PROCESS, [], kubernetes_node=True) == Runtime.PROCESS
    process, pods = FakeLauncher(), FakeKubernetes()
    agent = NodeAgent(
        NODE,
        process,
        python="/venv/bin/python",
        base_env={},
        read_gpus=lambda: [GpuInfo(index=0)],
        launchers={"process": process, "kubernetes": pods},
    )
    spark_unit = ComputeUnit.make(NODE, "cpu0", environment="spark")  # no local interpreter needed: the image has it
    agent.reconcile(NodePlan(version=1, node=Node(id=NODE, kind=NodeKind.KUBERNETES), units=[spark_unit]))
    assert [u.id for u, _ in pods.started] == [spark_unit.id] and not process.started
    assert agent.heartbeat().runtime == "kubernetes"


# --- against a real cluster (kind in CI; .github/workflows/backend.yml) -------------------------------------------------

real_cluster = pytest.mark.skipif(
    not os.environ.get("KUBERNETES_TEST_CONTEXT"), reason="KUBERNETES_TEST_CONTEXT names no cluster"
)
# A worker that drains: SIGTERM is noted and ignored, as the worker finishes its step before it leaves.
DRAINING = ["python", "-c", "import signal, time; signal.signal(signal.SIGTERM, lambda *_: None); time.sleep(600)"]


@pytest.fixture
def real_launcher(monkeypatch: pytest.MonkeyPatch) -> KubernetesLauncher:
    monkeypatch.setattr(settings, "COMPUTE_KUBERNETES_CONTEXT", os.environ["KUBERNETES_TEST_CONTEXT"])
    monkeypatch.setattr(settings, "COMPUTE_WORKER_IMAGE", os.environ.get("KUBERNETES_TEST_IMAGE", "python:3.12-slim"))
    monkeypatch.setattr(settings, "ARTIFACT_STORE", "s3")
    monkeypatch.setattr(settings, "COMPUTE_KUBERNETES_DRAIN_SECONDS", 60)
    launcher = KubernetesLauncher(namespace=os.environ.get("KUBERNETES_TEST_NAMESPACE", "default"))
    assert launcher.availability().available, launcher.availability().reason
    return launcher


def _wait(check: Any, seconds: float = 180) -> Any:
    import time

    deadline = time.monotonic() + seconds
    while not (result := check()) and time.monotonic() < deadline:
        time.sleep(1)
    return result


@real_cluster
def test_a_real_cluster_runs_a_unit_pod(real_launcher: KubernetesLauncher) -> None:
    """A pod of a small image starts, runs and reports its exit code."""
    unit = ComputeUnit.make("kind-test", "cpu0", cpu_cores=0.5, memory_gb=0.25)
    handle = real_launcher.start(unit, ["python", "-c", "import sys; sys.exit(7)"], {})  # the image's python
    try:
        assert _wait(lambda: real_launcher.status(handle) is not None)
        assert real_launcher.status(handle) == 7
    finally:
        real_launcher.forget(handle)


@real_cluster
def test_a_real_cluster_drains_adopts_and_stops_a_running_unit(real_launcher: KubernetesLauncher) -> None:
    """A running pod is adopted by a restarted agent; a graceful stop leaves it draining (still running) until a hard
    stop removes it."""
    unit = ComputeUnit.make("kind-drain", "cpu0", cpu_cores=0.5, memory_gb=0.25)
    handle = real_launcher.start(unit, DRAINING, {})
    try:
        def phase() -> str | None:
            pod = real_launcher._core().read_namespaced_pod(handle.native, real_launcher.namespace())
            return k8s._field(pod, "status", "phase")

        assert _wait(lambda: phase() == "Running"), phase()
        assert real_launcher.status(handle) is None

        restarted = KubernetesLauncher(namespace=real_launcher.namespace())  # a new agent finds what is running
        assert [(h.native, u.id) for h, u in restarted.adopt_all("kind-drain")] == [(handle.native, unit.id)]

        real_launcher.stop(handle, graceful=True)
        assert real_launcher.status(handle) is None  # draining: deletion asked, the worker still finishing
        real_launcher.stop(handle, graceful=False)
        assert _wait(lambda: real_launcher.status(handle) == EXIT_CODE_UNKNOWN, 90)
        assert restarted.adopt_all("kind-drain") == []
    finally:
        real_launcher.forget(handle)


@real_cluster
def test_a_real_cluster_reports_an_image_that_cannot_be_pulled(
    real_launcher: KubernetesLauncher, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pod whose image never arrives is reported as exited, so the agent restarts or gives up instead of waiting."""
    monkeypatch.setattr(settings, "COMPUTE_WORKER_IMAGE", "registry.invalid/modelwright/no-such-worker:0")
    unit = ComputeUnit.make("kind-stuck", "cpu0", cpu_cores=0.5, memory_gb=0.25)
    handle = real_launcher.start(unit, ["python", "-c", "pass"], {})
    try:
        assert _wait(lambda: real_launcher.status(handle) == EXIT_CODE_UNKNOWN, 120)
    finally:
        real_launcher.forget(handle)
