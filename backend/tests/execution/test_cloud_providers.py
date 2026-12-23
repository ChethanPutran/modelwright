"""D23 phase 7b: Lambda Cloud and RunPod targets create a machine, start a worker that joins with its one-time token,
and delete the machine again (against faked HTTP APIs; no provider account is used)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from backend.core.pipeline.compute.cloud.base import (
    CloudComputeConfigError,
    CloudComputeError,
    JoinCommand,
    ProvisionSpec,
)
from backend.core.pipeline.compute.cloud.lambda_cloud import LambdaCloudTarget
from backend.core.pipeline.compute.cloud.provisioning import CloudMachineStore, provision_machine, terminate_machine
from backend.core.pipeline.compute.cloud.runpod import RunPodTarget
from backend.core.platform.config import settings

JOIN = JoinCommand(env={"MW_JOIN_TOKEN": "mwj_x"}, command="join")


class FakeSsh:
    def __init__(self, unreachable: int = 0) -> None:
        self.commands: list[tuple[str, str]] = []
        self.stdin: list[str] = []
        self.unreachable = unreachable  # the first n logins fail (sshd still starting)

    def run(self, host: str, user: str, key_path: str, command: str, stdin: str = "") -> tuple[int, str, str]:
        if self.unreachable:
            self.unreachable -= 1
            raise CloudComputeError(f"Could not reach {host} over SSH: connection refused")
        self.commands.append((host, command))
        if stdin:
            self.stdin.append(stdin)
        if command == "hostname":
            return 0, "lambda-vm-1\n", ""
        if command.startswith("nohup"):
            return 0, "777\n", ""
        return 0, "", ""


class FakeRegistrations:
    async def add(self, *args: object) -> None:
        self.added = args


class Api:
    """A provider API: ``routes`` maps (method, path) to a handler returning (status, json)."""

    def __init__(self, base: str) -> None:
        self.base = base
        self.calls: list[tuple[str, str, Any]] = []
        self.routes: dict[tuple[str, str], Any] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        path = request.url.path
        self.calls.append((request.method, path, body))
        assert request.headers["authorization"] == "Bearer key-123"
        handler = self.routes.get((request.method, path))
        if handler is None:
            return httpx.Response(404, json={"error": {"code": "not-found", "message": f"no {path}"}})
        status, payload = handler(body)
        return httpx.Response(status, json=payload) if payload is not None else httpx.Response(status)

    def client(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture(autouse=True)
def _settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "ORCHESTRATION_BACKEND", "shared_memory")
    monkeypatch.setattr(settings, "REDIS_URL", "redis://:pw@203.0.113.1:6379/0")
    monkeypatch.setattr(settings, "COMPUTE_CLOUD_SSH_KEY_PATH", "/keys/id")
    monkeypatch.setattr(settings, "COMPUTE_LAMBDA_API_KEY", "key-123")
    monkeypatch.setattr(settings, "COMPUTE_LAMBDA_API_URL", "https://cloud.lambda.test/api/v1/")
    monkeypatch.setattr(settings, "COMPUTE_LAMBDA_SSH_KEY_NAME", "mw-key")
    monkeypatch.setattr(settings, "COMPUTE_WORKER_PACKAGE", "modelwright-worker==1.0")
    monkeypatch.setattr(settings, "COMPUTE_RUNPOD_API_KEY", "key-123")
    monkeypatch.setattr(settings, "COMPUTE_RUNPOD_API_URL", "https://api.runpod.test/v2")
    monkeypatch.setattr(settings, "COMPUTE_WORKER_IMAGE", "ghcr.io/example/mw-worker:cu")


# -- Lambda --------------------------------------------------------------------------------------------------------


def _lambda_api(statuses: list[str]) -> Api:
    api = Api("https://cloud.lambda.test/api/v1")
    seen = iter(statuses)
    api.routes[("POST", "/api/v1/instance-operations/launch")] = lambda body: (200, {"data": {"instance_ids": ["i-1"]}})

    def instance(_body: Any) -> tuple[int, Any]:
        status = next(seen, statuses[-1])
        return 200, {"data": {"id": "i-1", "status": status, "ip": "198.51.100.7" if status == "active" else None}}

    api.routes[("GET", "/api/v1/instances/i-1")] = instance
    api.routes[("POST", "/api/v1/instance-operations/terminate")] = lambda body: (
        200,
        {"data": {"terminated_instances": [{"id": "i-1", "status": "terminating"}]}},
    )
    return api


def test_lambda_launches_an_instance_waits_and_starts_the_worker_over_ssh(tmp_path: Path) -> None:
    api, ssh, clock = _lambda_api(["booting", "booting", "active"]), FakeSsh(unreachable=2), Clock()
    deps = {"transport": api.client(), "ssh": ssh, "sleep": clock.sleep, "clock": clock}
    store = CloudMachineStore(tmp_path / "m.json")
    spec = ProvisionSpec(instance_type="gpu_1x_a10", region="us-east-1", gpu_hour_rate=0.75, label="a10")
    machine = asyncio.run(provision_machine("lambda", spec, FakeRegistrations(), "u1", store, **deps))  # type: ignore[arg-type]

    launch = api.calls[0]
    assert launch[2] == {
        "region_name": "us-east-1",
        "instance_type_name": "gpu_1x_a10",
        "ssh_key_names": ["mw-key"],
        "name": "a10",
    }
    assert machine.provider == "lambda" and machine.instance_id == "i-1" and machine.host == "198.51.100.7"
    assert machine.machine_id == "lambda-vm-1" and machine.process_id == "777" and machine.gpu_hour_rate == 0.75
    start = ssh.commands[-1][1]
    assert "pip install modelwright-worker==1.0" in start and "mwj_" not in start  # the token is in the env file
    assert "MW_JOIN_TOKEN=mwj_" in ssh.stdin[-1]
    assert start.index("pip install") < start.index("node-agent")  # installed first, then the agent joins

    asyncio.run(terminate_machine(machine.id, store, **deps))
    assert ssh.commands[-1][1].startswith("kill 777")  # the worker drains first
    assert api.calls[-1] == ("POST", "/api/v1/instance-operations/terminate", {"instance_ids": ["i-1"]})
    assert store.all()[0].status == "terminated"


def test_lambda_deletes_an_instance_that_never_becomes_usable() -> None:
    api, clock = _lambda_api(["booting", "unhealthy"]), Clock()
    target = LambdaCloudTarget(transport=api.client(), ssh=FakeSsh(), sleep=clock.sleep, clock=clock)
    with pytest.raises(CloudComputeError, match="unhealthy"):
        target.provision(ProvisionSpec(instance_type="gpu_1x_a10", region="us-east-1"), JOIN)
    assert api.calls[-1][1] == "/api/v1/instance-operations/terminate"

    stuck, clock = _lambda_api(["active"]), Clock()
    unreachable = LambdaCloudTarget(
        transport=stuck.client(), ssh=FakeSsh(unreachable=10_000), sleep=clock.sleep, clock=clock
    )
    with pytest.raises(CloudComputeError, match="over SSH"):
        unreachable.provision(ProvisionSpec(instance_type="gpu_1x_a10", region="us-east-1"), JOIN)
    assert stuck.calls[-1][1] == "/api/v1/instance-operations/terminate"


def test_lambda_reports_what_is_missing_and_what_the_api_said(monkeypatch: pytest.MonkeyPatch) -> None:
    api = _lambda_api(["active"])
    api.routes[("POST", "/api/v1/instance-operations/launch")] = lambda body: (
        400,
        {"error": {"code": "global/invalid-parameters", "message": "Not enough capacity"}},
    )
    target = LambdaCloudTarget(transport=api.client(), ssh=FakeSsh())
    with pytest.raises(CloudComputeError, match=r"HTTP 400\): Not enough capacity"):
        target.provision(ProvisionSpec(instance_type="gpu_1x_a10", region="us-east-1"), JOIN)
    with pytest.raises(CloudComputeConfigError, match="instance type"):
        target.provision(ProvisionSpec(region="us-east-1"), JOIN)
    monkeypatch.setattr(settings, "COMPUTE_WORKER_PACKAGE", "")
    with pytest.raises(CloudComputeConfigError, match="COMPUTE_WORKER_PACKAGE"):
        target.provision(ProvisionSpec(instance_type="gpu_1x_a10", region="us-east-1"), JOIN)
    monkeypatch.setattr(settings, "COMPUTE_LAMBDA_API_KEY", "")
    with pytest.raises(CloudComputeConfigError, match="COMPUTE_LAMBDA_API_KEY"):
        LambdaCloudTarget(ssh=FakeSsh())._client()


# -- RunPod --------------------------------------------------------------------------------------------------------


def _runpod_api(statuses: list[str]) -> Api:
    api = Api("https://api.runpod.test/v2")
    seen = iter(statuses)
    api.routes[("POST", "/v2/pods")] = lambda body: (201, {"id": "pod-7", "status": "PROVISIONING"})
    api.routes[("GET", "/v2/pods/pod-7")] = lambda body: (200, {"id": "pod-7", "status": next(seen, statuses[-1])})
    api.routes[("DELETE", "/v2/pods/pod-7")] = lambda body: (204, None)
    return api


def test_runpod_runs_the_worker_image_with_the_join_command_and_deletes_the_pod(tmp_path: Path) -> None:
    api, clock = _runpod_api(["PROVISIONING", "STARTING", "RUNNING"]), Clock()
    deps = {"transport": api.client(), "sleep": clock.sleep, "clock": clock}
    store = CloudMachineStore(tmp_path / "m.json")
    spec = ProvisionSpec(instance_type="NVIDIA GeForce RTX 4090", gpu_count=2, region="EU-RO-1", gpu_hour_rate=0.7)
    machine = asyncio.run(provision_machine("runpod", spec, FakeRegistrations(), "u1", store, **deps))  # type: ignore[arg-type]

    body = api.calls[0][2]
    assert body["image"] == "ghcr.io/example/mw-worker:cu" and body["gpu"] == {
        "id": "NVIDIA GeForce RTX 4090",
        "count": 2,
    }
    assert body["cloud"] == "SECURE" and body["disk"] == 50 and body["dataCenterIds"] == ["EU-RO-1"]
    shell, flag, command = body["cmd"]
    assert (shell, flag) == ("sh", "-c") and "mwj_" not in command  # the secrets are the pod's environment
    assert body["env"]["MW_JOIN_TOKEN"].startswith("mwj_") and body["env"]["REDIS_URL"].startswith("redis://")
    assert command.endswith(f"node-agent --node-id {machine.machine_id}")  # the machine id that keys the price
    assert machine.provider == "runpod" and machine.instance_id == "pod-7" and machine.machine_id.startswith("runpod-")

    asyncio.run(terminate_machine(machine.id, store, **deps))
    assert api.calls[-1][:2] == ("DELETE", "/v2/pods/pod-7") and store.all()[0].status == "terminated"


def test_runpod_deletes_a_pod_that_fails_to_start_and_ignores_one_already_gone() -> None:
    api, clock = _runpod_api(["STARTING", "ERROR"]), Clock()
    target = RunPodTarget(transport=api.client(), sleep=clock.sleep, clock=clock)
    with pytest.raises(CloudComputeError, match="error"):
        target.provision(ProvisionSpec(instance_type="NVIDIA A40"), JOIN)
    assert api.calls[-1][:2] == ("DELETE", "/v2/pods/pod-7")

    del api.routes[("DELETE", "/v2/pods/pod-7")]
    target._delete("pod-7")  # 404: nothing left to delete


def test_runpod_needs_a_gpu_type_and_an_image(monkeypatch: pytest.MonkeyPatch) -> None:
    target = RunPodTarget(transport=_runpod_api(["RUNNING"]).client())
    with pytest.raises(CloudComputeConfigError, match="GPU type"):
        target.provision(ProvisionSpec(), JOIN)
    monkeypatch.setattr(settings, "COMPUTE_WORKER_IMAGE", "")
    with pytest.raises(CloudComputeConfigError, match="COMPUTE_WORKER_IMAGE"):
        target.provision(ProvisionSpec(instance_type="NVIDIA A40"), JOIN)


def test_a_new_machines_host_key_is_pinned_and_a_reused_address_forgotten(tmp_path: Path) -> None:
    from backend.core.pipeline.compute.cloud.ssh_gpu import forget_host, pin_host_key

    known = tmp_path / "compute_known_hosts"
    pin_host_key("198.51.100.7", "ssh-ed25519", "AAAAold", known)
    pin_host_key("198.51.100.8", "ssh-ed25519", "AAAAother", known)
    assert oct(known.stat().st_mode & 0o777) == "0o600"
    forget_host("198.51.100.7", known)  # a new instance got the address of a deleted one
    assert known.read_text(encoding="utf-8") == "198.51.100.8 ssh-ed25519 AAAAother\n"
    forget_host("203.0.113.9", tmp_path / "missing")  # nothing pinned yet: no error


def test_the_pinning_policy_checks_later_logins_against_the_pinned_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through paramiko itself: a key seen first is pinned; a different key for that host is refused afterwards."""
    paramiko = pytest.importorskip("paramiko")
    from backend.core.pipeline.compute.cloud import ssh_gpu

    monkeypatch.setattr(settings, "USER_CONFIG_PATH", str(tmp_path))
    key = paramiko.RSAKey.generate(1024)
    changed = paramiko.RSAKey.generate(1024)
    ssh_gpu.pin_host_key("198.51.100.7", key.get_name(), key.get_base64())
    client = paramiko.SSHClient()
    client.load_host_keys(str(ssh_gpu.known_hosts_path()))
    keys = client.get_host_keys()
    assert keys.check("198.51.100.7", key) and not keys.check("198.51.100.7", changed)
