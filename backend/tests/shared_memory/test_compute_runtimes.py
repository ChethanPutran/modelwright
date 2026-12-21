"""Runtimes and engine environments of compute nodes (D23 phase 4): the agent picks a launcher from each plan's
runtime (auto: docker when the plan needs hard limits and Docker is set up), the docker launcher's containers, and
environments matched by the Placer and run with their own interpreter or image."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest

from backend.core.pipeline.compute import environments
from backend.core.pipeline.compute.agent.agent import NodeAgent
from backend.core.pipeline.compute.agent.launchers import needs_hard_limits, resolve_runtime
from backend.core.pipeline.compute.agent.launchers.base import (
    EXIT_CODE_UNKNOWN,
    Availability,
    Handle,
    LauncherUnavailableError,
)
from backend.core.pipeline.compute.agent.launchers.docker import (
    NODE_LABEL,
    SPEC_LABEL,
    DockerLauncher,
    container_command,
    container_env,
    container_name,
)
from backend.core.pipeline.compute.nodes import ComputeUnit, GpuInfo, Node, Runtime
from backend.core.pipeline.compute.plan import NodePlan
from backend.core.pipeline.engine.placement import (
    CPU_POOL,
    PlacementError,
    Placer,
    StepRequirements,
    UnitView,
    step_requirements,
)
from backend.core.platform.config import settings

NODE = "lab-box-1"


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Fake:
    """A launcher that records what it started; ``ready`` and ``gpus`` say what it can do."""

    id: ClassVar[str] = "process"

    def __init__(self, ready: bool = True, gpus: bool = True) -> None:
        self.ready = ready
        self.gpus = gpus
        self.started: list[tuple[ComputeUnit, list[str]]] = []
        self.stopped: list[tuple[str, bool]] = []
        self.exit_codes: dict[str, int] = {}
        self.running: list[tuple[Handle, ComputeUnit]] = []

    def availability(self) -> Availability:
        return Availability(self.ready, "" if self.ready else "COMPUTE_WORKER_IMAGE is not set on this node")

    def gpus_supported(self) -> bool:
        return self.gpus

    def start(self, unit: ComputeUnit, command: list[str], env: dict[str, str]) -> Handle:
        self.started.append((unit, command))
        return Handle(unit_id=unit.id, pid=len(self.started))

    def stop(self, handle: Handle, graceful: bool) -> None:
        self.stopped.append((handle.unit_id, graceful))

    def status(self, handle: Handle) -> int | None:
        return self.exit_codes.get(handle.unit_id)

    def adopt_all(self, node_id: str) -> list[tuple[Handle, ComputeUnit]]:
        return list(self.running)

    def forget(self, handle: Handle) -> None:
        self.exit_codes.pop(handle.unit_id, None)


class FakeDocker(Fake):
    id: ClassVar[str] = "docker"


def _agent(process: Fake, docker: Fake) -> NodeAgent:
    agent = NodeAgent(
        NODE,
        process,
        clock=Clock(),
        python="/venv/bin/python",
        base_env={},
        read_gpus=lambda: [GpuInfo(index=0), GpuInfo(index=1)],
        launchers={"process": process, "docker": docker},
    )
    agent.refresh_gpus()
    return agent


def _plan(*units: ComputeUnit, runtime: Runtime = Runtime.AUTO, version: int = 1) -> NodePlan:
    return NodePlan(version=version, node=Node(id=NODE, runtime=runtime), units=list(units))


# -- runtime resolution -------------------------------------------------------------------------------------------


def test_auto_takes_docker_only_for_hard_limits_that_docker_can_give() -> None:
    plain = [ComputeUnit.make(NODE, "gpu0", gpus=[0])]
    capped = [ComputeUnit.make(NODE, "gpu0", gpus=[0], memory_gb=32)]
    assert not needs_hard_limits(plain) and needs_hard_limits(capped)
    assert resolve_runtime(Runtime.AUTO, plain, docker_ready=True, docker_gpus=True) == Runtime.PROCESS
    assert resolve_runtime(Runtime.AUTO, capped, docker_ready=True, docker_gpus=True) == Runtime.DOCKER
    assert resolve_runtime(Runtime.AUTO, capped, docker_ready=True, docker_gpus=False) == Runtime.PROCESS
    assert resolve_runtime(Runtime.AUTO, capped, docker_ready=False, docker_gpus=True) == Runtime.PROCESS
    cpu_capped = [ComputeUnit.make(NODE, "cpu0", cpu_cores=4)]
    assert resolve_runtime(Runtime.AUTO, cpu_capped, docker_ready=True) == Runtime.DOCKER
    assert resolve_runtime(Runtime.PROCESS, capped, docker_ready=True, docker_gpus=True) == Runtime.PROCESS


def test_the_agent_starts_units_with_the_runtime_of_the_plan_and_reports_it() -> None:
    process, docker = Fake(), FakeDocker()
    agent = _agent(process, docker)
    agent.reconcile(_plan(ComputeUnit.make(NODE, "gpu0", gpus=[0], memory_gb=16)))
    assert [u.id for u, _ in docker.started] == [f"{NODE}/gpu0"] and not process.started
    assert agent.heartbeat().runtime == "docker"

    explicit = _agent(Fake(), FakeDocker())
    explicit.reconcile(_plan(ComputeUnit.make(NODE, "cpu0"), runtime=Runtime.DOCKER))
    assert explicit.launchers["docker"].started and explicit.heartbeat().runtime == "docker"  # type: ignore[attr-defined]


def test_a_unit_may_name_its_own_runtime() -> None:
    process, docker = Fake(), FakeDocker()
    agent = _agent(process, docker)
    agent.reconcile(_plan(ComputeUnit.make(NODE, "a"), ComputeUnit.make(NODE, "b", runtime=Runtime.DOCKER)))
    assert [u.name for u, _ in process.started] == ["a"] and [u.name for u, _ in docker.started] == ["b"]


def test_changing_the_runtime_drains_the_worker_then_starts_it_in_the_new_one() -> None:
    process, docker = Fake(), FakeDocker()
    agent = _agent(process, docker)
    unit = ComputeUnit.make(NODE, "cpu0")
    agent.reconcile(_plan(unit, runtime=Runtime.PROCESS, version=1))
    assert process.started and not docker.started
    agent.reconcile(_plan(unit, runtime=Runtime.DOCKER, version=2))
    assert process.stopped == [(unit.id, True)] and not docker.started  # draining first
    process.exit_codes[unit.id] = 0
    agent.reconcile(_plan(unit, runtime=Runtime.DOCKER, version=2))
    assert [u.id for u, _ in docker.started] == [unit.id]
    assert agent.units[unit.id].launcher_id == "docker"


def test_docker_not_set_up_fails_the_unit_with_the_reason() -> None:
    agent = _agent(Fake(), FakeDocker(ready=False))
    agent.reconcile(_plan(ComputeUnit.make(NODE, "cpu0"), runtime=Runtime.DOCKER))
    report = agent.heartbeat().units[0]
    assert report.state == "failed" and "COMPUTE_WORKER_IMAGE" in report.message


def test_a_restarted_agent_adopts_containers_and_processes() -> None:
    process, docker = Fake(), FakeDocker()
    a, b = ComputeUnit.make(NODE, "a"), ComputeUnit.make(NODE, "b", runtime=Runtime.DOCKER)
    process.running = [(Handle(unit_id=a.id, pid=7, adopted=True), a)]
    docker.running = [(Handle(unit_id=b.id, pid=8, adopted=True), b)]
    agent = _agent(process, docker)
    agent.adopt()
    agent.reconcile(_plan(a, b, runtime=Runtime.PROCESS))
    assert not process.started and not docker.started
    assert agent.units[b.id].launcher_id == "docker"


# -- environments -------------------------------------------------------------------------------------------------


def test_an_environment_needs_its_interpreter_on_the_node(monkeypatch: pytest.MonkeyPatch) -> None:
    process = Fake()
    agent = _agent(process, FakeDocker())
    spark = ComputeUnit.make(NODE, "spark0", environment="spark")
    monkeypatch.setattr(settings, "COMPUTE_ENVIRONMENT_PYTHONS", [])
    agent.reconcile(_plan(spark, runtime=Runtime.PROCESS))
    assert agent.heartbeat().units[0].state == "failed" and "spark" in agent.heartbeat().units[0].message
    monkeypatch.setattr(settings, "COMPUTE_ENVIRONMENT_PYTHONS", ["spark=/opt/spark-venv/bin/python"])
    agent.restart(spark.id)
    agent.reconcile(_plan(spark, runtime=Runtime.PROCESS))
    assert process.started[-1][1][0] == "/opt/spark-venv/bin/python"


def test_engines_name_their_environment_and_steps_go_to_units_of_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(environments, "ENVIRONMENT_RULES", [])
    environments.register_rule(environments.EnvironmentRule("preprocessing", "engine", "pyspark", "spark"))
    assert environments.environment_of("preprocessing", {"engine": "pyspark"}) == "spark"
    assert environments.environment_of("preprocessing", {"engine": "pandas"}) == "base"

    from backend.controllers.pipeline_controller import PipelineController

    meta = PipelineController._compute_of({"id": "p", "config": {"engine": "pyspark"}}, "preprocessing")
    req = step_requirements("preprocessing", meta["compute"])
    assert req.environment == "spark"

    base = UnitView(unit_id="n/cpu0", node_id="n", pools=[CPU_POOL], gpus=0)
    spark = UnitView(unit_id="n/spark0", node_id="n", pools=[CPU_POOL], gpus=0, environment="spark")
    assert Placer().choose(req, [base, spark]).unit_id == "n/spark0"
    assert Placer().choose(StepRequirements(), [base, spark]).unit_id == "n/cpu0"
    with pytest.raises(PlacementError, match="no unit runs environment spark"):
        Placer().choose(req, [base])


def test_images_and_pythons_per_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "COMPUTE_WORKER_IMAGE", "mw-worker:cu")
    monkeypatch.setattr(settings, "COMPUTE_ENVIRONMENT_IMAGES", ["spark=mw-worker:spark"])
    assert environments.image_for("base") == "mw-worker:cu"
    assert environments.image_for("spark") == "mw-worker:spark"
    assert environments.image_for("deepspeed") is None
    assert environments.python_for("base", "/usr/bin/python3") == "/usr/bin/python3"


# -- the docker launcher ------------------------------------------------------------------------------------------


class FakeContainer:
    def __init__(self, name: str, labels: dict[str, str], running: bool = True) -> None:
        self.name = name
        self.labels = labels
        self.attrs: dict[str, Any] = {"State": {"Running": running, "Pid": 4321, "ExitCode": 0}}
        self.signals: list[str | None] = []
        self.removed = False

    def reload(self) -> None:
        return None

    def kill(self, signal: str | None = None) -> None:
        self.signals.append(signal)

    def remove(self, force: bool = False) -> None:
        self.removed = True


class FakeContainers:
    def __init__(self) -> None:
        self.by_name: dict[str, FakeContainer] = {}
        self.runs: list[dict[str, Any]] = []

    def run(self, image: str, command: list[str], **kwargs: Any) -> FakeContainer:
        self.runs.append({"image": image, "command": command, **kwargs})
        container = FakeContainer(kwargs["name"], kwargs["labels"])
        self.by_name[kwargs["name"]] = container
        return container

    def get(self, name: str) -> FakeContainer:
        if name not in self.by_name:
            raise LookupError(name)
        return self.by_name[name]

    def list(self, all: bool = False, filters: dict[str, str] | None = None) -> list[FakeContainer]:
        key, _, value = (filters or {}).get("label", "=").partition("=")
        return [c for c in self.by_name.values() if c.labels.get(key) == value]


class FakeClient:
    def __init__(self, nvidia: bool = True) -> None:
        self.containers = FakeContainers()
        self.nvidia = nvidia

    def ping(self) -> bool:
        return True

    def info(self) -> dict[str, Any]:
        return {"Runtimes": {"runc": {}, **({"nvidia": {}} if self.nvidia else {})}}


@pytest.fixture
def docker_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(settings, "COMPUTE_WORKER_IMAGE", "mw-worker:cu")
    monkeypatch.setattr(settings, "COMPUTE_DOCKER_NETWORK", "host")
    monkeypatch.setattr(settings, "ARTIFACT_STORE", "local")
    return tmp_path


def test_a_unit_runs_as_a_container_with_its_gpus_limits_and_labels(docker_settings: Path) -> None:
    client = FakeClient()
    launcher = DockerLauncher(client, runtime_path=docker_settings)
    unit = ComputeUnit.make(NODE, "gpu1", gpus=[2, 3], cpu_cores=4, memory_gb=32, gpu_memory_fraction=0.5)
    command = ["/venv/bin/python", "-m", "runner", "pipeline-worker", "--gpus", "2,3", "--pools", "gpu"]
    env = {
        "REDIS_URL": "redis://r/0",
        "HOME": "/home/me",
        "PATH": "/usr/bin",
        "MW_JOIN_TOKEN": "t",
        "CUDA_VISIBLE_DEVICES": "2,3",
        "MW_GPU_MEMORY_FRACTION": "0.5",
    }
    handle = launcher.start(unit, command, env)
    run = client.containers.runs[0]
    assert run["image"] == "mw-worker:cu" and run["name"] == container_name(unit.id)
    assert run["command"] == ["python", "-m", "runner", "pipeline-worker", "--gpus", "0,1", "--pools", "gpu"]
    assert run["device_requests"][0]["DeviceIDs"] == ["2", "3"]
    assert run["nano_cpus"] == 4_000_000_000 and run["mem_limit"] == "32768m" and run["init"] is True
    assert run["network"] == "host"
    passed = run["environment"]
    assert passed["REDIS_URL"] == "redis://r/0" and passed["MW_JOIN_TOKEN"] == "t"
    assert passed["CUDA_VISIBLE_DEVICES"] == "0,1" and passed["MW_GPU_MEMORY_FRACTION"] == "0.5"
    assert "HOME" not in passed and "PATH" not in passed
    runtime = str(docker_settings.resolve())
    assert run["volumes"] == {runtime: {"bind": runtime, "mode": "rw"}} and passed["RUNTIME_PATH"] == runtime
    assert run["labels"][NODE_LABEL] == NODE and json.loads(run["labels"][SPEC_LABEL])["id"] == unit.id
    assert handle.pid == 4321


def test_with_s3_a_container_gets_only_its_scratch_folder(
    docker_settings: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "ARTIFACT_STORE", "s3")
    client = FakeClient()
    DockerLauncher(client, runtime_path=docker_settings).start(ComputeUnit.make(NODE, "cpu0"), ["py", "-m", "x"], {})
    run = client.containers.runs[0]
    ((host, mount),) = run["volumes"].items()
    assert host.startswith(str(docker_settings.resolve() / "units")) and mount["bind"] == "/app/var"
    assert run["environment"]["RUNTIME_PATH"] == "/app/var" and "device_requests" not in run


def test_stop_status_forget_and_adoption(docker_settings: Path) -> None:
    client = FakeClient()
    launcher = DockerLauncher(client, runtime_path=docker_settings)
    unit = ComputeUnit.make(NODE, "cpu0")
    handle = launcher.start(unit, ["py"], {})
    container = client.containers.by_name[container_name(unit.id)]
    launcher.stop(handle, graceful=True)
    launcher.stop(handle, graceful=False)
    assert container.signals == ["SIGTERM", None]
    assert launcher.status(handle) is None
    container.attrs["State"] = {"Running": False, "ExitCode": 3}
    assert launcher.status(handle) == 3

    # A new agent adopts the running containers of its node and removes exited ones.
    other = ComputeUnit.make(NODE, "cpu1")
    launcher.start(other, ["py"], {})
    adopted = DockerLauncher(client, runtime_path=docker_settings).adopt_all(NODE)
    assert [unit.id for _, unit in adopted] == [other.id] and container.removed
    launcher.forget(handle)
    assert launcher.status(Handle(unit_id="lab-box-1/gone", pid=0)) == EXIT_CODE_UNKNOWN


def test_docker_refuses_what_it_cannot_run(docker_settings: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    no_gpus = DockerLauncher(FakeClient(nvidia=False), runtime_path=docker_settings)
    with pytest.raises(LauncherUnavailableError, match="NVIDIA"):
        no_gpus.start(ComputeUnit.make(NODE, "gpu0", gpus=[0]), ["py"], {})
    with pytest.raises(LauncherUnavailableError, match="no image for environment 'spark'"):
        no_gpus.start(ComputeUnit.make(NODE, "spark0", environment="spark"), ["py"], {})
    assert no_gpus.availability().available
    monkeypatch.setattr(settings, "COMPUTE_WORKER_IMAGE", "")
    assert "COMPUTE_WORKER_IMAGE" in no_gpus.availability().reason


def test_the_container_sees_only_platform_settings() -> None:
    unit = ComputeUnit.make(NODE, "cpu0")
    env = container_env({"APP_NAME": "mw", "SSH_AUTH_SOCK": "/tmp/x", "S3_BUCKET": "b"}, unit, "/app/var")
    assert env["APP_NAME"] == "mw" and env["S3_BUCKET"] == "b" and "SSH_AUTH_SOCK" not in env
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert container_command(["/x/python", "-m", "r", "--gpus", "none"], unit)[-1] == "none"
