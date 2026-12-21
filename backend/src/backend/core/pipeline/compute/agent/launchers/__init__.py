"""How a node starts its units (D23 §7): one launcher per runtime (``process``, ``docker``, ``kubernetes``). ``auto``
resolves per node (§7.4): ``kubernetes`` for a node of a Kubernetes cluster, ``docker`` when the plan needs hard limits
and Docker can run it, else ``process``."""

from __future__ import annotations

from collections.abc import Iterable

from backend.core.pipeline.compute.agent.launchers.base import Availability, Handle, Launcher, LauncherUnavailableError
from backend.core.pipeline.compute.agent.launchers.docker import DockerLauncher
from backend.core.pipeline.compute.agent.launchers.kubernetes import KubernetesLauncher
from backend.core.pipeline.compute.agent.launchers.process import ProcessLauncher
from backend.core.pipeline.compute.nodes import ComputeUnit, Runtime

PLANNED_RUNTIMES: dict[Runtime, str] = {}
# Runtimes whose workers run in an image, not with this node's Python.
CONTAINER_RUNTIMES = {Runtime.DOCKER.value, Runtime.KUBERNETES.value}


def needs_hard_limits(units: Iterable[ComputeUnit]) -> bool:
    """A plan that shares GPUs with memory caps or sets CPU or memory limits (§7.4 rule 2)."""
    return any(u.gpu_memory_fraction is not None or u.cpu_cores or u.memory_gb for u in units)


def resolve_runtime(
    runtime: Runtime,
    units: Iterable[ComputeUnit] = (),
    docker_ready: bool = False,
    docker_gpus: bool = False,
    kubernetes_node: bool = False,
) -> Runtime:
    """The runtime ``auto`` stands for on a node: ``kubernetes`` on a node of a Kubernetes cluster (rule 1), ``docker``
    when the plan needs hard limits and Docker can run every unit (GPUs through the NVIDIA toolkit when a unit has
    GPUs), else ``process``. Other runtimes are themselves."""
    if runtime != Runtime.AUTO:
        return runtime
    if kubernetes_node:
        return Runtime.KUBERNETES
    units = list(units)
    gpus_ok = docker_gpus or not any(u.gpus for u in units)
    return Runtime.DOCKER if needs_hard_limits(units) and docker_ready and gpus_ok else Runtime.PROCESS


def launcher_for(runtime: Runtime) -> Launcher:
    """The launcher of a resolved runtime; a planned one raises LauncherUnavailableError."""
    if runtime == Runtime.AUTO:
        runtime = resolve_runtime(runtime)
    if runtime in PLANNED_RUNTIMES:
        raise LauncherUnavailableError(PLANNED_RUNTIMES[runtime])
    if runtime == Runtime.DOCKER:
        return DockerLauncher()
    if runtime == Runtime.KUBERNETES:
        return KubernetesLauncher()
    return ProcessLauncher()


__all__ = [
    "CONTAINER_RUNTIMES",
    "Availability",
    "DockerLauncher",
    "Handle",
    "KubernetesLauncher",
    "Launcher",
    "LauncherUnavailableError",
    "ProcessLauncher",
    "launcher_for",
    "needs_hard_limits",
    "resolve_runtime",
]
