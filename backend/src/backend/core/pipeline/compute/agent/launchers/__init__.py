"""How a node starts its units (D23 §7): one launcher per runtime (``process``, ``docker``, ``kubernetes``). ``auto``
resolves per node (§7.4): ``kubernetes`` for a node of a Kubernetes cluster, ``docker`` when the plan needs hard limits
and Docker can run it, else ``process``.

``process`` and ``docker`` are built in; plugins of kind ``compute_runtime`` add the launcher of another
(``register_launcher``): ``kubernetes`` is in ``plugins/modelwright-distributed``."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from backend.core.pipeline.compute.agent.launchers.base import Availability, Handle, Launcher, LauncherUnavailableError
from backend.core.pipeline.compute.agent.launchers.docker import DockerLauncher
from backend.core.pipeline.compute.agent.launchers.process import ProcessLauncher
from backend.core.pipeline.compute.nodes import ComputeUnit, Runtime
from backend.core.platform.first_party import provider

KIND = "compute_runtime"
LAUNCHERS: dict[str, Callable[[], Launcher]] = {
    ProcessLauncher.id: ProcessLauncher,
    DockerLauncher.id: DockerLauncher,
}
# Runtimes whose workers run in an image, not with this node's Python.
CONTAINER_RUNTIMES = {Runtime.DOCKER.value, Runtime.KUBERNETES.value}


def register_launcher(launcher: type[Launcher]) -> Callable[[], None]:
    """Add the launcher of a runtime (a plugin's); returns the undo. A taken id is refused."""
    if launcher.id in LAUNCHERS:
        raise ValueError(f"compute runtime {launcher.id!r} is already registered")
    LAUNCHERS[launcher.id] = launcher

    def undo() -> None:
        LAUNCHERS.pop(launcher.id, None)

    return undo


def missing_runtime(runtime: str) -> str:
    """Why this node has no launcher for ``runtime``: the plugin to install on it, when a first-party one has it."""
    plugin = provider(KIND, runtime)
    if plugin is None:
        return f"the {runtime} runtime is not available on this node"
    return f"the {runtime} runtime needs the {plugin.label} plugin on this node (the {plugin.extra} extra)"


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
    """The launcher of a resolved runtime; one no plugin provides here raises LauncherUnavailableError."""
    if runtime == Runtime.AUTO:
        runtime = resolve_runtime(runtime)
    if runtime.value not in LAUNCHERS:
        raise LauncherUnavailableError(missing_runtime(runtime.value))
    return LAUNCHERS[runtime.value]()


__all__ = [
    "CONTAINER_RUNTIMES",
    "LAUNCHERS",
    "Availability",
    "DockerLauncher",
    "Handle",
    "Launcher",
    "LauncherUnavailableError",
    "ProcessLauncher",
    "launcher_for",
    "missing_runtime",
    "needs_hard_limits",
    "register_launcher",
    "resolve_runtime",
]
