"""How a node starts its units (D23 §7): one launcher per runtime. Only ``process`` is built; ``docker`` and
``kubernetes`` are planned (phases 4 and 7) and ``auto`` resolves to ``process`` until then."""

from __future__ import annotations

from backend.core.pipeline.compute.agent.launchers.base import Availability, Handle, Launcher, LauncherUnavailableError
from backend.core.pipeline.compute.agent.launchers.process import ProcessLauncher
from backend.core.pipeline.compute.nodes import Runtime

PLANNED_RUNTIMES = {
    Runtime.DOCKER: "the docker runtime is planned (D23 phase 4)",
    Runtime.KUBERNETES: "the kubernetes runtime is planned (D23 phase 7)",
}


def resolve_runtime(runtime: Runtime) -> Runtime:
    """The runtime ``auto`` stands for on this node: ``process`` until the docker launcher exists."""
    return Runtime.PROCESS if runtime == Runtime.AUTO else runtime


def launcher_for(runtime: Runtime) -> Launcher:
    """The launcher of ``runtime`` (after ``resolve_runtime``); a planned one raises LauncherUnavailableError."""
    resolved = resolve_runtime(runtime)
    if resolved in PLANNED_RUNTIMES:
        raise LauncherUnavailableError(PLANNED_RUNTIMES[resolved])
    return ProcessLauncher()


__all__ = ["Availability", "Handle", "Launcher", "LauncherUnavailableError", "ProcessLauncher", "launcher_for"]
