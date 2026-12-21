"""The launcher interface (D23 §7.1): start, stop and watch one unit's worker in some runtime."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol

from backend.core.pipeline.compute.nodes import ComputeUnit

# What ``Launcher.status`` returns for a worker that has exited when its exit code cannot be known (one adopted from an
# earlier agent: not this process's child).
EXIT_CODE_UNKNOWN = -255


class LauncherUnavailableError(RuntimeError):
    """The runtime cannot start units on this node (not built yet, or not set up)."""


@dataclass
class Availability:
    available: bool
    reason: str = ""


@dataclass
class Handle:
    """A started worker: its unit, its process id (or container id, later) and the runtime's own object."""

    unit_id: str
    pid: int
    adopted: bool = False
    native: Any = field(default=None, repr=False)


class Launcher(Protocol):
    id: ClassVar[str]

    def availability(self) -> Availability: ...

    def start(self, unit: ComputeUnit, command: list[str], env: dict[str, str]) -> Handle:
        """Start the worker; raises OSError (or LauncherUnavailableError) when it cannot."""
        ...

    def stop(self, handle: Handle, graceful: bool) -> None:
        """``graceful``: ask it to drain (finish its step, then exit); else kill it and everything it started."""
        ...

    def status(self, handle: Handle) -> int | None:
        """None while it runs, else its exit code (``EXIT_CODE_UNKNOWN`` when that cannot be known)."""
        ...

    def adopt_all(self, node_id: str) -> list[tuple[Handle, ComputeUnit]]:
        """The workers of ``node_id`` a previous agent started that still run, with the unit each was started as
        (the agent restarted; its workers kept running in their own sessions)."""
        ...

    def forget(self, handle: Handle) -> None:
        """Drop what the launcher keeps about an exited worker."""
        ...
