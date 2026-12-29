"""The ``process`` runtime (D23 §7.2): each unit is a worker subprocess in its own session and process group.

GPU pinning comes from ``CUDA_VISIBLE_DEVICES`` in the worker's environment; CPU and memory limits are advisory. A
graceful stop sends SIGTERM to the worker alone (it drains: finishes its step, then exits); a hard stop sends SIGKILL to
its whole process group. Each running worker has a state file (``<state_dir>/<unit>.json``: pid and unit) so an agent
that restarts adopts the workers that kept running instead of starting them twice.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

from pydantic import ValidationError

from backend.core.pipeline.compute.agent.launchers.base import EXIT_CODE_UNKNOWN, Availability, Handle
from backend.core.pipeline.compute.log_tail import Tail, read_tail
from backend.core.pipeline.compute.nodes import ComputeUnit

logger = logging.getLogger(__name__)


def _file_name(unit_id: str) -> str:
    return unit_id.replace("/", "__")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _cmdline(pid: int) -> str | None:
    """The process's command line (Linux ``/proc``), or None where it cannot be read."""
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return None


class ProcessLauncher:
    id: ClassVar[str] = "process"

    def __init__(
        self,
        state_dir: Path | None = None,
        log_dir: Path | None = None,
        popen: Callable[..., Any] = subprocess.Popen,
        send_signal: Callable[[int, int], None] = os.kill,
        signal_group: Callable[[int, int], None] = os.killpg,
        alive: Callable[[int], bool] = _alive,
        cmdline: Callable[[int], str | None] = _cmdline,
    ) -> None:
        from backend.core.platform.config import settings

        self.state_dir = Path(state_dir or Path(settings.RUNTIME_PATH) / "agent")
        self.log_dir = Path(log_dir or Path(settings.LOG_PATH) / "units")
        self._popen = popen
        self._send_signal = send_signal
        self._signal_group = signal_group
        self._alive = alive
        self._cmdline = cmdline

    def availability(self) -> Availability:
        return Availability(True)

    def start(self, unit: ComputeUnit, command: list[str], env: dict[str, str]) -> Handle:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{_file_name(unit.id)}.log"
        with log_path.open("ab") as log_file:
            process = self._popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,  # its own process group: a hard stop kills it and its children, nothing else
            )
        state = {"pid": process.pid, "unit": unit.model_dump(mode="json")}
        (self.state_dir / f"{_file_name(unit.id)}.json").write_text(json.dumps(state), encoding="utf-8")
        logger.info("Started unit %s (pid %s); log %s", unit.id, process.pid, log_path)
        return Handle(unit_id=unit.id, pid=process.pid, native=process)

    def tail(self, unit_id: str, lines: int) -> Tail:
        """The end of the unit's log file (kept after the worker exits); ``FileNotFoundError`` when there is none."""
        return read_tail(self.log_dir / f"{_file_name(unit_id)}.log", lines)

    def stop(self, handle: Handle, graceful: bool) -> None:
        try:
            if graceful:
                self._send_signal(handle.pid, signal.SIGTERM)
            else:
                self._signal_group(handle.pid, signal.SIGKILL)
        except ProcessLookupError:
            logger.debug("Unit %s (pid %s) had already exited", handle.unit_id, handle.pid)

    def status(self, handle: Handle) -> int | None:
        if handle.native is not None:
            code: int | None = handle.native.poll()
            return code
        return None if self._alive(handle.pid) else EXIT_CODE_UNKNOWN

    def forget(self, handle: Handle) -> None:
        (self.state_dir / f"{_file_name(handle.unit_id)}.json").unlink(missing_ok=True)

    def adopt_all(self, node_id: str) -> list[tuple[Handle, ComputeUnit]]:
        adopted: list[tuple[Handle, ComputeUnit]] = []
        if not self.state_dir.is_dir():
            return adopted
        for path in sorted(self.state_dir.glob(f"{_file_name(node_id)}__*.json")):
            try:
                state = json.loads(path.read_text(encoding="utf-8"))
                pid = int(state["pid"])
                unit = ComputeUnit.model_validate(state["unit"])
            except (OSError, ValueError, KeyError, TypeError, ValidationError) as exc:
                logger.warning("Ignoring unreadable unit state %s: %s", path, exc)
                path.unlink(missing_ok=True)
                continue
            command = self._cmdline(pid) if self._alive(pid) else None
            # The pid may have been reused by another program since: adopt it only if it runs this unit.
            if command is None or f"--unit-id {unit.id}" not in command:
                path.unlink(missing_ok=True)
                continue
            logger.info("Adopted unit %s (pid %s) started by an earlier agent", unit.id, pid)
            adopted.append((Handle(unit_id=unit.id, pid=pid, adopted=True), unit))
        return adopted
