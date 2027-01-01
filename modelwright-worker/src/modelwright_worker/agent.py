"""Start and stop this machine's node agent, the background process that runs its workers."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import psutil

from modelwright_worker.home import WorkerError

RUNNER_MODULE = "backend.core.pipeline.engine.orchestration.runner"
AGENT_MODE = "node-agent"
STOP_TIMEOUT_SECONDS = 30
# Asks the backend itself, so LOG_PATH and RUNTIME_PATH in .env are honoured.
_PRINT_LOG_PATH = "from backend.core.platform.config import settings; print(settings.LOG_PATH)"


@dataclass(frozen=True)
class RunningAgent:
    """A node agent that runs in the background."""

    pid: int
    pid_file: Path


def log_folder(environment: Mapping[str, str]) -> Path:
    """Where the worker writes its logs and the agent's pid file."""
    done = subprocess.run(
        [sys.executable, "-c", _PRINT_LOG_PATH], env=dict(environment), capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        reason = (done.stderr.strip().splitlines() or ["no message"])[-1]
        raise WorkerError(f"The worker's settings could not be read: {reason}")
    return Path(done.stdout.strip().splitlines()[-1])


def start(environment: Mapping[str, str], layout: str | None = None) -> int:
    """Start the agent in the background; the runner prints its pid and log file, or why it stopped at once.
    ``layout`` is the runner's: how workers share the GPUs until the machine has a plan on the Compute page."""
    command = [sys.executable, "-m", RUNNER_MODULE, AGENT_MODE, "-d"]
    if layout:
        command += ["--layout", layout]
    return subprocess.run(command, env=dict(environment), check=False).returncode


def running_agents(logs: Path) -> list[RunningAgent]:
    """The agents whose pid file is in ``logs`` and whose process still is a node agent: after a restart of the
    machine the number in an old file can belong to any other program."""
    found = []
    for pid_file in sorted(logs.glob(f"{AGENT_MODE}*.pid")):
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
            command = psutil.Process(pid).cmdline()
        except (ValueError, FileNotFoundError, psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if RUNNER_MODULE in command and AGENT_MODE in command:
            found.append(RunningAgent(pid, pid_file))
    return found


def stop(agent: RunningAgent, timeout: float = STOP_TIMEOUT_SECONDS) -> None:
    """Ask the agent to stop (SIGTERM) and wait until it has."""
    try:
        process = psutil.Process(agent.pid)
        process.terminate()
        process.wait(timeout=timeout)
    except psutil.NoSuchProcess:
        pass  # it ended by itself meanwhile
    except psutil.TimeoutExpired as err:
        raise WorkerError(f"The agent (pid {agent.pid}) did not stop within {timeout:.0f} seconds.") from err
    agent.pid_file.unlink(missing_ok=True)


def drain_workers(environment: Mapping[str, str]) -> None:
    """Ask the workers the agent left running to finish their step and stop."""
    command = [sys.executable, "-m", RUNNER_MODULE, AGENT_MODE, "--stop-units"]
    # Its log lines (every plugin it loads) are shown only when it fails.
    done = subprocess.run(command, env=dict(environment), stderr=subprocess.PIPE, text=True, check=False)
    if done.returncode != 0:
        raise WorkerError(f"The workers could not be asked to stop:\n{done.stderr.strip()}")
