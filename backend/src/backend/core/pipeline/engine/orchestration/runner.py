"""Command line entrypoint for the shared-memory orchestration demo."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

from backend.core.pipeline.compute.join import JOIN_TOKEN_ENV
from backend.core.platform.config import settings

from .coordinator import DistributedOrchestrationCoordinator
from .models import OrchestrationTask, TaskPriority
from .shared_memory import SharedMemoryStore
from .worker import SharedMemoryWorker

logging.basicConfig(level=logging.INFO)

RUNNER_MODULE = "backend.core.pipeline.engine.orchestration.runner"
DETACHABLE_MODES = ("coordinator", "worker", "pipeline-worker")
# How long --detach watches the background process before returning, so a start-up failure (Redis unreachable, join
# token refused) shows in the terminal instead of only in the log.
DETACH_STARTUP_CHECK_SECONDS = 5.0
_LOG_TAIL_LINES = 20


class DetachError(RuntimeError):
    """The background process is already running, or it exited during the start-up check."""


def _is_process_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # the process exists but belongs to another user
    return True


def _running_pid(pid_path: Path) -> int | None:
    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
    except FileNotFoundError:
        return None
    except ValueError:
        logging.getLogger(__name__).warning("Ignoring unreadable pid file %s", pid_path)
        return None
    return pid if _is_process_running(pid) else None


def detach(
    command: list[str], name: str, log_dir: Path, startup_check_seconds: float = DETACH_STARTUP_CHECK_SECONDS
) -> tuple[int, Path]:
    """Run ``command`` as a background process in its own session, with its output appended to ``<log_dir>/<name>.log``
    and its pid in ``<name>.pid``. Returns the pid and the log file once the process has survived
    ``startup_check_seconds``; raises DetachError (with the end of the log) if it exits sooner or ``name`` already runs."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{name}.log"
    pid_path = log_dir / f"{name}.pid"
    running = _running_pid(pid_path)
    if running is not None:
        raise DetachError(f"{name} is already running in the background (pid {running}); stop it with: kill {running}")
    with log_path.open("ab") as log_file:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # survives closing the terminal (no SIGHUP from it)
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
    try:
        exit_code = process.wait(timeout=startup_check_seconds)
    except subprocess.TimeoutExpired:
        pid_path.write_text(str(process.pid), encoding="utf-8")
        return process.pid, log_path
    tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-_LOG_TAIL_LINES:])
    raise DetachError(f"{name} exited with code {exit_code} while starting. End of {log_path}:\n{tail}")


def build_demo_worker(store: SharedMemoryStore, worker_id: str) -> SharedMemoryWorker:
    worker = SharedMemoryWorker(store=store, worker_id=worker_id)

    async def memory_write(task: OrchestrationTask) -> dict[str, Any]:
        namespace = task.payload["namespace"]
        key = task.payload["key"]
        value = task.payload["value"]
        ttl_seconds = task.payload.get("ttl_seconds")
        await store.set_shared_value(namespace, key, value, ttl_seconds=ttl_seconds)
        return {"namespace": namespace, "key": key, "written": True}

    async def memory_read(task: OrchestrationTask) -> dict[str, Any]:
        namespace = task.payload["namespace"]
        key = task.payload["key"]
        value = await store.get_shared_value(namespace, key)
        return {"namespace": namespace, "key": key, "value": value}

    async def echo(task: OrchestrationTask) -> dict[str, Any]:
        return {"payload": task.payload, "worker_id": worker.worker_id}

    worker.register_handler("memory.write", memory_write)
    worker.register_handler("memory.read", memory_read)
    worker.register_handler("echo", echo)
    return worker


async def run_coordinator() -> None:
    coordinator = DistributedOrchestrationCoordinator()
    await coordinator.start()
    try:
        while True:
            await asyncio.sleep(3600)
    except asyncio.CancelledError:
        raise
    finally:
        await coordinator.stop()


async def run_worker(worker_id: str) -> None:
    store = SharedMemoryStore()
    resolved_worker_id = worker_id or socket.gethostname()
    worker = build_demo_worker(store, resolved_worker_id)
    await worker.start()


async def run_pipeline_worker(worker_id: str) -> None:
    from .pipeline_bridge import build_pipeline_worker

    store = SharedMemoryStore()
    worker = build_pipeline_worker(
        store=store, worker_id=worker_id or socket.gethostname(), join_token=os.environ.get(JOIN_TOKEN_ENV) or None
    )
    await worker.start()


async def submit_demo_task() -> None:
    store = SharedMemoryStore()
    coordinator = DistributedOrchestrationCoordinator(store=store)
    await coordinator.start()
    try:
        task = OrchestrationTask(
            name="echo",
            priority=TaskPriority.NORMAL,
            payload={"message": "hello from the shared-memory queue"},
        )
        await coordinator.submit_task(task)
        sys.stdout.write(task.model_dump_json(indent=2) + "\n")  # CLI output, not a log line
    finally:
        await coordinator.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Shared-memory orchestration runtime")
    parser.add_argument("mode", choices=["coordinator", "worker", "pipeline-worker", "submit-demo"], help="Runtime mode")
    parser.add_argument("--worker-id", default=None, help="Worker identifier")
    parser.add_argument(
        "-d", "--detach", action="store_true", help="Run in the background; output goes to a log file under LOG_PATH"
    )
    args = parser.parse_args()

    if args.detach:
        if args.mode not in DETACHABLE_MODES:
            parser.error(f"--detach works with {', '.join(DETACHABLE_MODES)}")
        command = [sys.executable, "-m", RUNNER_MODULE, args.mode]
        if args.worker_id:
            command += ["--worker-id", args.worker_id]
        name = f"{args.mode}-{args.worker_id}" if args.worker_id else args.mode
        try:
            pid, log_path = detach(command, name, settings.LOG_PATH)
        except DetachError as err:
            sys.stderr.write(f"{err}\n")
            raise SystemExit(1) from err
        # CLI output, not a log line
        sys.stdout.write(f"Started {args.mode} in the background (pid {pid}).\nLogs: {log_path}\nStop: kill {pid}\n")
        return

    if args.mode == "coordinator":
        asyncio.run(run_coordinator())
    elif args.mode == "worker":
        asyncio.run(run_worker(args.worker_id))
    elif args.mode == "pipeline-worker":
        asyncio.run(run_pipeline_worker(args.worker_id))
    else:
        asyncio.run(submit_demo_task())


if __name__ == "__main__":
    main()