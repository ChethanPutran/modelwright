"""Command line entrypoint for the shared-memory orchestration demo."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

from backend.core.pipeline.compute.join import JOIN_TOKEN_ENV
from backend.core.pipeline.compute.nodes import parse_gpus, parse_pools
from backend.core.platform.config import settings
from backend.core.platform.logging_config import RedactingFormatter

from .coordinator import DistributedOrchestrationCoordinator
from .models import OrchestrationTask, TaskPriority
from .shared_memory import SharedMemoryStore
from .worker import SharedMemoryWorker, default_worker_id

_handler = logging.StreamHandler()
_handler.setFormatter(RedactingFormatter(logging.BASIC_FORMAT))  # steps run here: hide the secrets they read
logging.basicConfig(level=logging.INFO, handlers=[_handler])

RUNNER_MODULE = "backend.core.pipeline.engine.orchestration.runner"
DETACHABLE_MODES = ("coordinator", "worker", "pipeline-worker", "node-agent")
# Set by the node agent (or --gpu-memory-fraction): the share of each visible GPU's memory this worker may use (D23 §4.3).
GPU_MEMORY_FRACTION_ENV = "MW_GPU_MEMORY_FRACTION"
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
    name = name.replace("/", "_")  # unit ids look like node/w0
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


async def run_worker(worker_id: str | None) -> None:
    store = SharedMemoryStore()
    worker = build_demo_worker(store, worker_id or default_worker_id())
    await worker.start()


def pin_gpus(gpus: list[int] | None) -> None:
    """Show this process only ``gpus`` (``[]`` = none). Must run before CUDA is initialised: torch reads
    CUDA_VISIBLE_DEVICES once, when it first touches the driver. ``None`` leaves the environment as it is."""
    if gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(index) for index in gpus)


def cap_gpu_memory(fraction: float | None) -> None:
    """Cap this process at ``fraction`` of each visible GPU's memory (torch's per-process fraction), for units that
    share a GPU. Imports torch, so only when a fraction is set."""
    if fraction is None:
        return
    import torch

    if torch.cuda.is_available():
        for device in range(torch.cuda.device_count()):
            torch.cuda.set_per_process_memory_fraction(fraction, device)


async def run_pipeline_worker(
    worker_id: str | None,
    machine_id: str | None = None,
    pools: list[str] | None = None,
    gpus: list[int] | None = None,
    unit_id: str | None = None,
) -> None:
    from .pipeline_bridge import build_pipeline_worker

    store = SharedMemoryStore()
    worker = build_pipeline_worker(
        store=store,
        worker_id=worker_id or default_worker_id(),
        join_token=os.environ.get(JOIN_TOKEN_ENV) or None,
        machine_id=machine_id,
        pools=pools,
        gpus=gpus,
        unit_id=unit_id,
    )
    stop_on_signal(worker)
    await worker.start()


def stop_on_signal(worker: SharedMemoryWorker) -> None:
    """SIGTERM drains the worker: it takes no new task, finishes the one it runs, then exits (D23 §5.3). The node
    agent stops units this way; SIGKILL is "stop now"."""
    loop = asyncio.get_running_loop()
    try:
        loop.add_signal_handler(signal.SIGTERM, lambda: asyncio.ensure_future(worker.stop()))
    except (NotImplementedError, RuntimeError):  # not the main thread, or a platform without signal handlers
        logging.getLogger(__name__).debug("SIGTERM drain is not available here")


async def run_node_agent(node_id: str | None, layout: str = "single") -> None:
    from backend.core.pipeline.compute.agent.agent import run_agent

    await run_agent(node_id, layout)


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
    parser.add_argument(
        "mode", choices=["coordinator", "worker", "pipeline-worker", "node-agent", "submit-demo"], help="Runtime mode"
    )
    parser.add_argument("--worker-id", default=None, help="Worker identifier (default: <host>-<short uuid>)")
    parser.add_argument("--machine-id", default=None, help="Machine the worker reports (default: the hostname)")
    parser.add_argument("--node-id", default=None, help="node-agent: the node whose plan to run (default: the hostname)")
    parser.add_argument("--unit-id", default=None, help="Compute unit the worker runs as (set by the node agent)")
    parser.add_argument("--gpus", default=None, help='GPUs the worker may use, e.g. "0,1"; "none" for a CPU worker')
    parser.add_argument("--pools", default=None, help='Job pools the worker accepts, e.g. "gpu,cpu" (gpu, cpu, deploy)')
    parser.add_argument(
        "--gpu-memory-fraction", type=float, default=None, help="Share (0-1] of each GPU's memory the worker may use"
    )
    parser.add_argument(
        "--layout",
        choices=["single", "auto"],
        default=None,
        help="node-agent without a published plan: one worker with every GPU (single, the default) or one per GPU "
        "plus a CPU worker (auto)",
    )
    parser.add_argument(
        "--stop-units",
        action="store_true",
        help="node-agent: drain the workers an agent of this node started (each finishes its step), then exit; "
        "stop the agent first so it does not start them again",
    )
    parser.add_argument(
        "-d", "--detach", action="store_true", help="Run in the background; output goes to a log file under LOG_PATH"
    )
    args = parser.parse_args()
    try:
        gpus = parse_gpus(args.gpus) if args.gpus is not None else None
        pools = parse_pools(args.pools)
    except ValueError as err:
        parser.error(str(err))
    fraction = args.gpu_memory_fraction
    if fraction is None and os.environ.get(GPU_MEMORY_FRACTION_ENV):
        fraction = float(os.environ[GPU_MEMORY_FRACTION_ENV])
    if fraction is not None and not 0 < fraction <= 1:
        parser.error("--gpu-memory-fraction must be more than 0 and at most 1")

    if args.detach:
        if args.mode not in DETACHABLE_MODES:
            parser.error(f"--detach works with {', '.join(DETACHABLE_MODES)}")
        command = [sys.executable, "-m", RUNNER_MODULE, args.mode]
        for flag, value in (
            ("--worker-id", args.worker_id),
            ("--machine-id", args.machine_id),
            ("--node-id", args.node_id),
            ("--unit-id", args.unit_id),
            ("--gpus", args.gpus),
            ("--pools", args.pools),
            ("--gpu-memory-fraction", args.gpu_memory_fraction),
            ("--layout", args.layout),
        ):
            if value is not None:
                command += [flag, str(value)]
        label = args.worker_id or args.node_id
        name = f"{args.mode}-{label}" if label else args.mode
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
        pin_gpus(gpus)  # before anything can initialise CUDA
        cap_gpu_memory(fraction)
        asyncio.run(run_pipeline_worker(args.worker_id, args.machine_id, pools, gpus, args.unit_id))
    elif args.mode == "node-agent" and args.stop_units:
        from backend.core.pipeline.compute.agent.agent import stop_units

        stopped = stop_units(args.node_id)
        sys.stdout.write(f"Asked {stopped} worker(s) to finish their step and stop.\n")  # CLI output
    elif args.mode == "node-agent":
        asyncio.run(run_node_agent(args.node_id, args.layout or "single"))
    else:
        asyncio.run(submit_demo_task())


if __name__ == "__main__":
    main()