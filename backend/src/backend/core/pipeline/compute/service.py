"""Executors, machines and the step queue, read from the settings, the hardware, the worker heartbeats and the
orchestrator's live runs (d21 "Compute").

In local mode the API host is the only machine. In shared-memory mode the machines are those whose workers sent a
heartbeat (grouped by ``machine_id``); a machine none of whose workers has been heard from for
``HEARTBEAT_LOST_SECONDS`` is ``lost``. Workers put their hardware and usage in the heartbeat's metadata.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import Any

from redis.exceptions import RedisError

from backend.common.enums import NodeStatus
from backend.core.pipeline.compute.hardware import machine_id, snapshot
from backend.core.pipeline.engine.control import PAUSED, controls
from backend.core.pipeline.engine.scheduler import node_requirements
from backend.core.platform.config import settings

logger = logging.getLogger(__name__)

MAX_MACHINE_NAME = 64

HEARTBEAT_LOST_SECONDS = 60

BACKENDS: list[dict[str, str]] = [
    {"id": "local", "label": "Local executor", "description": "Steps run on a worker pool in the API process."},
    {
        "id": "shared_memory",
        "label": "Shared workers",
        "description": "Several machines take steps from one Redis queue.",
    },
]


def backends() -> list[dict[str, str]]:
    from backend.core.platform.backends import EXECUTION_BACKENDS
    from backend.core.platform.first_party import install_hint, provided

    active = settings.ORCHESTRATION_BACKEND
    rows = [{**b, "state": "active" if b["id"] == active else "available"} for b in BACKENDS]
    for backend in EXECUTION_BACKENDS.values():  # from plugins (D27 §5)
        ok, why = backend.availability()
        state = "active" if backend.id == active else "available" if ok else "unavailable"
        description = backend.description if ok else f"{backend.description} {why}."
        rows.append({"id": backend.id, "label": backend.label, "description": description, "state": state})
    for backend_id, label, plugin in provided("execution_backend"):
        if backend_id not in EXECUTION_BACKENDS:
            rows.append({"id": backend_id, "label": label, "description": f"To use it, {install_hint(plugin)}.",
                         "state": "unavailable"})
    return rows


def _running_steps(orchestrator: Any) -> int:
    return sum(
        1
        for ctx in orchestrator.active_executions.values()
        for node in ctx.pipeline.nodes.values()
        if node.status == NodeStatus.RUNNING
    )


class MachineError(ValueError):
    """The machine cannot be changed that way; the message says why."""


class MachineNotFoundError(LookupError):
    """No machine with that id has reported."""


async def _names(store: Any) -> dict[str, str]:
    try:
        names: dict[str, str] = await store.machine_names()
    except RedisError as exc:
        logger.error("Could not read machine names from Redis: %s", exc)
        return {}
    return names


def _shared_store(orchestrator: Any) -> Any:
    if settings.ORCHESTRATION_BACKEND == "local":
        raise MachineError("This API process is the only machine in local mode; there is nothing to change")
    store = getattr(getattr(orchestrator, "node_dispatcher", None), "store", None)
    if store is None:
        raise MachineError("The shared worker queue is not available")
    return store


async def _known(store: Any, machine_id: str) -> list[Any]:
    beats = [b for b in await store.list_worker_heartbeats() if b.machine_id == machine_id]
    if not beats:
        raise MachineNotFoundError(f"No machine {machine_id!r} has reported")
    return beats


async def rename_machine(orchestrator: Any, machine_id: str, name: str | None) -> None:
    """Set the display name of a machine (``None`` or empty restores its machine_id)."""
    store = _shared_store(orchestrator)
    await _known(store, machine_id)
    clean = (name or "").strip()
    if len(clean) > MAX_MACHINE_NAME:
        raise MachineError(f"A machine name is at most {MAX_MACHINE_NAME} characters")
    await store.set_machine_name(machine_id, clean or None)


async def remove_machine(orchestrator: Any, machine_id: str) -> int:
    """Forget a machine that stopped reporting. One that is online would report again, so it is refused."""
    store = _shared_store(orchestrator)
    beats = await _known(store, machine_id)
    now = datetime.now(UTC).timestamp()
    if any(now - b.last_seen.timestamp() < HEARTBEAT_LOST_SECONDS for b in beats):
        raise MachineError("The machine is online; stop its worker first, then remove it once it shows as lost")
    return int(await store.delete_machine(machine_id))


async def machines(orchestrator: Any) -> list[dict[str, Any]]:
    """The machines that run steps, with hardware, heartbeat state and current usage."""
    if settings.ORCHESTRATION_BACKEND == "local":
        found = await asyncio.to_thread(snapshot)
        name = machine_id()
        return [
            {
                "id": name,
                "name": name,
                "status": "online",
                "last_heartbeat_at": datetime.now(UTC),
                **found,
                "editable": False,
                "removable": False,
                "worker_count": 1,
                "active_steps": _running_steps(orchestrator),
            }
        ]
    dispatcher = getattr(orchestrator, "node_dispatcher", None)
    if settings.ORCHESTRATION_BACKEND != "shared_memory":  # a plugin's backend
        from backend.core.platform.backends import EXECUTION_BACKENDS

        backend = EXECUTION_BACKENDS.get(settings.ORCHESTRATION_BACKEND)
        if backend is None or backend.machines is None or dispatcher is None:
            return []
        return await asyncio.to_thread(backend.machines, dispatcher)
    store = getattr(getattr(orchestrator, "node_dispatcher", None), "store", None)
    if store is None:
        return []
    try:
        heartbeats = await store.list_worker_heartbeats()
    except RedisError as exc:
        logger.error("Could not read worker heartbeats from Redis: %s", exc)
        return []
    names = await _names(store)
    now = datetime.now(UTC).timestamp()
    grouped: dict[str, list[Any]] = {}
    for beat in heartbeats:
        grouped.setdefault(beat.machine_id, []).append(beat)
    return [machine_row(mid, beats, names.get(mid, mid), now) for mid, beats in sorted(grouped.items())]


def is_stale(beat: Any, now: float) -> bool:
    """The worker has not been heard from for ``HEARTBEAT_LOST_SECONDS``."""
    return bool(now - beat.last_seen.timestamp() >= HEARTBEAT_LOST_SECONDS)


def machine_row(mid: str, beats: list[Any], name: str, now: float) -> dict[str, Any]:
    """One machine of the Machines table, from its workers' heartbeats (at least one). Workers that stopped reporting
    are neither counted nor their steps (ISS-0685)."""
    latest = max(beats, key=lambda b: b.last_seen)
    live = [b for b in beats if not is_stale(b, now)]
    hardware = latest.metadata.get("hardware") or {}
    return {
        "id": mid,
        "name": name,
        "status": "online" if live else "lost",
        "last_heartbeat_at": latest.last_seen,
        "hardware": {
            "cpu_count": hardware.get("cpu_count"),
            "memory_gb": hardware.get("memory_gb"),
            "gpus": hardware.get("gpus") or [],
        },
        "usage": (latest.metadata.get("usage") or None) if live else None,
        "editable": True,
        "removable": not live,
        "worker_count": len(live),
        "active_steps": sum(b.active_tasks for b in live),
    }


def queue(orchestrator: Any, project_names: dict[str, str]) -> list[dict[str, Any]]:
    """Steps of live runs in every project that are running, paused or waiting to start, with their reservation."""
    local = settings.ORCHESTRATION_BACKEND == "local"
    entries = []
    for ctx in orchestrator.active_executions.values():
        if ctx.status not in ("created", "running", "paused", "pending"):
            continue
        run = f"Run #{ctx.run_number}" if ctx.run_number else f"Run {str(ctx.execution_id)[:8]}"
        for node in ctx.pipeline.nodes.values():
            if node.status not in (NodeStatus.RUNNING, NodeStatus.PENDING, NodeStatus.RETRYING):
                continue
            running = node.status == NodeStatus.RUNNING
            paused = controls.node_state(ctx.execution_id, node.id) == PAUSED
            job = node.job
            node_type = str(getattr(node.type, "value", node.type))
            meta = getattr(job, "metadata", None) or {}
            found = meta.get("placement_wait")
            wait: dict[str, Any] = found if isinstance(found, dict) else {}
            unit = meta.get("placed_unit")
            gang = meta.get("placed_units")
            entries.append(
                {
                    "job_id": str(getattr(job, "job_id", None) or f"{ctx.execution_id}:{node.id}"),
                    "execution_id": str(ctx.execution_id),
                    "node_id": node.id,
                    "label": f"{run} · {node.name}",
                    "job_type": str(getattr(getattr(job, "job_type", None), "value", None) or node_type),
                    "project_id": ctx.project_id,
                    "project_name": project_names.get(ctx.project_id, ctx.project_id),
                    "state": "paused" if paused else "running" if running else "queued",
                    "machine_id": machine_id() if running and local else (unit.split("/")[0] if unit else None),
                    "reserved_memory_gb": node_requirements(node, ctx.pipeline)[1],
                    "queued_at": ctx.start_time,
                    "started_at": getattr(node, "start_time", None) if running else None,
                    "pool": wait.get("pool") or _pool_of(node_type, (getattr(node, "metadata", None) or {}).get("compute")),
                    "unit_id": unit if not wait else None,
                    "placed_units": [str(u) for u in gang] if isinstance(gang, list) and not wait else [],
                    "waiting_reason": wait.get("reason"),
                }
            )
    return entries


def _pool_of(node_type: str, compute: dict[str, Any] | None) -> str | None:
    """The pool a step goes to (D23 §8.1), or None when its compute settings cannot be read."""
    from backend.core.pipeline.engine.placement import step_requirements

    try:
        return step_requirements(node_type, compute).pool
    except ValueError:
        return None
