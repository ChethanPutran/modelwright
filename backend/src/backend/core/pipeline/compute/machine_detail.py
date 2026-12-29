"""One machine (D28): its header row, workers, the live steps on it, its agent's reachability checks, and the steps
that ran on it, composed from the sources the Compute screen already reads.

A machine is addressed by its machine id, which is also its compute node's id (D23). It is known when a worker
heartbeat, a node, a node agent or a stored step names it. In local mode the API host is the only machine and its
worker is the in-process executor. With Redis down the page still has what the run store holds (counts, history).
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from redis.exceptions import RedisError

from backend.core.pipeline.compute import hardware, node_admin, service
from backend.core.pipeline.compute.log_tail import read_tail
from backend.core.pipeline.compute.plan import AgentHeartbeat, LogRequest, PlanPublisher
from backend.core.pipeline.engine.run_store import FINISHED_STEPS, RunStore
from backend.core.platform.config import settings

logger = logging.getLogger(__name__)

HEARTBEATS_DOWN = "Worker heartbeats are unavailable (Redis does not answer); the page shows the stored history only"
MAX_ERROR = 300
UNIT_ACTIONS = ["restart", "stop_now", "drain"]
HISTORY_STATUSES = ("all", *FINISHED_STEPS)


LOG_WAIT_SECONDS = 10.0  # the agent answers at its next pass (every 5 s)
LOG_POLL_SECONDS = 0.25
API_UNIT = "api"  # local mode: the in-process executor, whose log is the API's own


class WorkerLogUnavailableError(RuntimeError):
    """Nothing on the machine can read a worker's log (no node agent, a plugin backend)."""


class WorkerLogTimeoutError(TimeoutError):
    """The node agent did not answer in time."""


class MachineHistoryError(ValueError):
    """The history filter or cursor cannot be read; the message says why."""


def _on_machine(entry: dict[str, Any], machine_id: str) -> bool:
    units = [entry.get("unit_id"), *entry.get("placed_units", [])]
    return entry.get("machine_id") == machine_id or any(u and u.split("/")[0] == machine_id for u in units)


def _rank_jobs(current: list[dict[str, Any]]) -> dict[str, list[str]]:
    """The live job ids placed on each unit (every unit of a multi-node step)."""
    jobs: dict[str, list[str]] = {}
    for entry in current:
        for unit in {entry.get("unit_id"), *entry.get("placed_units", [])} - {None}:
            jobs.setdefault(str(unit), []).append(entry["job_id"])
    return jobs


def _beat_fields(beat: Any, now: float) -> dict[str, Any]:
    stale = service.is_stale(beat, now)
    meta = beat.metadata or {}
    return {
        "stale": stale,
        "last_seen_at": beat.last_seen,
        "pools": [str(p) for p in meta.get("pools") or []],
        "gpus": [int(g) for g in meta.get("pinned_gpus") or []],
        "active_steps": 0 if stale else beat.active_tasks,
    }


def _workers(
    machine_id: str,
    beats: list[Any],
    node: dict[str, Any] | None,
    agent: AgentHeartbeat | None,
    jobs: dict[str, list[str]],
    now: float,
) -> list[dict[str, Any]]:
    """A row per planned unit (or, on a machine that is not a node, per unit its agent runs), then the workers whose
    heartbeat matches no unit: plain pipeline workers and ones that stopped reporting (shown as stale)."""
    newest: dict[str, Any] = {}
    for beat in sorted(beats, key=lambda b: b.last_seen):
        unit_id = (beat.metadata or {}).get("unit_id")
        if unit_id:
            newest[str(unit_id)] = beat
    rows: list[dict[str, Any]] = []
    matched: set[int] = set()

    readable = agent is not None  # the agent reads its units' logs (D28 phase 3)

    def unit_row(unit_id: str, name: str, report: dict[str, Any], actions: list[str]) -> dict[str, Any]:
        beat = newest.get(unit_id)
        if beat is not None:
            matched.add(id(beat))
        heard = _beat_fields(beat, now) if beat is not None else {"stale": False, "last_seen_at": None}
        return {
            "worker_id": unit_id,
            "unit": name,
            "pools": report.get("pools") or heard.get("pools") or [],
            "gpus": report.get("gpus") or heard.get("gpus") or [],
            "active_steps": report.get("active_steps", heard.get("active_steps", 0)),
            "stale": heard["stale"],
            "last_seen_at": heard["last_seen_at"],
            "state": report["state"],
            "pid": report.get("pid"),
            "restarts": report.get("restarts", 0),
            "last_exit_code": report.get("last_exit_code"),
            "message": report.get("message", ""),
            "current_job_ids": jobs.get(unit_id, []),
            "actions": actions,
            "log": readable,
        }

    if node is not None:
        for unit in node["units"]:
            actions = ["start"] if unit.get("desired") == "stopped" else UNIT_ACTIONS
            rows.append(unit_row(unit["id"], unit["name"], unit, actions))
    elif agent is not None:
        for report in agent.units:
            name = report.unit_id.split("/", 1)[-1]
            rows.append(unit_row(report.unit_id, name, report.model_dump(), []))
    for beat in sorted(beats, key=lambda b: b.worker_id):
        if id(beat) in matched:
            continue
        fields = _beat_fields(beat, now)
        unit_id = (beat.metadata or {}).get("unit_id")
        rows.append(
            {
                "worker_id": beat.worker_id,
                "unit": str(unit_id).split("/", 1)[-1] if unit_id else None,
                **fields,
                "state": "stale" if fields["stale"] else beat.status,
                "current_job_ids": jobs.get(str(unit_id), []) if unit_id and not fields["stale"] else [],
                "actions": [],
                "log": readable and bool(unit_id),
            }
        )
    return rows


def _status(row: dict[str, Any] | None, node: dict[str, Any] | None, agent: AgentHeartbeat | None) -> str:
    if node is not None and node["status"] == "draining":
        return "draining"
    if row is not None and row["status"] == "online":
        return "online"
    if node is not None:
        return str(node["status"])
    return "online" if agent is not None else "lost"


async def _shared_parts(
    orchestrator: Any, publisher: PlanPublisher | None, machine_id: str
) -> tuple[list[Any], dict[str, str], tuple[Any, ...] | None, AgentHeartbeat | None, int | None, str | None]:
    """Heartbeats, display names, the stored node, its agent and applied plan version, and a warning."""
    beats: list[Any] = []
    names: dict[str, str] = {}
    found = agent = applied = warning = None
    store = getattr(getattr(orchestrator, "node_dispatcher", None), "store", None)
    try:
        if store is None:
            warning = "The shared worker queue is not available"
        else:
            beats = [b for b in await store.list_worker_heartbeats() if b.machine_id == machine_id]
            names = await store.machine_names()
        if publisher is not None:
            found = await publisher.store.get(machine_id)
            agent = await publisher.channel.agent(machine_id)
            applied = await publisher.channel.applied(machine_id)
    except RedisError as exc:
        logger.error("Could not read the workers of machine %s from Redis: %s", machine_id, exc)
        warning = HEARTBEATS_DOWN
    return beats, names, found, agent, applied, warning


async def detail(
    orchestrator: Any,
    publisher: PlanPublisher | None,
    run_store: RunStore,
    machine_id: str,
    project_names: dict[str, str],
    now: datetime | None = None,
    projects: list[str] | None = None,
) -> dict[str, Any]:
    """The machine page (``MachineDetail``). Raises ``service.MachineNotFoundError`` when nothing names the id.

    ``projects`` set is a project member's read-only view (D28 §7): only the steps of those projects, no node, checks
    or actions, and not found unless one of their steps runs or ran on the machine."""
    now = now or datetime.now(UTC)
    ts = now.timestamp()
    backend = settings.ORCHESTRATION_BACKEND
    current = service.queue(orchestrator, project_names)
    row: dict[str, Any] | None = None
    node: dict[str, Any] | None = None
    agent: AgentHeartbeat | None = None
    workers: list[dict[str, Any]] = []
    warning: str | None = None
    names: dict[str, str] = {}
    if backend == "shared_memory":
        current = [e for e in current if _on_machine(e, machine_id)]
        beats, names, found, agent, applied, warning = await _shared_parts(orchestrator, publisher, machine_id)
        if beats:
            row = service.machine_row(machine_id, beats, names.get(machine_id, machine_id), ts)
        if found is not None:
            active = {
                str(b.metadata["unit_id"]): b.active_tasks
                for b in beats
                if (b.metadata or {}).get("unit_id") and not service.is_stale(b, ts)
            }
            stored, units, version = found
            node = node_admin.node_view(stored, units, version, agent, applied, active)
        workers = _workers(machine_id, beats, node, agent, _rank_jobs(current), ts)
    else:
        row = next((m for m in await service.machines(orchestrator) if m["id"] == machine_id), None)
        if backend == "local":
            if row is not None:
                workers = [
                    {
                        "worker_id": f"{machine_id}/{API_UNIT}",
                        "unit": API_UNIT,
                        "log": True,
                        "state": "running",
                        "last_seen_at": now,
                        "active_steps": row["active_steps"],
                        "current_job_ids": [e["job_id"] for e in current if e["state"] == "running"],
                        "actions": [],
                    }
                ]
            else:
                current = []
        else:
            current = [e for e in current if _on_machine(e, machine_id)]
            warning = f"The {backend} backend reports machines, not their workers; workers are not shown"
    if projects is not None:
        return await _member_view(run_store, machine_id, projects, row, workers, current, names, backend, now)
    if row is None and node is None and agent is None and not await run_store.ran_on(machine_id):
        raise service.MachineNotFoundError(f"No machine {machine_id!r} has reported or run a step")
    checks = node["checks"] if node is not None else node_admin.public_checks(agent)
    name = names.get(machine_id) or (row or {}).get("name") or (node or {}).get("name") or machine_id
    return {
        "id": machine_id,
        "name": name,
        "status": "online" if backend == "local" and row is not None else _status(row, node, agent),
        "machine": row,
        "node": node,
        "workers": workers,
        "current": current,
        "checks": checks,
        "checks_at": node["checks_at"] if node is not None else (agent.checked_at if agent else None),
        "counts_24h": await run_store.step_counts_on(machine_id, now - timedelta(hours=24)),
        "warning": warning,
        "read_only": False,
    }


async def _member_view(
    run_store: RunStore,
    machine_id: str,
    projects: list[str],
    row: dict[str, Any] | None,
    workers: list[dict[str, Any]],
    current: list[dict[str, Any]],
    names: dict[str, str],
    backend: str,
    now: datetime,
) -> dict[str, Any]:
    """The machine as a project member sees it: their own live steps and history, the workers without actions."""
    mine = [e for e in current if e["project_id"] in projects]
    if not mine and not await run_store.ran_on(machine_id, projects):
        raise service.MachineNotFoundError(f"No machine {machine_id!r} has run a step of your projects")
    visible = {e["job_id"] for e in mine}
    return {
        "id": machine_id,
        "name": names.get(machine_id) or (row or {}).get("name") or machine_id,
        "status": "online" if backend == "local" and row is not None else _status(row, None, None),
        "machine": {**row, "editable": False, "removable": False} if row is not None else None,
        "node": None,
        "workers": [
            {**w, "actions": [], "log": False, "current_job_ids": [j for j in w["current_job_ids"] if j in visible]}
            for w in workers
        ],
        "current": mine,
        "checks": [],
        "checks_at": None,
        "counts_24h": await run_store.step_counts_on(machine_id, now - timedelta(hours=24), projects),
        "warning": None,
        "read_only": True,
    }


def encode_cursor(step: dict[str, Any]) -> str:
    raw = json.dumps([step["ended_at"].isoformat(), step["execution_id"], step["node_id"]])
    return base64.urlsafe_b64encode(raw.encode()).decode()


def decode_cursor(cursor: str) -> tuple[datetime, str, str]:
    try:
        ended, execution_id, node_id = json.loads(base64.urlsafe_b64decode(cursor.encode()))
        at = datetime.fromisoformat(ended)
    except (binascii.Error, ValueError, TypeError) as exc:
        raise MachineHistoryError("The cursor cannot be read; start again from the first page") from exc
    return (at if at.tzinfo else at.replace(tzinfo=UTC)), str(execution_id), str(node_id)


def _first_line(error: str | None) -> str | None:
    if not error:
        return None
    return error.strip().splitlines()[0][:MAX_ERROR] if error.strip() else None


async def history(
    run_store: RunStore,
    machine_id: str,
    project_names: dict[str, str],
    status: str = "all",
    since: datetime | None = None,
    until: datetime | None = None,
    limit: int = 50,
    cursor: str | None = None,
    projects: list[str] | None = None,
) -> dict[str, Any]:
    """A page of the finished steps that ran on the machine (``MachineStepPage``), the last to end first; with
    ``projects``, only those projects' steps. Steps older than ``COMPUTE_MACHINE_HISTORY_DAYS`` are left out at once,
    before start-up clears them."""
    if status not in HISTORY_STATUSES:
        raise MachineHistoryError(f"status is one of {', '.join(HISTORY_STATUSES)}")
    statuses = FINISHED_STEPS if status == "all" else (status,)
    after = decode_cursor(cursor) if cursor else None
    if settings.COMPUTE_MACHINE_HISTORY_DAYS > 0:
        kept_from = datetime.now(UTC) - timedelta(days=settings.COMPUTE_MACHINE_HISTORY_DAYS)
        since = max(since if since.tzinfo else since.replace(tzinfo=UTC), kept_from) if since else kept_from
    rows = await run_store.machine_steps(machine_id, statuses, since, until, limit + 1, after, projects)
    items = []
    for step in rows[:limit]:
        run = f"Run #{step['run_number']}" if step["run_number"] else f"Run {step['execution_id'][:8]}"
        started, ended = step["started_at"], step["ended_at"]
        items.append(
            {
                "execution_id": step["execution_id"],
                "node_id": step["node_id"],
                "project_id": step["project_id"],
                "project_name": project_names.get(step["project_id"], step["project_id"]),
                "label": f"{run} · {step['name'] or step['node_id']}",
                "job_type": step["type"],
                "unit_id": step["unit_id"],
                "status": step["status"],
                "started_at": started,
                "ended_at": ended,
                "duration_seconds": (ended - started).total_seconds() if started and ended else None,
                "error": _first_line(step["error"]),
            }
        )
    return {"items": items, "next_cursor": encode_cursor(rows[limit - 1]) if len(rows) > limit else None}


async def worker_log(
    publisher: PlanPublisher | None,
    machine_id: str,
    unit: str,
    lines: int,
    redact: Callable[[str], str],
    wait: float = LOG_WAIT_SECONDS,
) -> dict[str, Any]:
    """The end of a worker's log (``WorkerLogTail``, D28 phase 3): read by the machine's node agent and answered over
    the plan channel, or in local mode the API's own log. ``redact`` hides every project's secrets (a worker runs any
    project's steps); the agent has already hidden the values it knows."""
    backend = settings.ORCHESTRATION_BACKEND
    unit_id = f"{machine_id}/{unit}"
    if backend == "local":
        if machine_id != hardware.machine_id() or unit != API_UNIT:
            raise service.MachineNotFoundError(f"No worker {unit_id!r} runs here")
        try:
            tail = await asyncio.to_thread(read_tail, Path(settings.LOG_PATH) / "app.log", lines)
        except FileNotFoundError:
            return _log_view(unit_id, False, detail="The API writes no log file", source="api")
        return _log_view(unit_id, True, redact(tail.text), tail.truncated, tail.size_bytes, source="api")
    if backend != "shared_memory" or publisher is None:
        raise WorkerLogUnavailableError(f"The {backend} backend reports machines, not their workers' logs")
    if await publisher.channel.agent(machine_id) is None:
        raise WorkerLogUnavailableError(
            "No node agent reports from this machine; worker logs are read by the agent (modelwright-node)"
        )
    request = LogRequest(request_id=uuid.uuid4().hex, lines=lines)
    await publisher.channel.request_log(machine_id, unit_id, request)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + wait
    while (reply := await publisher.channel.log_reply(request.request_id)) is None:
        if loop.time() >= deadline:
            raise WorkerLogTimeoutError(f"The agent on {machine_id} did not answer within {wait:.0f} s; try again")
        await asyncio.sleep(LOG_POLL_SECONDS)
    return _log_view(
        unit_id,
        reply.available,
        redact(reply.text),
        reply.truncated,
        reply.size_bytes,
        reply.detail,
        "agent",
        reply.read_at,
    )


def _log_view(
    unit_id: str,
    available: bool,
    text: str = "",
    truncated: bool = False,
    size_bytes: int | None = None,
    detail: str = "",
    source: str = "agent",
    read_at: datetime | None = None,
) -> dict[str, Any]:
    return {
        "unit_id": unit_id,
        "available": available,
        "text": text,
        "truncated": truncated,
        "size_bytes": size_bytes,
        "detail": detail,
        "source": source,
        "read_at": read_at or datetime.now(UTC),
    }
