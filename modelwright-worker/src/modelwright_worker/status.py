"""What the workers do, read from the server's Redis (nothing is written)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Protocol

# A worker writes a heartbeat every 5 seconds; after this long without one it is gone or cut off.
STALE_SECONDS = 60
LIVE_STATES = frozenset({"queued", "leased", "running", "retrying"})
_MINUTE = 60
_HOUR = 3600


class Worker(Protocol):
    """The fields used of the backend's ``WorkerHeartbeat``."""

    worker_id: str
    machine_id: str
    status: str
    active_tasks: int
    capacity: int
    last_seen: datetime


class Task(Protocol):
    """The fields used of the backend's ``OrchestrationTask``."""

    name: str
    state: Any  # the backend's TaskState, a string enum
    payload: dict[str, Any]
    assigned_worker: str | None
    created_at: datetime
    started_at: datetime | None


async def read(redis_url: str) -> tuple[list[Worker], list[Task]]:
    """Every worker's last heartbeat and every task Redis still holds."""
    from backend.core.pipeline.engine.orchestration.shared_memory import SharedMemoryStore

    store = SharedMemoryStore(redis_url)
    try:
        return await store.list_worker_heartbeats(), await store.list_tasks()
    finally:
        await store.close()


def duration(since: datetime | None, now: datetime) -> str:
    if since is None:
        return "-"
    seconds = max(0, int((now - since).total_seconds()))
    if seconds >= _HOUR:
        return f"{seconds // _HOUR}h{seconds % _HOUR // _MINUTE:02d}m"
    return f"{seconds // _MINUTE}m{seconds % _MINUTE:02d}s"


def report(
    workers: Sequence[Worker], tasks: Sequence[Task], machine: str | None = None, now: datetime | None = None
) -> str:
    """The workers and unfinished jobs of ``machine``; None for every machine, with the jobs still waiting."""
    now = now or datetime.now(UTC)
    shown = sorted((w for w in workers if machine in (None, w.machine_id)), key=lambda w: w.worker_id)
    ids = {w.worker_id for w in shown}
    jobs = sorted(
        (t for t in tasks if str(t.state) in LIVE_STATES and (machine is None or t.assigned_worker in ids)),
        key=lambda t: t.created_at,
    )
    lines = [f"Workers ({machine or 'all machines'}):"]
    for w in shown:
        state = "STALE" if (now - w.last_seen).total_seconds() > STALE_SECONDS else w.status
        seen = duration(w.last_seen, now)
        lines.append(f"  {w.worker_id:<40} {state:<9} jobs {w.active_tasks}/{w.capacity}  seen {seen} ago")
    lines += [] if shown else ["  none"]
    lines += ["", f"Jobs ({len(jobs)}):"]
    for t in jobs:
        label = str(t.payload.get("label") or t.payload.get("job_type") or t.name)
        since = duration(t.started_at, now)
        lines.append(f"  {t.state!s:<10} {label:<34} on {t.assigned_worker or '-':<40} for {since}")
    lines += [] if jobs else ["  none"]
    if machine is None:
        counts = Counter(str(t.state) for t in tasks)
        lines += ["", "All tasks: " + (", ".join(f"{n} {state}" for state, n in sorted(counts.items())) or "none")]
    return "\n".join(lines)
