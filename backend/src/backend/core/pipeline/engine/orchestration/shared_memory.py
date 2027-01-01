"""Redis-backed shared memory, leases, and task transport."""

from __future__ import annotations

from collections.abc import Awaitable, Iterable
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from uuid import UUID

from redis.asyncio import Redis
from redis.exceptions import ResponseError, WatchError

from backend.core.platform.config import settings

from .models import (
    TERMINAL_STATES,
    OrchestrationEvent,
    OrchestrationTask,
    SharedMemoryRecord,
    TaskState,
    WorkerHeartbeat,
)

# XAUTOCLAIM replies [next_start_id, messages, ...]; the messages are the second item.
_XAUTOCLAIM_MIN_PARTS = 2

# How long a reply may take before the connection counts as lost. It must be longer than a worker's wait for its next
# task (``read_tasks``); the default of redis-py 8 is that same 5 seconds, which ended every idle worker (ISS-0697).
SOCKET_TIMEOUT_SECONDS = 30

# How often a checked write (``write_if_owner``) starts over when the record changes between its read and its write.
_CHECKED_WRITE_ATTEMPTS = 5


# How long the record of a finished task is kept. Longer than any machine stays away with its message unacknowledged
# and still expects it; a message without a record is dropped by the worker that reads it.
FINISHED_TASK_RETENTION = timedelta(days=7)

# About how many events the event stream keeps.
EVENT_STREAM_LENGTH = 10_000

# How long the heartbeat of a worker that stopped is kept.
HEARTBEAT_RETENTION = timedelta(days=1)

MACHINE_NAMES_KEY = "shared-memory:machine-names"


UNIT_STREAM_PREFIX = "shared-memory:tasks:unit:"
_STREAM_TAG = "stream:"


def unit_stream(unit_id: str) -> str:
    """The task stream of one compute unit (D23 §8.2): the Placer writes a step there, only that unit's worker reads
    it; lease recovery (XAUTOCLAIM) works per stream as on the shared one."""
    return f"{UNIT_STREAM_PREFIX}{unit_id}"


def _expiry(task: OrchestrationTask) -> timedelta | None:
    """A finished task's record expires (ISS-0718); an unfinished one stays."""
    return FINISHED_TASK_RETENTION if task.state in TERMINAL_STATES else None


def _as_datetime(server_time: tuple[int, int]) -> datetime:
    """Redis's ``TIME`` reply (seconds, microseconds)."""
    seconds, microseconds = server_time
    return datetime.fromtimestamp(seconds, UTC) + timedelta(microseconds=microseconds)


class SharedMemoryStore:
    """Redis namespace used by the orchestration layer. A worker that runs a compute unit reads its unit's stream
    (``use_unit_stream``); every other reader and writer uses the shared ``task_stream_name``."""

    task_stream_name = "shared-memory:tasks"
    delayed_queue_name = "shared-memory:delayed"
    event_stream_name = "shared-memory:events"
    worker_heartbeat_prefix = "shared-memory:worker:"
    task_record_prefix = "shared-memory:task:"
    shared_memory_prefix = "shared-memory:namespace:"
    consumer_group = "shared-memory-workers"

    def __init__(self, redis_url: str | None = None) -> None:
        self.redis_url = redis_url or settings.REDIS_URL
        self.redis = Redis.from_url(self.redis_url, decode_responses=True, socket_timeout=SOCKET_TIMEOUT_SECONDS)
        self._connected = False

    async def ping(self) -> None:
        await self.redis.ping()
        self._connected = True

    async def ensure_consumer_group(self) -> None:
        await self._ensure_group(self.task_stream_name)

    async def _ensure_group(self, stream: str) -> None:
        try:
            # id "0": a unit's stream may receive its first task before its worker creates the group.
            start = "$" if stream == type(self).task_stream_name else "0"
            await self.redis.xgroup_create(stream, self.consumer_group, id=start, mkstream=True)
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    async def close(self) -> None:
        if self._connected:
            await self.redis.aclose()
            self._connected = False

    async def record_event(self, event: OrchestrationEvent) -> None:
        await self.redis.xadd(
            self.event_stream_name, {"event": event.model_dump_json()}, maxlen=EVENT_STREAM_LENGTH, approximate=True
        )

    async def store_task(self, task: OrchestrationTask) -> None:
        await self.redis.set(self._task_key(task.task_id), task.model_dump_json(), ex=_expiry(task))

    async def load_task(self, task_id: UUID) -> OrchestrationTask | None:
        payload = await self.redis.get(self._task_key(task_id))
        if not payload:
            return None
        return OrchestrationTask.model_validate_json(payload)

    async def update_task(self, task: OrchestrationTask) -> None:
        task.touch()
        await self.store_task(task)

    async def write_if_owner(self, task: OrchestrationTask, expected_token: str | None) -> bool:
        """Write ``task`` only while its stored record is unfinished and holds ``expected_token`` (ISS-0705).

        A worker passes the token it saw when it took the task on (``None`` for a task nobody has taken), or its own
        token when it writes a result. False, and nothing written, when the task was finished, cancelled or taken
        over by another worker meanwhile. A missing record counts as untaken. Read and write are one transaction
        (WATCH): a record changed in between makes the check start over.
        """
        key = self._task_key(task.task_id)
        task.touch()
        payload = task.model_dump_json()
        async with self.redis.pipeline(transaction=True) as pipe:
            for _ in range(_CHECKED_WRITE_ATTEMPTS):
                try:
                    await pipe.watch(key)
                    current = await pipe.get(key)
                    stored = OrchestrationTask.model_validate_json(current) if current else None
                    held = stored.lease_token if stored is not None else None
                    if (stored is not None and stored.state in TERMINAL_STATES) or held != expected_token:
                        return False  # leaving the pipeline block ends the WATCH
                    pipe.multi()  # type: ignore[no-untyped-call]  # unannotated in redis-py
                    pipe.set(key, payload, ex=_expiry(task))
                    await pipe.execute()
                    return True
                except WatchError:
                    continue
        return False

    async def cancel_task(self, task_id: UUID) -> OrchestrationTask | None:
        """Mark the task cancelled unless it is finished: a result written a moment before stays (ISS-0708). The task as
        stored afterwards; None when there is no such task."""
        key = self._task_key(task_id)
        async with self.redis.pipeline(transaction=True) as pipe:
            for _ in range(_CHECKED_WRITE_ATTEMPTS):
                try:
                    await pipe.watch(key)
                    current = await pipe.get(key)
                    if not current:
                        return None
                    task = OrchestrationTask.model_validate_json(current)
                    if task.state in TERMINAL_STATES:
                        return task
                    task.mark_cancelled()
                    pipe.multi()  # type: ignore[no-untyped-call]  # unannotated in redis-py
                    pipe.set(key, task.model_dump_json(), ex=_expiry(task))
                    await pipe.execute()
                    return task
                except WatchError:
                    continue
        raise WatchError(f"task {task_id} kept changing while it was being cancelled")

    def use_unit_stream(self, unit_id: str) -> None:
        """Read, claim, renew and acknowledge on ``unit_id``'s stream instead of the shared one."""
        self.task_stream_name = unit_stream(unit_id)

    async def enqueue_task(self, task: OrchestrationTask, stream: str | None = None) -> str:
        """Add the task to ``stream`` (a unit's stream), or to the shared stream. Its record and its message are written
        together: a record without a message would never reach a worker (ISS-0710)."""
        if stream and stream != self.task_stream_name:
            task.tags = [*[t for t in task.tags if not t.startswith(_STREAM_TAG)], f"{_STREAM_TAG}{stream}"]
            await self._ensure_group(stream)
        async with self.redis.pipeline(transaction=True) as pipe:
            event = OrchestrationEvent(
                event_type="task_enqueued",
                task_id=task.task_id,
                data={"task_id": str(task.task_id), "priority": task.priority.value},
            )
            pipe.xadd(
                self.event_stream_name, {"event": event.model_dump_json()}, maxlen=EVENT_STREAM_LENGTH, approximate=True
            )
            self._queue_writes(pipe, task, stream or self.task_stream_name)
            return cast(str, (await pipe.execute())[-1])

    def _queue_writes(self, pipe: Any, task: OrchestrationTask, stream: str) -> None:
        """Add the two writes that queue a task to the transaction ``pipe``: its record and its message."""
        payload = task.model_dump_json()
        pipe.set(self._task_key(task.task_id), payload)
        pipe.xadd(stream, {"task_id": str(task.task_id), "task": payload})

    async def read_tasks(
        self,
        consumer_name: str,
        count: int = 1,
        block_ms: int = 1000,
    ) -> list[tuple[str, dict[str, str]]]:
        entries = await self.redis.xreadgroup(
            groupname=self.consumer_group,
            consumername=consumer_name,
            streams={self.task_stream_name: ">"},
            count=count,
            block=block_ms,
        )
        return self._normalize_stream_entries(entries)

    async def claim_stale_tasks(
        self,
        consumer_name: str,
        min_idle_ms: int,
        count: int = 10,
    ) -> list[tuple[str, dict[str, str]]]:
        response = await self.redis.xautoclaim(
            name=self.task_stream_name,
            groupname=self.consumer_group,
            consumername=consumer_name,
            min_idle_time=min_idle_ms,
            start_id="0-0",
            count=count,
        )

        # redis-py returns [next_start_id, messages, deleted_ids] (a list).
        if isinstance(response, (list, tuple)) and len(response) >= _XAUTOCLAIM_MIN_PARTS:
            messages = response[1]
            return self._normalize_stream_entries([(self.task_stream_name, messages)])
        return []

    async def renew_lease(self, consumer_name: str, message_id: str) -> None:
        """Reset the message's idle time so other workers do not reclaim it."""
        await self.redis.xclaim(
            self.task_stream_name,
            self.consumer_group,
            consumer_name,
            min_idle_time=0,
            message_ids=[message_id],
            justid=True,
        )

    async def acknowledge_task(self, message_id: str) -> None:
        """Acknowledge the message and remove it: nothing reads a finished step's message again (ISS-0718)."""
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.xack(self.task_stream_name, self.consumer_group, message_id)
            pipe.xdel(self.task_stream_name, message_id)
            await pipe.execute()

    async def schedule_retry(self, task: OrchestrationTask) -> bool:
        """Put the task in the delayed queue for another attempt; False, and nothing changed, when the worker calling
        it no longer holds the task (``write_if_owner``)."""
        token = task.lease_token
        task.schedule_retry()
        if not await self.write_if_owner(task, token):
            return False
        due_at = datetime.now(UTC).timestamp() + task.retry_delay_seconds
        await self.redis.zadd(self.delayed_queue_name, {str(task.task_id): due_at})
        await self.record_event(
            OrchestrationEvent(
                event_type="task_retry_scheduled",
                task_id=task.task_id,
                data={"task_id": str(task.task_id), "attempt": task.attempt, "retry_at": due_at},
            )
        )
        return True

    async def release_due_retries(self, limit: int = 100) -> list[OrchestrationTask]:
        """Queue the tasks whose retry is due. Each moves in one transaction, so a crash leaves it in the delayed queue
        or queued, never lost between them (ISS-0710)."""
        now_ts = datetime.now(UTC).timestamp()
        task_ids = await self.redis.zrangebyscore(self.delayed_queue_name, min="-inf", max=now_ts, start=0, num=limit)
        released = [await self._release_retry(UUID(str(task_id))) for task_id in task_ids]
        return [task for task in released if task is not None]

    async def _release_retry(self, task_id: UUID) -> OrchestrationTask | None:
        """Move one task from the delayed queue to its stream; None when another coordinator moved it, or when it no
        longer waits for a retry (cancelled, or taken on by the worker that reclaimed its message)."""
        key, member = self._task_key(task_id), str(task_id)
        async with self.redis.pipeline(transaction=True) as pipe:
            try:
                await pipe.watch(key, self.delayed_queue_name)
                if await pipe.zscore(self.delayed_queue_name, member) is None:
                    return None
                current = await pipe.get(key)
                task = OrchestrationTask.model_validate_json(current) if current else None
                waiting = task is not None and task.state == TaskState.RETRYING
                pipe.multi()  # type: ignore[no-untyped-call]  # unannotated in redis-py
                pipe.zrem(self.delayed_queue_name, member)
                if task is not None and waiting:
                    task.state = TaskState.QUEUED
                    task.assigned_worker = None
                    task.touch()
                    stream = next((t[len(_STREAM_TAG) :] for t in task.tags if t.startswith(_STREAM_TAG)), None)
                    self._queue_writes(pipe, task, stream or self.task_stream_name)
                await pipe.execute()
            except WatchError:
                return None  # changed meanwhile: the next scan looks at it again
        return task if waiting else None

    async def set_shared_value(
        self,
        namespace: str,
        key: str,
        value: Any,
        ttl_seconds: int | None = None,
    ) -> None:
        record = SharedMemoryRecord(namespace=namespace, key=key, value=value, ttl_seconds=ttl_seconds)
        redis_key = self._shared_key(namespace, key)
        payload = record.model_dump_json()
        if ttl_seconds:
            await self.redis.setex(redis_key, ttl_seconds, payload)
        else:
            await self.redis.set(redis_key, payload)

    async def get_shared_value(self, namespace: str, key: str) -> Any | None:
        payload = await self.redis.get(self._shared_key(namespace, key))
        if not payload:
            return None
        record = SharedMemoryRecord.model_validate_json(payload)
        return record.value

    async def delete_shared_value(self, namespace: str, key: str) -> None:
        await self.redis.delete(self._shared_key(namespace, key))

    async def list_shared_keys(self, namespace: str) -> list[str]:
        pattern = f"{self.shared_memory_prefix}{namespace}:*"
        keys = await self.redis.keys(pattern)
        return [str(key).split(":", 3)[-1] for key in keys]

    async def write_heartbeat(self, heartbeat: WorkerHeartbeat) -> None:
        """Store the heartbeat with Redis's time as its ``last_seen``: the worker's own clock may be wrong (ISS-0711)."""
        heartbeat = heartbeat.model_copy(update={"last_seen": _as_datetime(await self.redis.time())})
        redis_key = f"{self.worker_heartbeat_prefix}{heartbeat.worker_id}"
        await self.redis.setex(redis_key, heartbeat.capacity * 10, heartbeat.model_dump_json())
        await self.redis.hset("shared-memory:worker-heartbeats", heartbeat.worker_id, heartbeat.model_dump_json())

    async def list_worker_heartbeats(self) -> list[WorkerHeartbeat]:
        """Every worker's last heartbeat. ``last_seen`` is converted from Redis's clock to this process's, so its age by
        the local clock is its age by Redis's, whatever the clocks of the worker and of this machine say (ISS-0711)."""
        async with self.redis.pipeline(transaction=False) as pipe:
            pipe.hvals("shared-memory:worker-heartbeats")
            pipe.time()
            values, server_time = await pipe.execute()
        offset = datetime.now(UTC) - _as_datetime(server_time)
        beats = [WorkerHeartbeat.model_validate_json(value) for value in values]
        return [beat.model_copy(update={"last_seen": beat.last_seen + offset}) for beat in beats]

    async def drop_old_heartbeats(self, retention: timedelta = HEARTBEAT_RETENTION) -> list[str]:
        """Forget the workers silent for ``retention`` (ISS-0707); the worker ids dropped. Every start of a worker has a
        new id, so their heartbeats would pile up. The newest of each machine stays: it shows the machine as offline
        until an admin removes it."""
        beats = await self.list_worker_heartbeats()
        newest = {b.machine_id: b.worker_id for b in sorted(beats, key=lambda b: b.last_seen)}
        cutoff = datetime.now(UTC) - retention
        old = [b.worker_id for b in beats if b.last_seen < cutoff and newest[b.machine_id] != b.worker_id]
        if old:
            await self.redis.hdel("shared-memory:worker-heartbeats", *old)
        return old

    async def delete_machine(self, machine_id: str) -> int:
        """Forget the heartbeats of every worker of ``machine_id`` and its display name; the number of workers dropped.
        A worker that is still running writes its heartbeat again, so callers refuse a machine that is online."""
        gone = [b.worker_id for b in await self.list_worker_heartbeats() if b.machine_id == machine_id]
        for worker_id in gone:
            await self.redis.hdel("shared-memory:worker-heartbeats", worker_id)
            await self.redis.delete(f"{self.worker_heartbeat_prefix}{worker_id}")
        await self.redis.hdel(MACHINE_NAMES_KEY, machine_id)
        return len(gone)

    async def machine_names(self) -> dict[str, str]:
        """Display names set for machines (machine_id -> name)."""
        raw = await cast("Awaitable[dict[Any, Any]]", self.redis.hgetall(MACHINE_NAMES_KEY))
        return {str(k): str(v) for k, v in raw.items()}

    async def set_machine_name(self, machine_id: str, name: str | None) -> None:
        """Give a machine a display name; ``None`` or empty goes back to its machine_id."""
        if name:
            await self.redis.hset(MACHINE_NAMES_KEY, machine_id, name)
        else:
            await self.redis.hdel(MACHINE_NAMES_KEY, machine_id)

    async def list_tasks(self) -> list[OrchestrationTask]:
        tasks: list[OrchestrationTask] = []
        async for key in self.redis.scan_iter(match=f"{self.task_record_prefix}*"):
            payload = await self.redis.get(key)
            if payload:
                tasks.append(OrchestrationTask.model_validate_json(payload))
        return tasks

    async def stale_worker_ids(self, heartbeat_timeout_seconds: int) -> list[str]:
        heartbeats = await self.list_worker_heartbeats()
        cutoff = datetime.now(UTC).timestamp() - heartbeat_timeout_seconds
        stale_workers: list[str] = []
        for heartbeat in heartbeats:
            if heartbeat.last_seen.timestamp() < cutoff:
                stale_workers.append(heartbeat.worker_id)
        return stale_workers

    def _task_key(self, task_id: UUID) -> str:
        return f"{self.task_record_prefix}{task_id}"

    def _shared_key(self, namespace: str, key: str) -> str:
        return f"{self.shared_memory_prefix}{namespace}:{key}"

    def _normalize_stream_entries(self, entries: Iterable[Any]) -> list[tuple[str, dict[str, str]]]:
        normalized: list[tuple[str, dict[str, str]]] = []
        for _, stream_entries in entries:
            for message_id, payload in stream_entries:
                # XAUTOCLAIM returns None payloads for deleted entries.
                normalized.append((message_id, payload or {}))
        return normalized