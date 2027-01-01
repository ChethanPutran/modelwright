"""A task's record and its stream message are written together (ISS-0710): a connection lost at any moment leaves a task
that is queued or not, never one that no worker will get. A cancel leaves a finished task alone (ISS-0708). Uses a real Redis, like test_task_fencing.py."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

import pytest
import redis
from redis.asyncio import Redis
from redis.asyncio.connection import AbstractConnection
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import ConnectionError as RedisConnectionError

from backend.core.pipeline.engine.orchestration.coordinator import DistributedOrchestrationCoordinator
from backend.core.pipeline.engine.orchestration.models import OrchestrationTask, TaskState
from backend.core.pipeline.engine.orchestration.shared_memory import SharedMemoryStore

from .test_task_fencing import TASK, redis_db  # noqa: F401  (fixture)

MAX_SENDS = 30


async def _with_lost_connections(
    monkeypatch: pytest.MonkeyPatch, redis_url: str, work: Callable[[SharedMemoryStore], Awaitable[Any]]
) -> int:
    """Run ``work`` with the connection lost after 0, 1, 2, ... sends until it gets through; the number of sends."""
    send = AbstractConnection.send_packed_command
    for allowed in range(MAX_SENDS):
        left = allowed

        async def failing(self: Any, command: Any, *args: Any, **kwargs: Any) -> None:
            nonlocal left
            if left == 0:
                raise RedisConnectionError("the connection was lost")
            left -= 1
            await send(self, command, *args, **kwargs)

        store = SharedMemoryStore(redis_url)
        store.redis = Redis.from_url(redis_url, decode_responses=True, retry=Retry(NoBackoff(), 0))
        monkeypatch.setattr(AbstractConnection, "send_packed_command", failing)
        try:
            await work(store)
            return allowed
        except RedisConnectionError:
            continue
        finally:
            monkeypatch.setattr(AbstractConnection, "send_packed_command", send)
            await store.redis.aclose()
    raise AssertionError(f"the work did not get through with {MAX_SENDS} sends")


async def _queued(store: SharedMemoryStore) -> set[str]:
    return {fields["task_id"] for _, fields in await store.redis.xrange(store.task_stream_name)}


def test_a_connection_lost_while_queueing_leaves_no_record_without_a_message(
    redis_db: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check() -> None:
        store = SharedMemoryStore(redis_db)
        sends = await _with_lost_connections(
            monkeypatch, redis_db, lambda broken: broken.enqueue_task(OrchestrationTask(name=TASK))
        )
        records = {str(task.task_id) for task in await store.list_tasks()}
        assert sends > 0 and records == await _queued(store)
        await store.redis.aclose()

    asyncio.run(check())


def test_a_connection_lost_while_releasing_a_retry_does_not_lose_it(
    redis_db: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check() -> None:
        store = SharedMemoryStore(redis_db)
        task = OrchestrationTask(name=TASK, state=TaskState.RETRYING)
        await store.store_task(task)
        await store.redis.zadd(store.delayed_queue_name, {str(task.task_id): datetime.now(UTC).timestamp() - 1})

        async def release(broken: SharedMemoryStore) -> None:
            if not await broken.release_due_retries():  # redis-py reports a loss during WATCH as a changed key
                raise RedisConnectionError("not released yet")

        await _with_lost_connections(monkeypatch, redis_db, release)
        assert await _queued(store) == {str(task.task_id)}
        assert await store.redis.zcard(store.delayed_queue_name) == 0
        stored = await store.load_task(task.task_id)
        assert stored is not None and stored.state == TaskState.QUEUED
        await store.redis.aclose()

    asyncio.run(check())


def test_a_task_cancelled_while_it_waits_for_its_retry_stays_cancelled(redis_db: str) -> None:
    async def check() -> None:
        store = SharedMemoryStore(redis_db)
        task = OrchestrationTask(name=TASK, state=TaskState.RETRYING)
        await store.store_task(task)
        await store.redis.zadd(store.delayed_queue_name, {str(task.task_id): datetime.now(UTC).timestamp() - 1})
        await DistributedOrchestrationCoordinator(store=store).cancel_task(task.task_id)

        assert await store.release_due_retries() == []
        stored = await store.load_task(task.task_id)
        assert stored is not None and stored.state == TaskState.CANCELLED
        assert await _queued(store) == set() and await store.redis.zcard(store.delayed_queue_name) == 0
        await store.redis.aclose()

    asyncio.run(check())


def test_two_coordinators_release_a_retry_once(redis_db: str) -> None:
    async def check() -> None:
        stores = [SharedMemoryStore(redis_db) for _ in range(2)]
        for _ in range(20):
            task = OrchestrationTask(name=TASK, state=TaskState.RETRYING)
            await stores[0].store_task(task)
            await stores[0].redis.zadd(stores[0].delayed_queue_name, {str(task.task_id): 1.0})
        while await stores[0].redis.zcard(stores[0].delayed_queue_name):
            await asyncio.gather(*(store.release_due_retries() for store in stores))
        assert await stores[0].redis.xlen(stores[0].task_stream_name) == 20
        for store in stores:
            await store.redis.aclose()

    asyncio.run(check())


def test_a_cancel_leaves_a_result_written_a_moment_before(redis_db: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The worker writes its result after the cancel has read the record and before it writes (ISS-0708)."""
    mark_cancelled = OrchestrationTask.mark_cancelled

    def finished_meanwhile(task: OrchestrationTask) -> None:
        done = task.model_copy(deep=True)
        done.mark_succeeded({"value": 7})
        with redis.Redis.from_url(redis_db) as client:
            client.set(f"{SharedMemoryStore.task_record_prefix}{task.task_id}", done.model_dump_json())
        mark_cancelled(task)

    async def check() -> None:
        store = SharedMemoryStore(redis_db)
        task = OrchestrationTask(name=TASK)
        await store.enqueue_task(task)
        monkeypatch.setattr(OrchestrationTask, "mark_cancelled", finished_meanwhile)
        cancelled = await DistributedOrchestrationCoordinator(store=store).cancel_task(task.task_id)
        stored = await store.load_task(task.task_id)
        assert stored is not None and stored.state == TaskState.SUCCEEDED and stored.result == {"value": 7}
        assert cancelled is not None and cancelled.state == TaskState.SUCCEEDED
        await store.redis.aclose()

    asyncio.run(check())
