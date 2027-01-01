"""A worker writes a task's record only while it still holds the task (ISS-0705).

When a worker loses its lease (Redis out of reach for longer than the lease, or a long pause), another worker can take
the task over. The first worker must then stop, and must not overwrite the record, acknowledge the message or schedule
a retry when its late outcome arrives. Uses a real Redis (REDIS_TEST_URL, default database 15 on localhost), skipped
when it is unreachable, like test_pipeline_bridge.py.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Iterator
from typing import Any
from uuid import uuid4

import pytest
import redis

from backend.core.pipeline.engine.orchestration.models import OrchestrationTask, TaskState
from backend.core.pipeline.engine.orchestration.shared_memory import SharedMemoryStore
from backend.core.pipeline.engine.orchestration.worker import SharedMemoryWorker

REDIS_URL = os.environ.get("REDIS_TEST_URL", "redis://localhost:6379/15")
TASK = "fencing.test"


def _clear_shared_memory_keys() -> None:
    client = redis.Redis.from_url(REDIS_URL)
    keys = list(client.scan_iter(match="shared-memory:*"))
    if keys:
        client.delete(*keys)
    client.close()


@pytest.fixture
def redis_db() -> Iterator[str]:
    try:
        redis.Redis.from_url(REDIS_URL, socket_connect_timeout=1).ping()
    except redis.exceptions.RedisError:
        pytest.skip(f"Redis not reachable at {REDIS_URL}")
    _clear_shared_memory_keys()
    yield REDIS_URL
    _clear_shared_memory_keys()


async def _delivered(store: SharedMemoryStore, worker_id: str, **fields: Any) -> tuple[str, OrchestrationTask]:
    """Enqueue a task and deliver it to ``worker_id``: the message id and the task as the worker reads it."""
    await store.ensure_consumer_group()
    task = OrchestrationTask(name=TASK, **fields)
    await store.enqueue_task(task)
    messages = await store.read_tasks(worker_id, count=1, block_ms=1000)
    assert len(messages) == 1
    return messages[0][0], task


async def _take_over(store: SharedMemoryStore, task: OrchestrationTask, worker_id: str = "B") -> str:
    """Write the record as another worker would when it takes the task on; its new token."""
    stored = await store.load_task(task.task_id)
    assert stored is not None
    stored.lease_token = uuid4().hex
    stored.mark_running(worker_id)
    assert await store.write_if_owner(stored, task.lease_token)
    return stored.lease_token


async def _pending(store: SharedMemoryStore) -> int:
    summary = await store.redis.xpending(store.task_stream_name, store.consumer_group)
    return int(summary["pending"])


def _worker(store: SharedMemoryStore, lease_seconds: int) -> SharedMemoryWorker:
    return SharedMemoryWorker(store=store, worker_id="A", lease_timeout_seconds=lease_seconds)


def test_a_checked_write_needs_the_token_the_record_holds_and_an_unfinished_task(redis_db: str) -> None:
    async def scenario() -> None:
        store = SharedMemoryStore(redis_db)
        try:
            task = OrchestrationTask(name=TASK)
            assert await store.write_if_owner(task, None)  # no record yet: untaken
            task.lease_token = "t1"
            task.mark_running("A")
            assert await store.write_if_owner(task, None)
            assert not await store.write_if_owner(task, "other")
            task.mark_succeeded({"ok": True})
            assert await store.write_if_owner(task, "t1")
            task.mark_failed("late")
            assert not await store.write_if_owner(task, "t1")  # finished: final
            stored = await store.load_task(task.task_id)
            assert stored is not None and stored.state == TaskState.SUCCEEDED

            missing = OrchestrationTask(name=TASK, lease_token="t9")
            assert not await store.write_if_owner(missing, "t9")  # a token for a record that does not exist
        finally:
            await store.close()

    asyncio.run(scenario())


def test_a_late_result_of_a_worker_that_lost_the_task_is_dropped(redis_db: str) -> None:
    async def scenario() -> None:
        store = SharedMemoryStore(redis_db)
        try:
            message_id, task = await _delivered(store, "A")
            worker = _worker(store, lease_seconds=30)  # the lease check comes long after the handler returns
            started, release = asyncio.Event(), asyncio.Event()

            async def handler(_: OrchestrationTask) -> dict[str, Any]:
                started.set()
                await release.wait()
                return {"from": "A"}

            worker.register_handler(TASK, handler)
            run = asyncio.create_task(worker._run_task(message_id, task))
            await started.wait()
            token_b = await _take_over(store, task)
            release.set()
            await asyncio.wait_for(run, timeout=5)

            stored = await store.load_task(task.task_id)
            assert stored is not None
            assert stored.state == TaskState.RUNNING and stored.assigned_worker == "B"
            assert stored.lease_token == token_b and stored.result is None
            assert await _pending(store) == 1  # the message was not acknowledged
        finally:
            await store.close()

    asyncio.run(scenario())


def test_a_cancelled_task_is_not_overwritten_by_a_late_success(redis_db: str) -> None:
    async def scenario() -> None:
        store = SharedMemoryStore(redis_db)
        try:
            message_id, task = await _delivered(store, "A")
            worker = _worker(store, lease_seconds=30)
            started, release = asyncio.Event(), asyncio.Event()

            async def handler(_: OrchestrationTask) -> dict[str, Any]:
                started.set()
                await release.wait()
                return {"from": "A"}

            worker.register_handler(TASK, handler)
            run = asyncio.create_task(worker._run_task(message_id, task))
            await started.wait()
            cancelled = await store.load_task(task.task_id)
            assert cancelled is not None
            cancelled.state = TaskState.CANCELLED  # as the API does when it places the step elsewhere
            await store.update_task(cancelled)
            release.set()
            await asyncio.wait_for(run, timeout=5)

            stored = await store.load_task(task.task_id)
            assert stored is not None and stored.state == TaskState.CANCELLED and stored.result is None
        finally:
            await store.close()

    asyncio.run(scenario())


def test_a_worker_that_lost_the_task_schedules_no_retry_of_its_failure(redis_db: str) -> None:
    async def scenario() -> None:
        store = SharedMemoryStore(redis_db)
        try:
            message_id, task = await _delivered(store, "A", max_retries=3)
            worker = _worker(store, lease_seconds=30)
            started, release = asyncio.Event(), asyncio.Event()

            async def handler(_: OrchestrationTask) -> dict[str, Any]:
                started.set()
                await release.wait()
                raise RuntimeError("step failed on A")

            worker.register_handler(TASK, handler)
            run = asyncio.create_task(worker._run_task(message_id, task))
            await started.wait()
            await _take_over(store, task)
            release.set()
            await asyncio.wait_for(run, timeout=5)

            assert await store.redis.zcard(store.delayed_queue_name) == 0
            stored = await store.load_task(task.task_id)
            assert stored is not None and stored.state == TaskState.RUNNING and stored.assigned_worker == "B"
            assert await _pending(store) == 1
        finally:
            await store.close()

    asyncio.run(scenario())


def test_a_worker_stops_a_task_another_worker_took_over(redis_db: str) -> None:
    async def scenario() -> None:
        store = SharedMemoryStore(redis_db)
        try:
            message_id, task = await _delivered(store, "A")
            worker = _worker(store, lease_seconds=3)  # checks every second
            started, stopped = asyncio.Event(), asyncio.Event()

            async def handler(_: OrchestrationTask) -> dict[str, Any]:
                started.set()
                try:
                    await asyncio.Event().wait()  # runs until stopped
                finally:
                    stopped.set()
                return {}

            worker.register_handler(TASK, handler)
            run = asyncio.create_task(worker._run_task(message_id, task))
            await started.wait()
            token_b = await _take_over(store, task)
            await asyncio.wait_for(run, timeout=10)

            assert stopped.is_set()
            stored = await store.load_task(task.task_id)
            assert stored is not None and stored.lease_token == token_b and stored.assigned_worker == "B"
            assert await _pending(store) == 1
        finally:
            await store.close()

    asyncio.run(scenario())


def test_a_worker_stops_a_task_whose_lease_it_cannot_renew_for_a_lease_period(
    redis_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        store = SharedMemoryStore(redis_db)
        try:
            message_id, task = await _delivered(store, "A")
            worker = _worker(store, lease_seconds=2)
            started, stopped = asyncio.Event(), asyncio.Event()

            async def handler(_: OrchestrationTask) -> dict[str, Any]:
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    stopped.set()
                return {}

            async def unreachable(*_: Any, **__: Any) -> None:
                raise redis.exceptions.ConnectionError("Redis out of reach")

            worker.register_handler(TASK, handler)
            monkeypatch.setattr(store, "renew_lease", unreachable)
            run = asyncio.create_task(worker._run_task(message_id, task))
            await started.wait()
            await asyncio.wait_for(run, timeout=10)

            assert stopped.is_set()
            stored = await store.load_task(task.task_id)
            assert stored is not None and stored.state == TaskState.RUNNING  # no outcome written
            assert await _pending(store) == 1  # left for whichever worker reclaims it
        finally:
            await store.close()

    asyncio.run(scenario())


def test_a_worker_that_reclaims_its_own_stopped_task_takes_it_on_again(redis_db: str) -> None:
    async def scenario() -> None:
        store = SharedMemoryStore(redis_db)
        try:
            message_id, task = await _delivered(store, "A")
            task.lease_token = "left-by-a-stopped-attempt"
            task.mark_running("A")
            await store.update_task(task)
            worker = _worker(store, lease_seconds=30)
            worker.register_handler(TASK, lambda _: {"done": True})

            stored = await store.load_task(task.task_id)
            assert stored is not None
            await worker._run_task(message_id, stored, stored.lease_token)

            done = await store.load_task(task.task_id)
            assert done is not None and done.state == TaskState.SUCCEEDED and done.result == {"done": True}
            assert done.lease_token not in (None, "left-by-a-stopped-attempt")
            assert await _pending(store) == 0
        finally:
            await store.close()

    asyncio.run(scenario())
