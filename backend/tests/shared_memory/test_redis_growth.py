"""Redis does not grow with every step (ISS-0718): finished records expire, acknowledged messages are removed and the
event stream is capped. A message whose record is gone is dropped, not run. Uses a real Redis."""

from __future__ import annotations

import asyncio

import pytest

from backend.core.pipeline.engine.orchestration import shared_memory
from backend.core.pipeline.engine.orchestration.models import OrchestrationTask, TaskState
from backend.core.pipeline.engine.orchestration.shared_memory import SharedMemoryStore
from backend.core.pipeline.engine.orchestration.worker import SharedMemoryWorker

from .test_task_fencing import TASK, _delivered, redis_db  # noqa: F401  (fixture)


def _worker(store: SharedMemoryStore, ran: list[str]) -> SharedMemoryWorker:
    worker = SharedMemoryWorker(store=store, worker_id="A")
    worker.register_handler(TASK, lambda task: ran.append(str(task.task_id)) or {})
    return worker


def test_a_finished_step_leaves_no_message_and_a_record_that_expires(redis_db: str) -> None:
    async def check() -> None:
        store = SharedMemoryStore(redis_db)
        await store.ensure_consumer_group()
        task = OrchestrationTask(name=TASK)
        await store.enqueue_task(task)
        key = f"{store.task_record_prefix}{task.task_id}"
        assert await store.redis.ttl(key) == -1  # waiting work never expires
        messages = await store.read_tasks("A", count=1, block_ms=1000)
        await _worker(store, [])._process_messages(messages)

        assert await store.redis.xlen(store.task_stream_name) == 0
        assert 0 < await store.redis.ttl(key) <= shared_memory.FINISHED_TASK_RETENTION.total_seconds()
        await store.redis.aclose()

    asyncio.run(check())


def test_a_cancelled_record_expires(redis_db: str) -> None:
    async def check() -> None:
        store = SharedMemoryStore(redis_db)
        task = OrchestrationTask(name=TASK)
        await store.store_task(task)
        await store.cancel_task(task.task_id)
        assert await store.redis.ttl(f"{store.task_record_prefix}{task.task_id}") > 0
        await store.redis.aclose()

    asyncio.run(check())


def test_a_message_whose_record_expired_is_not_run_again(redis_db: str) -> None:
    async def check() -> None:
        store = SharedMemoryStore(redis_db)
        message_id, task = await _delivered(store, "A")
        await store.redis.delete(f"{store.task_record_prefix}{task.task_id}")
        ran: list[str] = []
        await _worker(store, ran)._process_messages([(message_id, {"task": task.model_dump_json()})])

        assert ran == [] and await store.redis.xlen(store.task_stream_name) == 0
        await store.redis.aclose()

    asyncio.run(check())


def test_the_event_stream_is_capped(redis_db: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shared_memory, "EVENT_STREAM_LENGTH", 10)

    async def check() -> None:
        store = SharedMemoryStore(redis_db)
        for _ in range(500):
            await store.enqueue_task(OrchestrationTask(name=TASK, state=TaskState.QUEUED))
        assert await store.redis.xlen(store.event_stream_name) < 500
        await store.redis.aclose()

    asyncio.run(check())
