"""Whether a worker is alive is judged by Redis's clock alone (ISS-0711): a wrong clock on the worker's machine or on the
reader's changes nothing. Heartbeats of workers that stopped long ago are dropped (ISS-0707). Uses a real Redis, like test_task_fencing.py."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta, tzinfo

import pytest
import redis

from backend.core.pipeline.engine.orchestration import shared_memory
from backend.core.pipeline.engine.orchestration.models import WorkerHeartbeat
from backend.core.pipeline.engine.orchestration.shared_memory import SharedMemoryStore
from backend.core.pipeline.engine.placement import units_from_heartbeats

from .test_task_fencing import redis_db  # noqa: F401  (fixture)

WRONG_CLOCKS = [timedelta(hours=-1), timedelta(0), timedelta(hours=1)]


def _shift_the_clock(monkeypatch: pytest.MonkeyPatch, by: timedelta) -> None:
    class Shifted(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> datetime:
            return datetime.now(tz) + by

    monkeypatch.setattr(shared_memory, "datetime", Shifted)


@pytest.mark.parametrize("worker_clock", WRONG_CLOCKS)
@pytest.mark.parametrize("reader_clock", WRONG_CLOCKS)
def test_a_wrong_clock_does_not_change_whether_a_worker_is_alive(
    redis_db: str, monkeypatch: pytest.MonkeyPatch, worker_clock: timedelta, reader_clock: timedelta
) -> None:
    async def check() -> None:
        store = SharedMemoryStore(redis_db)
        beat = WorkerHeartbeat(
            worker_id="w",
            machine_id="box",
            last_seen=datetime.now(UTC) + worker_clock,
            metadata={"unit_id": "box/gpu0"},
        )
        await store.write_heartbeat(beat)
        _shift_the_clock(monkeypatch, reader_clock)
        reader_now = datetime.now(UTC) + reader_clock

        beats = await store.list_worker_heartbeats()
        units, _ = units_from_heartbeats(beats, now=reader_now.timestamp())
        assert units[0].online and abs(beats[0].last_seen - reader_now) < timedelta(seconds=5)
        assert await store.stale_worker_ids(30) == []
        await store.redis.aclose()

    asyncio.run(check())


@pytest.mark.parametrize("reader_clock", WRONG_CLOCKS)
def test_a_silent_worker_is_lost_whatever_the_readers_clock_says(
    redis_db: str, monkeypatch: pytest.MonkeyPatch, reader_clock: timedelta
) -> None:
    async def check() -> None:
        store = SharedMemoryStore(redis_db)
        with redis.Redis.from_url(redis_db) as client:
            seconds, _ = client.time()
            old = WorkerHeartbeat(worker_id="w", machine_id="box", last_seen=datetime.fromtimestamp(seconds - 120, UTC))
            client.hset("shared-memory:worker-heartbeats", "w", old.model_dump_json())
        _shift_the_clock(monkeypatch, reader_clock)
        assert await store.stale_worker_ids(60) == ["w"]
        await store.redis.aclose()

    asyncio.run(check())


def test_old_heartbeats_are_dropped_but_every_machine_keeps_its_newest(redis_db: str) -> None:
    async def check() -> None:
        store = SharedMemoryStore(redis_db)
        for machine, worker, hours in [
            ("a", "a1", 50),
            ("a", "a2", 0),
            ("a", "a3", 2),
            ("b", "b1", 90),
            ("b", "b2", 70),
        ]:
            seen = datetime.now(UTC) - timedelta(hours=hours)
            beat = WorkerHeartbeat(worker_id=worker, machine_id=machine, last_seen=seen)
            await store.redis.hset("shared-memory:worker-heartbeats", worker, beat.model_dump_json())
        assert sorted(await store.drop_old_heartbeats()) == ["a1", "b1"]
        assert sorted(b.worker_id for b in await store.list_worker_heartbeats()) == ["a2", "a3", "b2"]
        await store.redis.aclose()

    asyncio.run(check())
