"""Live co-editing rooms shared by two API processes through Redis pub/sub (ISS-0121, shared_memory mode)."""

from __future__ import annotations

import asyncio
import copy
import os
from pathlib import Path
from typing import Any

import pytest
import redis

from backend.core.engines.model_studio.live import VERSION_KEY, LiveHub, RedisBus
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.store import ModelGraphStore
from backend.core.engines.model_studio.templates import get_template
from backend.core.features.workspace.people import initials

REDIS_URL = os.environ.get("REDIS_TEST_URL", "redis://localhost:6379/15")


@pytest.fixture
def redis_url() -> str:
    try:
        redis.Redis.from_url(REDIS_URL, socket_connect_timeout=1).ping()
    except redis.exceptions.RedisError:
        pytest.skip(f"Redis not reachable at {REDIS_URL}")
    return REDIS_URL


async def _no_slots(graph_id: str, project_id: str) -> dict[str, int]:
    return {}


async def _wait(frames: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    for _ in range(100):
        found = next((f for f in frames if f["type"] == kind), None)
        if found is not None:
            return found
        await asyncio.sleep(0.05)
    raise AssertionError(f"no {kind} frame in {[f['type'] for f in frames]}")


def test_two_processes_share_presence_and_edits(tmp_path: Path, redis_url: str) -> None:
    store = ModelGraphStore(tmp_path / "graphs")  # the processes share the volume, as in Compose
    template = get_template("mlp_regressor")
    assert template is not None
    graph_id = store.create(ModelPackage.model_validate(copy.deepcopy(template["package"])))["id"]

    async def scenario() -> None:
        one = LiveHub(store, _no_slots, initials, RedisBus(redis_url))
        two = LiveHub(store, _no_slots, initials, RedisBus(redis_url))
        seen_one: list[dict[str, Any]] = []
        seen_two: list[dict[str, Any]] = []

        async def to_one(frame: dict[str, Any]) -> None:
            seen_one.append(frame)

        async def to_two(frame: dict[str, Any]) -> None:
            seen_two.append(frame)

        try:
            asha = await one.join(graph_id, "default", {"id": "u_asha", "name": "Asha"}, to_one)
            await two.join(graph_id, "default", {"id": "u_ravi", "name": "Ravi"}, to_two)
            for _ in range(100):  # presence crosses the processes both ways (hello and presence messages)
                if len(one.rooms[graph_id].participants) == 2 and len(two.rooms[graph_id].participants) == 2:
                    break
                await asyncio.sleep(0.05)
            assert len(one.rooms[graph_id].participants) == 2 and len(two.rooms[graph_id].participants) == 2

            base = two.rooms[graph_id].version
            ops = [{"op": "set_param", "node": "head", "param": "out_features", "value": 5}]
            await one.handle(asha, {"type": "ops", "base_version": base, "client_op_id": "a1", "ops": ops})
            applied = await _wait(seen_two, "ops")
            assert applied["version"] == base + 1 and applied["author"]["id"] == "u_asha"
            node = next(n for n in two.rooms[graph_id].package["definitions"]["Model"]["nodes"] if n["id"] == "head")
            assert node["params"]["out_features"] == 5
        finally:
            await one.close()
            await two.close()

    try:
        asyncio.run(scenario())
    finally:
        redis.Redis.from_url(redis_url).delete(VERSION_KEY + graph_id)
