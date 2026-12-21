"""Compute nodes, their unit plans, the plan store and its delivery through Redis (D23 phase 1b)."""

from __future__ import annotations

import asyncio
import fnmatch
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.core.pipeline.compute.node_store import NodeNotFoundError, NodeStore
from backend.core.pipeline.compute.nodes import (
    ComputeUnit,
    GpuInfo,
    Node,
    PlanError,
    auto_layout,
    parse_gpus,
    parse_pools,
    validate_plan,
)
from backend.core.pipeline.compute.plan import AgentHeartbeat, PlanChannel, PlanFormatError, PlanPublisher, UnitReport


class FakeRedis:
    """The few async calls the plan channel makes (get, set with expiry, delete)."""

    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.expiry: dict[str, int | None] = {}
        self.hashes: dict[str, dict[str, str]] = {}

    async def get(self, name: str) -> str | None:
        return self.values.get(name)

    async def set(self, name: str, value: str, ex: int | None = None) -> bool:
        self.values[name] = value
        self.expiry[name] = ex
        return True

    async def delete(self, *names: str) -> int:
        return sum(self.values.pop(name, None) is not None for name in names)

    async def hset(self, name: str, key: str, value: str) -> int:
        self.hashes.setdefault(name, {})[key] = value
        return 1

    async def hgetall(self, name: str) -> dict[str, str]:
        return dict(self.hashes.get(name, {}))

    async def hdel(self, name: str, *keys: str) -> int:
        found = self.hashes.get(name, {})
        return sum(found.pop(key, None) is not None for key in keys)

    async def scan_iter(self, match: str) -> AsyncIterator[str]:
        for key in list(self.values):
            if fnmatch.fnmatch(key, match):
                yield key


def _node(gpus: int = 2, sharing: bool = False) -> Node:
    return Node(id="lab-box-1", gpus=[GpuInfo(index=i, name="A100") for i in range(gpus)], allow_gpu_sharing=sharing)


def test_dedicated_units_on_their_own_gpus_are_a_valid_plan() -> None:
    node = _node()
    units = [ComputeUnit.make(node.id, "w0", gpus=[0]), ComputeUnit.make(node.id, "w1", gpus=[1])]

    validate_plan(node, units)

    assert units[0].id == "lab-box-1/w0" and units[0].default_pools() == ["gpu"]


def test_overlapping_gpus_unknown_indices_and_repeats_are_all_reported() -> None:
    node = _node()
    units = [
        ComputeUnit.make(node.id, "w0", gpus=[0]),
        ComputeUnit.make(node.id, "w1", gpus=[0, 1]),
        ComputeUnit.make(node.id, "w2", gpus=[5]),
        ComputeUnit.make(node.id, "w2"),
    ]

    with pytest.raises(PlanError) as raised:
        validate_plan(node, units)

    problems = "\n".join(raised.value.problems)
    assert "GPU 0 is used by w0, w1; turn on GPU sharing" in problems
    assert "w2 uses GPU 5, which lab-box-1 does not have" in problems
    assert "unit w2 is listed twice" in problems


def test_shared_gpus_need_the_switch_and_fractions_of_at_most_one() -> None:
    node = _node(sharing=True)
    halves = [
        ComputeUnit.make(node.id, "a", gpus=[0], gpu_memory_fraction=0.5),
        ComputeUnit.make(node.id, "b", gpus=[0], gpu_memory_fraction=0.5),
    ]
    validate_plan(node, halves)

    too_much = [*halves, ComputeUnit.make(node.id, "c", gpus=[0], gpu_memory_fraction=0.25)]
    with pytest.raises(PlanError, match=r"summing to 1\.25"):
        validate_plan(node, too_much)
    # A stopped unit does not count against the GPU.
    validate_plan(node, [*halves, ComputeUnit.make(node.id, "c", gpus=[0], desired="stopped")])


def test_a_unit_of_another_node_or_a_bad_field_is_refused() -> None:
    with pytest.raises(PlanError, match="belongs to node other"):
        validate_plan(_node(), [ComputeUnit.make("other", "w0")])
    with pytest.raises(ValidationError):
        ComputeUnit.make("lab-box-1", "w0", pools=["gpu", "quantum"])
    with pytest.raises(ValidationError):
        ComputeUnit.make("lab-box-1", "w0", gpu_memory_fraction=1.5)
    with pytest.raises(ValidationError):
        ComputeUnit.make("lab-box-1", "bad name; rm -rf /")
    with pytest.raises(ValidationError):
        Node(id="../etc")


def test_a_node_whose_gpus_are_not_known_yet_skips_the_index_check() -> None:
    validate_plan(Node(id="new-box"), [ComputeUnit.make("new-box", "w0", gpus=[3])])


def test_auto_layout_is_one_unit_per_gpu_plus_a_cpu_unit_and_never_overlaps() -> None:
    node = _node(gpus=2)

    units = auto_layout(node)

    assert [(u.name, u.gpus, u.pools) for u in units] == [
        ("gpu0", [0], ["gpu"]),
        ("gpu1", [1], ["gpu"]),
        ("cpu0", [], ["cpu"]),
    ]
    validate_plan(node, units)
    assert [(u.name, u.pools) for u in auto_layout(Node(id="cpu-box"), cpu_units=0)] == [("cpu0", ["cpu"])]


def test_gpu_and_pool_flags_parse() -> None:
    assert parse_gpus("0, 1,1") == [0, 1]
    assert parse_gpus("none") == [] and parse_gpus("") == []
    assert parse_pools("GPU,cpu,gpu") == ["gpu", "cpu"]
    with pytest.raises(ValueError, match="negative"):
        parse_gpus("-1")
    with pytest.raises(ValueError, match="unknown pool"):
        parse_pools("tpu")


@pytest.fixture
def store(tmp_path: Path) -> NodeStore:
    return NodeStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")


def test_a_new_node_gets_the_auto_layout_and_each_plan_change_bumps_the_version(store: NodeStore) -> None:
    async def scenario() -> None:
        node = _node()
        _, units, version = await store.save_node(node)
        assert version == 1 and [u.name for u in units] == ["gpu0", "gpu1", "cpu0"]

        # Updating the node without units keeps its plan and version.
        _, kept, version = await store.save_node(node.model_copy(update={"name": "Lab box"}))
        assert version == 1 and kept == units

        shared = [ComputeUnit.make(node.id, "both", gpus=[0, 1], cpu_cores=8, rate=2.5)]
        _, _, version = await store.set_units(node.id, shared)
        assert version == 2
        found = await store.get(node.id)
        assert found is not None and found[0].name == "Lab box" and found[1] == shared and found[2] == 2

        with pytest.raises(PlanError):
            await store.set_units(node.id, [*shared, ComputeUnit.make(node.id, "w9", gpus=[1])])
        found = await store.get(node.id)
        assert found is not None and found[1] == shared and found[2] == 2  # the refused plan changed nothing

        assert [n.id for n in await store.nodes()] == [node.id]
        assert await store.delete(node.id) is True and await store.get(node.id) is None
        with pytest.raises(NodeNotFoundError):
            await store.set_units(node.id, shared)
        await store.close()

    asyncio.run(scenario())


def test_published_plans_reach_the_agent_with_their_version(store: NodeStore) -> None:
    async def scenario() -> None:
        redis = FakeRedis()
        channel = PlanChannel(redis)
        publisher = PlanPublisher(store, channel)
        node = _node()

        first = await publisher.save_node(node)
        assert (await channel.read(node.id)) == first and first.version == 1

        second = await publisher.set_units(node.id, [ComputeUnit.make(node.id, "w0", gpus=[0, 1])])
        read = await channel.read(node.id)
        assert read is not None and read.version == 2 and [u.name for u in read.units] == ["w0"]

        await channel.ack(node.id, second.version)
        assert await channel.applied(node.id) == 2
        beat = AgentHeartbeat(
            node_id=node.id, applied_version=2, units=[UnitReport(unit_id="lab-box-1/w0", state="running")]
        )
        await channel.beat(beat)
        heard = await channel.agent(node.id)
        assert heard is not None and heard.units[0].state == "running"
        assert redis.expiry["compute:agent:lab-box-1"] == 60

        redis.values.clear()
        assert (await publisher.republish(node.id)) is not None and await channel.read(node.id) is not None

        assert await publisher.remove(node.id) is True and await channel.read(node.id) is None
        redis.values["compute:plan:broken"] = "{not json"
        with pytest.raises(PlanFormatError):
            await channel.read("broken")
        await store.close()

    asyncio.run(scenario())
