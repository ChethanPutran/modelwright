"""Multi-node steps (D23 phase 5): the Placer reserves one unit on each of K nodes or none, aged gangs hold units,
the dispatcher sends one task per rank and fails or re-places the step as a whole, and the ranks meet through Redis."""

from __future__ import annotations

import asyncio
import os
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest
import redis

from backend.core.pipeline.engine import placement
from backend.core.pipeline.engine.orchestration import gang, pipeline_bridge
from backend.core.pipeline.engine.orchestration.gang import GangError, GangMember, apply_rank, rendezvous
from backend.core.pipeline.engine.orchestration.models import (
    TERMINAL_STATES,
    OrchestrationTask,
    TaskState,
    WorkerHeartbeat,
)
from backend.core.pipeline.engine.orchestration.pipeline_bridge import RemoteNodeError, SharedMemoryNodeDispatcher
from backend.core.pipeline.engine.orchestration.shared_memory import unit_stream
from backend.core.pipeline.engine.placement import (
    GANG_AGING_SECONDS,
    GPU_POOL,
    PlacementError,
    Placer,
    StepRequirements,
    UnitView,
    step_requirements,
)


def _unit(node: str, name: str = "gpu0", gpus: int = 1) -> UnitView:
    return UnitView(unit_id=f"{node}/{name}", node_id=node, pools=[GPU_POOL], gpus=gpus)


def _gang(nodes: int = 2, project: str | None = None) -> StepRequirements:
    return StepRequirements(pool=GPU_POOL, gpus=1, nodes=nodes, project_id=project)


# -- the Placer ---------------------------------------------------------------------------------------------------


def test_a_gang_takes_one_unit_on_each_of_k_nodes_or_waits() -> None:
    units = [_unit("a"), _unit("a", "gpu1"), _unit("b"), _unit("c", gpus=2)]
    decision = Placer().choose(_gang(3), units)
    assert len(decision.unit_ids) == 3 and len({u.split("/")[0] for u in decision.unit_ids}) == 3
    assert decision.unit_id == decision.unit_ids[0]

    placer = Placer()
    placer.claim("b/gpu0", "other")
    waiting = placer.choose(_gang(3), units)
    assert waiting.wait and not waiting.unit_ids and "2 of 3 nodes have a free unit" in waiting.reason


def test_a_gang_no_set_of_nodes_could_take_is_refused() -> None:
    with pytest.raises(PlacementError, match="only 2 nodes have a fitting unit"):
        Placer().choose(_gang(3), [_unit("a"), _unit("a", "gpu1"), _unit("b")])
    with pytest.raises(PlacementError, match="runs only on node agents' units"):
        Placer().choose(_gang(2), [], legacy_workers=3)


def test_a_young_gang_lets_small_steps_through_and_an_aged_one_holds_units() -> None:
    clock = [1000.0]
    placer = Placer(fair_share_hours=0, clock=lambda: clock[0])
    units = [_unit("a"), _unit("b")]
    placer.claim("b/gpu0", "busy")  # only a/gpu0 is free
    placer.enter("big", _gang(2))
    clock[0] += 1
    small = StepRequirements(pool=GPU_POOL, gpus=1)
    placer.enter("small", small)
    # The gang cannot start (b is busy), so the younger small step may use a/gpu0.
    assert placer.choose(small, units, task_id="small").unit_id == "a/gpu0"
    clock[0] += GANG_AGING_SECONDS
    held = placer.choose(small, units, task_id="small")
    assert held.wait and "go first" in held.reason
    placer.release("b/gpu0", "busy")
    assert set(placer.choose(_gang(2), units, task_id="big").unit_ids) == {"a/gpu0", "b/gpu0"}


def test_the_number_of_nodes_comes_from_the_steps_distributed_settings() -> None:
    from backend.controllers.pipeline_controller import PipelineController

    config = {"distributed_strategy": "ddp", "num_nodes": 3, "num_processes": 2}
    meta = PipelineController._compute_of({"id": "t", "config": config}, "model_training")
    assert step_requirements("model_training", meta["compute"]).nodes == 3
    single = PipelineController._compute_of({"id": "t", "config": {**config, "distributed_strategy": "none"}}, "x")
    assert single == {}
    with pytest.raises(ValueError, match="whole number"):
        step_requirements("model_training", {"compute_nodes": "many"})


# -- the ranks meet -----------------------------------------------------------------------------------------------


class FakeRedis:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.values[key] = value
        return True

    async def get(self, key: str) -> str | None:
        return self.values.get(key)

    async def delete(self, *keys: str) -> int:
        return sum(self.values.pop(key, None) is not None for key in keys)


def test_rank_zero_publishes_its_address_and_the_others_use_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(gang.ADDRESS_ENV, "10.0.0.7")
    monkeypatch.setattr(gang, "POLL_SECONDS", 0.01)
    redis = FakeRedis()

    async def meet() -> list[tuple[str, int]]:
        later = asyncio.create_task(rendezvous(redis, GangMember("g1", 1, 2), "redis://r:6379/0"))
        await asyncio.sleep(0.03)
        first = await rendezvous(redis, GangMember("g1", 0, 2), "redis://r:6379/0")
        return [first, await later]

    (addr0, port0), (addr1, port1) = asyncio.run(meet())
    assert addr0 == addr1 == "10.0.0.7" and port0 == port1 > 0
    with pytest.raises(GangError, match="did not hear from rank 0"):
        asyncio.run(rendezvous(FakeRedis(), GangMember("g2", 1, 2), "redis://r/0", timeout=0.02))


def test_the_node_address_defaults_to_the_route_towards_redis(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(gang.ADDRESS_ENV, raising=False)
    assert gang.node_address("redis://127.0.0.1:6379/0") == "127.0.0.1"


def test_a_rank_on_another_machine_refuses_a_loopback_address_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rank 0 reaches Redis through an SSH tunnel, so the address it finds for itself is 127.0.0.1 (ISS-0719)."""
    monkeypatch.delenv(gang.ADDRESS_ENV, raising=False)
    redis, tunnel = FakeRedis(), "redis://127.0.0.1:16379/0"
    monkeypatch.setattr(gang.socket, "gethostname", lambda: "lab-1")
    first = asyncio.run(rendezvous(redis, GangMember("g", 0, 2), tunnel))
    assert asyncio.run(rendezvous(redis, GangMember("g", 1, 2), tunnel)) == first  # two ranks of one machine can meet
    monkeypatch.setattr(gang.socket, "gethostname", lambda: "lab-2")
    with pytest.raises(GangError, match="set MW_NODE_ADDRESS on lab-1"):
        asyncio.run(rendezvous(redis, GangMember("g", 1, 2), tunnel))


def test_a_rank_fills_its_place_into_the_step_settings() -> None:
    config = SimpleNamespace(num_nodes=1, node_rank=0, master_addr="127.0.0.1", master_port=29500, lr=0.1)
    job = SimpleNamespace(config=config, metadata={"node_config": {"num_nodes": 2}})
    apply_rank(job, GangMember("g", 1, 2), "10.0.0.7", 41000)
    assert (config.num_nodes, config.node_rank, config.master_addr, config.master_port) == (2, 1, "10.0.0.7", 41000)
    assert job.metadata["node_config"]["node_rank"] == 1
    as_dict = SimpleNamespace(config={"num_nodes": 1}, metadata={})
    apply_rank(as_dict, GangMember("g", 0, 3), "h", 1)
    assert as_dict.config == {"num_nodes": 3, "node_rank": 0, "master_addr": "h", "master_port": 1}


def test_a_worker_meets_its_gang_before_running_the_step(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(gang.ADDRESS_ENV, "10.0.0.9")
    seen: dict[str, Any] = {}

    class Handler:
        async def execute(self, job: Any) -> dict[str, Any]:
            seen.update(job.config)
            return {"ok": True}

    job = SimpleNamespace(job_id=uuid4(), config={}, metadata={})
    monkeypatch.setattr(pipeline_bridge, "deserialize_job", lambda payload: job)
    monkeypatch.setattr(pipeline_bridge, "serialize_job", lambda job: {})
    store = SimpleNamespace(redis=FakeRedis(), redis_url="redis://r:6379/0")
    run = pipeline_bridge.make_node_task_handler({"model_training": Handler()}, store_of=lambda: store)
    task = OrchestrationTask(
        name="node", payload={"node_type": "model_training", "job": {}, "gang": GangMember("g", 0, 2).payload()}
    )
    assert asyncio.run(run(task))["result"] == {"ok": True}
    assert seen["node_rank"] == 0 and seen["num_nodes"] == 2 and seen["master_addr"] == "10.0.0.9"


# -- the dispatcher -----------------------------------------------------------------------------------------------


def _beat(node: str, name: str = "gpu0", age: float = 0) -> WorkerHeartbeat:
    unit = f"{node}/{name}"
    return WorkerHeartbeat(
        worker_id=unit,
        machine_id=node,
        last_seen=datetime.now(UTC) - timedelta(seconds=age),
        metadata={"unit_id": unit, "pools": ["gpu"], "pinned_gpus": [0]},
    )


class FakeStore:
    """Tasks finish as the test says: ``outcomes`` by stream (succeeded unless listed; ``hang`` never ends)."""

    def __init__(self, heartbeats: list[WorkerHeartbeat]) -> None:
        self.heartbeats = heartbeats
        self.redis = FakeRedis()
        self.enqueued: list[tuple[str, OrchestrationTask]] = []
        self.tasks: dict[UUID, OrchestrationTask] = {}
        self.outcomes: dict[str, str] = {}

    async def list_worker_heartbeats(self) -> list[WorkerHeartbeat]:
        return self.heartbeats

    async def enqueue_task(self, task: OrchestrationTask, stream: str | None = None) -> str:
        target = stream or "shared"
        self.enqueued.append((target, task))
        outcome = self.outcomes.get(target, "ok")
        if outcome == "ok":
            rank = task.payload["gang"]["rank"]
            task.mark_succeeded({"result": {"rank": rank}, "job": None})
        elif outcome == "fail":
            task.state = TaskState.FAILED
            task.error = "CUDA out of memory"
        elif outcome == "rank-lost":  # its worker died and the worker that reclaimed it gave it up (ISS-0712)
            task.state = TaskState.FAILED
            task.error = f"{gang.RANK_LOST_ERROR}: it is not resumed alone"
            self.outcomes = {}  # once: the next placement runs normally
        self.tasks[task.task_id] = task
        return "1-0"

    async def load_task(self, task_id: UUID) -> OrchestrationTask | None:
        return self.tasks.get(task_id)

    async def cancel_task(self, task_id: Any) -> OrchestrationTask | None:
        task = await self.load_task(task_id)
        if task is not None and task.state not in TERMINAL_STATES:
            task.mark_cancelled()
        return task


def _dispatcher(store: FakeStore, monkeypatch: pytest.MonkeyPatch) -> SharedMemoryNodeDispatcher:
    dispatcher = SharedMemoryNodeDispatcher(poll_interval_seconds=0.01, run_coordinator=False, forward_progress=False)
    dispatcher.store = store  # type: ignore[assignment]

    async def no_plans() -> list[Any]:
        return []

    monkeypatch.setattr(dispatcher, "_stored_plans", no_plans)
    monkeypatch.setattr(pipeline_bridge, "PLACEMENT_RETRY_SECONDS", 0.01)
    monkeypatch.setattr(pipeline_bridge, "serialize_job", lambda job: {})
    monkeypatch.setattr(placement, "_placer", Placer(idle_gpu_takes_cpu=False))
    return dispatcher


def _job(nodes: int = 2) -> Any:
    return SimpleNamespace(job_id=uuid4(), execution_id=None, metadata={"compute": {"compute_nodes": nodes}})


def test_a_gang_runs_one_task_per_node_and_returns_rank_zeros_result(monkeypatch: pytest.MonkeyPatch) -> None:
    store = FakeStore([_beat("a"), _beat("b"), _beat("c")])
    dispatcher = _dispatcher(store, monkeypatch)
    job = _job(2)
    assert asyncio.run(dispatcher.dispatch("model_training", job)) == {"rank": 0}
    ranks = [(stream, task.payload["gang"]["rank"]) for stream, task in store.enqueued]
    assert [rank for _, rank in ranks] == [0, 1] and len({stream for stream, _ in ranks}) == 2
    assert job.metadata["placed_units"][0] == job.metadata["placed_unit"]
    assert placement.get_placer().claims == {} and not placement.get_placer().tickets
    assert not store.redis.values  # the gang's rendezvous key is removed


def test_one_failed_rank_fails_the_step_and_stops_the_others(monkeypatch: pytest.MonkeyPatch) -> None:
    store = FakeStore([_beat("a"), _beat("b")])
    dispatcher = _dispatcher(store, monkeypatch)
    store.outcomes = {unit_stream("a/gpu0"): "hang", unit_stream("b/gpu0"): "fail"}
    with pytest.raises(RemoteNodeError, match=r"failed on rank 1 of 2 \(b/gpu0\): CUDA out of memory"):
        asyncio.run(dispatcher.dispatch("model_training", _job(2)))
    hanging = next(task for stream, task in store.enqueued if stream == unit_stream("a/gpu0"))
    assert store.tasks[hanging.task_id].state == TaskState.CANCELLED
    assert placement.get_placer().claims == {}


def test_a_lost_unit_places_the_whole_gang_again(monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = _beat("a"), _beat("b")
    store = FakeStore([a, b])
    dispatcher = _dispatcher(store, monkeypatch)
    store.outcomes = {unit_stream("a/gpu0"): "hang", unit_stream("b/gpu0"): "hang"}

    async def scenario() -> Any:
        running = asyncio.create_task(dispatcher.dispatch("model_training", _job(2)))
        await asyncio.sleep(0.05)
        b.last_seen = datetime.now(UTC) - timedelta(hours=1)  # node b dies; node c comes up
        store.heartbeats.append(_beat("c"))
        store.outcomes = {}
        return await asyncio.wait_for(running, 5)

    assert asyncio.run(scenario()) == {"rank": 0}
    first_round = [task for _, task in store.enqueued[:2]]
    assert all(store.tasks[t.task_id].state == TaskState.CANCELLED for t in first_round)
    assert {stream for stream, _ in store.enqueued[2:]} == {unit_stream("a/gpu0"), unit_stream("c/gpu0")}


def test_a_gang_placed_again_resumes_every_rank_from_the_same_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """ISS-0717: the dispatcher plans the resume once, so the ranks cannot disagree."""
    (tmp_path / "checkpoints" / "checkpoint-7").mkdir(parents=True)
    store = FakeStore([_beat("a"), _beat("b")])
    dispatcher = _dispatcher(store, monkeypatch)
    sent = {"kind": "node_proxy", "data": {"config": {"output_model_path": str(tmp_path), "resume_from": ""}}}
    monkeypatch.setattr(pipeline_bridge, "serialize_job", lambda job: sent)
    store.outcomes = {unit_stream("a/gpu0"): "hang", unit_stream("b/gpu0"): "rank-lost"}

    asyncio.run(asyncio.wait_for(dispatcher.dispatch("model_training", _job(2)), 5))
    resumed = [task.payload["job"]["data"]["config"]["resume_from"] for _, task in store.enqueued]
    assert resumed == ["", "", str(tmp_path), str(tmp_path)]


def test_a_rank_whose_worker_was_lost_places_the_whole_gang_again(monkeypatch: pytest.MonkeyPatch) -> None:
    store = FakeStore([_beat("a"), _beat("b")])
    dispatcher = _dispatcher(store, monkeypatch)
    store.outcomes = {unit_stream("a/gpu0"): "hang", unit_stream("b/gpu0"): "rank-lost"}

    assert asyncio.run(asyncio.wait_for(dispatcher.dispatch("model_training", _job(2)), 5)) == {"rank": 0}
    first_round = [task for _, task in store.enqueued[:2]]
    assert len(store.enqueued) == 4
    assert store.tasks[first_round[0].task_id].state == TaskState.CANCELLED  # rank 0 was stopped, not left waiting


# -- end to end on a real Redis: two workers on two nodes run one DDP step together ----------------------------

REDIS_URL = os.environ.get("REDIS_TEST_URL", "redis://localhost:6379/15")


def _allreduce(value: int, hooks: Any) -> dict[str, Any]:
    """A rank's part of the step: add every rank's value (spawned by distributed.launch; module level to pickle)."""
    import torch
    import torch.distributed as dist

    from backend.core.engines.ml.training import distributed

    ctx = distributed.current()
    assert ctx is not None
    total = torch.tensor([value])
    dist.all_reduce(total)
    return {"sum": int(total.item()), "world_size": ctx.world_size}


class AllReduceHandler:
    async def execute(self, job: Any) -> dict[str, Any]:
        from backend.core.engines.ml.runtime.hooks import RunHooks
        from backend.core.engines.ml.training import distributed
        from backend.core.engines.ml.training.options import DistributedConfig

        c = job.config
        cfg = DistributedConfig(
            distributed_strategy="ddp",
            num_processes=1,
            num_nodes=c["num_nodes"],
            node_rank=c["node_rank"],
            master_addr=c["master_addr"],
            master_port=c["master_port"],
            distributed_backend="gloo",
        )
        return distributed.launch(_allreduce, c["node_rank"] + 1, cfg, RunHooks())


def test_two_nodes_run_one_ddp_step_together(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    from backend.core.pipeline.step_resources import get_step_resource_store, reset_step_resource_store
    from backend.core.platform.config import settings

    # Both ranks run in this one process, each in its own event loop; a store the metering wrapper migrates on first
    # use would have its asyncio lock woken from the other loop. A worker is one process in real use, so migrate the
    # store here first.
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    asyncio.run(get_step_resource_store().ready())
    client = redis.Redis.from_url(REDIS_URL, socket_connect_timeout=1)
    try:
        client.ping()
    except redis.RedisError:
        pytest.skip(f"Redis not reachable at {REDIS_URL}")
    for key in client.scan_iter(match="shared-memory:*"):
        client.delete(key)
    monkeypatch.setenv(gang.ADDRESS_ENV, "127.0.0.1")
    monkeypatch.setattr(placement, "_placer", Placer(idle_gpu_takes_cpu=False))
    monkeypatch.setattr(pipeline_bridge, "PLACEMENT_RETRY_SECONDS", 0.05)
    from backend.core.pipeline.engine.executor import NodeJobProxy
    from backend.core.pipeline.engine.orchestration.shared_memory import SharedMemoryStore
    from backend.core.pipeline.engine.orchestration.worker import SharedMemoryWorker

    async def scenario() -> Any:
        workers = []
        for node in ("node-a", "node-b"):
            unit = f"{node}/gpu0"
            worker = SharedMemoryWorker(
                store=SharedMemoryStore(REDIS_URL),
                worker_id=unit,
                machine_id=node,
                unit_id=unit,
                pools=["gpu"],
                gpus=[],
                heartbeat_interval_seconds=1,
            )
            run = pipeline_bridge.make_node_task_handler(
                {"model_training": AllReduceHandler()}, node, unit, unit, lambda w=worker: w.store
            )
            worker.register_handler(pipeline_bridge.NODE_TASK_NAME, run)
            workers.append((worker, asyncio.create_task(worker.start())))
        dispatcher = SharedMemoryNodeDispatcher(
            poll_interval_seconds=0.05, run_coordinator=False, forward_progress=False
        )
        dispatcher.store = SharedMemoryStore(REDIS_URL)

        async def no_plans() -> list[Any]:
            return []

        dispatcher._stored_plans = no_plans  # type: ignore[method-assign]
        job = NodeJobProxy(
            job_id=uuid4(),
            execution_id=uuid4(),
            pipeline_id=uuid4(),
            node_id="train",
            config={},
            metadata={"compute": {"compute_nodes": 2}},
        )
        try:
            for _ in range(100):  # both workers have reported
                if len(await dispatcher.store.list_worker_heartbeats()) >= 2:
                    break
                await asyncio.sleep(0.05)
            return await asyncio.wait_for(dispatcher.dispatch("model_training", job), 120), job
        finally:
            for worker, running in workers:
                await worker.stop()
                await asyncio.wait_for(running, 30)
            await dispatcher.store.close()

    result, job = asyncio.run(scenario())
    assert result == {"sum": 3, "world_size": 2}  # rank 0 (1) + rank 1 (2), added over gloo between the two workers
    assert {u.split("/")[0] for u in job.metadata["placed_units"]} == {"node-a", "node-b"}
    for key in client.scan_iter(match="shared-memory:*"):
        client.delete(key)
    client.close()
    asyncio.run(reset_step_resource_store())
