"""Placing steps on compute units (D23 phase 2a, 2b): requirements, matching, waiting, refusal, unit streams."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest
import redis

from backend.core.pipeline.compute.nodes import ComputeUnit, Node
from backend.core.pipeline.engine import placement
from backend.core.pipeline.engine.orchestration import pipeline_bridge
from backend.core.pipeline.engine.orchestration.models import (
    TERMINAL_STATES,
    OrchestrationTask,
    TaskState,
    WorkerHeartbeat,
)
from backend.core.pipeline.engine.orchestration.pipeline_bridge import RemoteNodeError, SharedMemoryNodeDispatcher
from backend.core.pipeline.engine.orchestration.shared_memory import SharedMemoryStore, unit_stream
from backend.core.pipeline.engine.placement import (
    PlacementError,
    Placer,
    StepRequirements,
    UnitView,
    compute_settings,
    step_requirements,
    units_from_heartbeats,
    units_from_plans,
)


def _unit(unit_id: str, pools: list[str], gpus: int = 0, **extra: Any) -> UnitView:
    return UnitView(unit_id=unit_id, node_id=unit_id.split("/")[0], pools=pools, gpus=gpus, **extra)


GPU0, GPU1, CPU0 = _unit("box/gpu0", ["gpu"], 1), _unit("box/gpu1", ["gpu"], 1), _unit("box/cpu0", ["cpu"])


def test_requirements_come_from_the_job_type_and_the_steps_settings() -> None:
    assert step_requirements("model_training") == StepRequirements(pool="gpu")
    assert step_requirements("data_processing").pool == "cpu"
    assert step_requirements("model_deployment").pool == "deploy"
    named = step_requirements("model_training", {"compute_pool": "cpu", "compute_node": "box"})
    assert named.pool == "cpu" and named.pool_named and named.require_node == "box"
    assert step_requirements("data_processing", {"compute_gpus": "2"}).pool == "gpu"
    assert step_requirements("custom", None, {"gpu": 1, "memory_gb": 8}).gpus == 1  # the Ray alias
    with pytest.raises(ValueError, match="compute_pool"):
        step_requirements("custom", {"compute_pool": "tpu"})
    with pytest.raises(ValueError, match="whole number"):
        step_requirements("custom", {"compute_gpus": "two"})
    assert compute_settings({"compute_pool": "auto", "compute_gpus": None, "compute_node": " box ", "x": 1}) == {
        "compute_node": "box"
    }


def test_a_gpu_step_never_goes_to_a_cpu_unit_and_waits_while_gpu_units_are_busy() -> None:
    placer = Placer(idle_gpu_takes_cpu=True)
    gpu_step = step_requirements("model_training")

    first = placer.choose(gpu_step, [GPU0, GPU1, CPU0])
    assert first.unit_id == "box/gpu0"
    placer.claim("box/gpu0", "t1")
    assert placer.choose(gpu_step, [GPU0, GPU1, CPU0]).unit_id == "box/gpu1"
    placer.claim("box/gpu1", "t2")

    waiting = placer.choose(gpu_step, [GPU0, GPU1, CPU0])
    assert waiting.wait and "2 matching busy" in waiting.reason
    placer.release("box/gpu0", "t1")
    assert placer.choose(gpu_step, [GPU0, GPU1, CPU0]).unit_id == "box/gpu0"


def test_an_idle_gpu_unit_takes_cpu_work_only_with_the_switch_on_and_no_gpu_step_waiting() -> None:
    cpu_step = step_requirements("data_processing")
    busy_cpu = _unit("box/cpu0", ["cpu"], busy=True)

    assert Placer(idle_gpu_takes_cpu=True).choose(cpu_step, [GPU0, CPU0]).unit_id == "box/cpu0"  # its own pool first
    assert Placer(idle_gpu_takes_cpu=True).choose(cpu_step, [GPU0, busy_cpu]).unit_id == "box/gpu0"
    assert Placer(idle_gpu_takes_cpu=False).choose(cpu_step, [GPU0, busy_cpu]).wait

    placer = Placer(idle_gpu_takes_cpu=True)
    placer.waiting["gpu"] += 1
    assert placer.choose(cpu_step, [GPU0, busy_cpu]).wait


def test_impossible_steps_are_refused_with_the_reason() -> None:
    placer = Placer()
    with pytest.raises(PlacementError, match="the largest gpu unit has 1 GPU"):
        placer.choose(step_requirements("model_training", {"compute_gpus": 4}), [GPU0, CPU0])
    with pytest.raises(PlacementError, match="node lab-9 has no units"):
        placer.choose(step_requirements("data_processing", {"compute_node": "lab-9"}), [CPU0])
    with pytest.raises(PlacementError, match="no unit takes pool deploy"):
        placer.choose(step_requirements("model_deployment", {"compute_pool": "deploy"}), [GPU0, CPU0])
    # Workers without an agent may still take it from the shared stream.
    assert placer.choose(step_requirements("model_training", {"compute_gpus": 4}), [GPU0], legacy_workers=1).shared


def test_pools_no_unit_has_fall_back_and_no_units_at_all_means_the_shared_stream() -> None:
    placer = Placer()
    assert placer.choose(step_requirements("model_deployment"), [GPU0, CPU0]).unit_id == "box/cpu0"
    assert placer.choose(step_requirements("model_training"), [CPU0]).unit_id == "box/cpu0"  # a CPU-only cluster
    assert placer.choose(step_requirements("model_training"), []).shared


def test_a_machine_that_left_does_not_hold_a_deployment_that_can_run_here() -> None:
    """ISS-0684: a laptop's unit took deployments, the laptop was switched off, and every deployment waited for it."""
    now = datetime.now(UTC)

    def beat(machine: str, unit: str, pools: list[str], silent_seconds: float) -> WorkerHeartbeat:
        return WorkerHeartbeat(
            worker_id=f"{machine}/{unit}",
            machine_id=machine,
            last_seen=now - timedelta(seconds=silent_seconds),
            metadata={"unit_id": f"{machine}/{unit}", "pools": pools},
        )

    def choose(silent_seconds: float, planned: list[UnitView] | None = None) -> placement.Decision:
        live, _ = units_from_heartbeats(
            [beat("server", "cpu0", ["cpu"], 1), beat("laptop", "w0", ["gpu", "cpu", "deploy"], silent_seconds)],
            now=now.timestamp(),
        )
        return Placer(idle_gpu_takes_cpu=False).choose(step_requirements("model_deployment"), live, planned)

    assert choose(5).unit_id == "laptop/w0"
    restarting = choose(120)
    assert restarting.wait and "laptop/w0" in restarting.reason
    assert choose(3 * 24 * 3600).unit_id == "server/cpu0"
    plan = _unit("laptop/w0", ["gpu", "cpu", "deploy"], online=False, planned=True)
    assert choose(3 * 24 * 3600, [plan]).wait  # still in a plan: its agent is expected back


def test_units_in_plans_that_are_not_running_make_a_step_wait_not_fail() -> None:
    planned = units_from_plans([(Node(id="far"), [ComputeUnit.make("far", "gpu0", gpus=[0], pools=["gpu"])])])
    decision = Placer().choose(step_requirements("model_training"), [CPU0], planned)
    assert decision.wait and "not running" in decision.reason
    assert "far/gpu0" in decision.reason and "start the node agent" in decision.reason  # nothing runs them: the reason says what to do


def test_best_fit_prefers_the_node_asked_for_and_the_fewest_spare_gpus() -> None:
    big = _unit("box/big", ["gpu"], 4)
    other = _unit("lab/gpu0", ["gpu"], 1)
    placer = Placer()
    assert placer.choose(step_requirements("model_training"), [big, GPU0]).unit_id == "box/gpu0"
    assert placer.choose(StepRequirements(pool="gpu", prefer_node="lab"), [GPU0, other]).unit_id == "lab/gpu0"
    assert placer.choose(StepRequirements(pool="gpu", gpus=2), [big, GPU0]).unit_id == "box/big"
    small = _unit("box/small", ["gpu"], 1, memory_gb=8.0)
    with pytest.raises(PlacementError, match="memory"):
        placer.choose(StepRequirements(pool="gpu", memory_gb=32), [small])


def _beat(worker_id: str, unit_id: str | None, pools: list[str], gpus: list[int] | None, age: float = 0) -> Any:
    meta: dict[str, Any] = {"pools": pools, "hardware": {"gpus": [{}, {}]}}
    if unit_id:
        meta.update(unit_id=unit_id, pinned_gpus=gpus)
    return WorkerHeartbeat(
        worker_id=worker_id, machine_id="box", last_seen=datetime.now(UTC) - timedelta(seconds=age), metadata=meta
    )


def test_units_are_read_from_worker_heartbeats() -> None:
    live, legacy = units_from_heartbeats(
        [
            _beat("box/gpu0", "box/gpu0", ["gpu"], [0]),
            _beat("box/cpu0", "box/cpu0", ["cpu"], []),
            _beat("box-1a2b3c", None, [], None),
            _beat("old-abc", None, [], None, age=3600),
            _beat("box/gone", "box/gone", ["gpu"], [1], age=3600),
        ]
    )
    assert legacy == 1
    assert [(u.unit_id, u.gpus, u.online) for u in live] == [
        ("box/gpu0", 1, True),
        ("box/cpu0", 0, True),
        ("box/gone", 1, False),
    ]


# -- the dispatcher, against a fake store ------------------------------------------------------------------------


class FakeStore:
    """Heartbeats the test sets; enqueued tasks finish at once (or never, for a unit the test kills)."""

    task_stream_name = SharedMemoryStore.task_stream_name

    def __init__(self, heartbeats: list[WorkerHeartbeat]) -> None:
        self.heartbeats = heartbeats
        self.enqueued: list[tuple[str, OrchestrationTask]] = []
        self.tasks: dict[UUID, OrchestrationTask] = {}
        self.hang_on: set[str] = set()

    async def list_worker_heartbeats(self) -> list[WorkerHeartbeat]:
        return self.heartbeats

    async def enqueue_task(self, task: OrchestrationTask, stream: str | None = None) -> str:
        target = stream or self.task_stream_name
        self.enqueued.append((target, task))
        if target not in self.hang_on:
            task.mark_succeeded({"result": {"ok": target}, "job": None})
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
    monkeypatch.setattr(placement, "_placer", Placer(idle_gpu_takes_cpu=False))
    return dispatcher


def _job(compute: dict[str, Any] | None = None) -> Any:
    return SimpleNamespace(job_id=uuid4(), execution_id=None, metadata={"compute": compute or {}})


def test_steps_go_to_the_stream_of_the_unit_chosen_and_legacy_workers_keep_the_shared_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = FakeStore([_beat("box/gpu0", "box/gpu0", ["gpu"], [0]), _beat("box/cpu0", "box/cpu0", ["cpu"], [])])
    dispatcher = _dispatcher(store, monkeypatch)
    monkeypatch.setattr(pipeline_bridge, "serialize_job", lambda job: {"job_id": str(job.job_id)})

    training, cleaning = _job(), _job()
    assert asyncio.run(dispatcher.dispatch("model_training", training)) == {"ok": unit_stream("box/gpu0")}
    assert asyncio.run(dispatcher.dispatch("data_processing", cleaning)) == {"ok": unit_stream("box/cpu0")}
    assert training.metadata["placed_unit"] == "box/gpu0" and placement.get_placer().claims == {}

    store.heartbeats = [_beat("box-1a2b3c", None, [], None)]
    asyncio.run(dispatcher.dispatch("model_training", _job()))
    assert store.enqueued[-1][0] == SharedMemoryStore.task_stream_name

    store.heartbeats = [_beat("box/cpu0", "box/cpu0", ["cpu"], [])]
    with pytest.raises(RemoteNodeError, match="No compute unit can run this step"):
        asyncio.run(dispatcher.dispatch("model_training", _job({"compute_gpus": 1})))
    with pytest.raises(RemoteNodeError, match="invalid compute settings"):
        asyncio.run(dispatcher.dispatch("model_training", _job({"compute_pool": "tpu"})))


def test_a_waiting_step_shows_why_and_a_step_on_a_lost_unit_is_placed_again(monkeypatch: pytest.MonkeyPatch) -> None:
    gpu0 = _beat("box/gpu0", "box/gpu0", ["gpu"], [0])
    store = FakeStore([gpu0])
    dispatcher = _dispatcher(store, monkeypatch)
    monkeypatch.setattr(pipeline_bridge, "serialize_job", lambda job: {"job_id": str(job.job_id)})
    store.hang_on = {unit_stream("box/gpu0")}
    job = _job()

    async def scenario() -> Any:
        placement.get_placer().claim("box/gpu0", "someone-else")  # busy: the step waits
        running = asyncio.create_task(dispatcher.dispatch("model_training", job))
        await asyncio.sleep(0.05)
        assert "busy" in job.metadata["placement_wait"]["reason"] and placement.get_placer().waiting["gpu"] == 1
        placement.get_placer().release("box/gpu0", "someone-else")
        await asyncio.sleep(0.05)
        assert store.enqueued[-1][0] == unit_stream("box/gpu0") and "placement_wait" not in job.metadata
        # The unit stops reporting while it runs the step; another unit has come up: the step moves there.
        gpu0.last_seen = datetime.now(UTC) - timedelta(hours=1)
        store.heartbeats.append(_beat("lab/gpu0", "lab/gpu0", ["gpu"], [0]))
        return await asyncio.wait_for(running, 5)

    assert asyncio.run(scenario()) == {"ok": unit_stream("lab/gpu0")}
    first, second = store.enqueued[0][1], store.enqueued[-1][1]
    assert store.tasks[first.task_id].state == TaskState.CANCELLED
    # The replacement carries the job on and asks its worker to plan a resume (ISS-0717).
    assert "lost_worker" not in first.payload and second.payload["lost_worker"] is True
    assert second.payload["job"] == first.payload["job"]
    assert placement.get_placer().waiting["gpu"] == 0 and placement.get_placer().claims == {}


def test_a_more_urgent_step_asks_the_step_on_its_unit_to_checkpoint_and_then_takes_the_unit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """ISS-0450: with preemption on, a waiting step of the same project and a more urgent priority has the step on
    the only fitting unit asked (once) to checkpoint and end; when that step's task ends, the unit is its."""
    from backend.core.pipeline.engine import quotas
    from backend.core.platform.config import settings

    store = FakeStore([_beat("box/gpu0", "box/gpu0", ["gpu"], [0])])
    dispatcher = _dispatcher(store, monkeypatch)
    monkeypatch.setattr(pipeline_bridge, "serialize_job", lambda job: {"job_id": str(job.job_id)})
    monkeypatch.setattr(settings, "COMPUTE_PREEMPTION", True)
    gate = quotas.QuotaGate(store=quotas.QuotaStore(tmp_path / "quotas.json"))
    monkeypatch.setattr(quotas, "_gate", gate)
    low, high = uuid4(), uuid4()
    gate.register_execution(low, "p1", priority=4)
    gate.register_execution(high, "p1", priority=0)
    asked: list[tuple[UUID, str]] = []
    gate.preemptor = lambda execution_id, node_id: asked.append((execution_id, node_id)) or True
    store.hang_on = {unit_stream("box/gpu0")}
    background = SimpleNamespace(job_id=uuid4(), execution_id=low, node_id="train", metadata={"compute": {}})
    urgent = SimpleNamespace(job_id=uuid4(), execution_id=high, node_id="urgent", metadata={"compute": {}})

    async def scenario() -> tuple[Any, Any]:
        first = asyncio.create_task(dispatcher.dispatch("model_training", background))
        await asyncio.sleep(0.05)
        second = asyncio.create_task(dispatcher.dispatch("model_training", urgent))
        await asyncio.sleep(0.05)
        assert asked == [(low, "train")]
        assert "saving a checkpoint" in urgent.metadata["placement_wait"]["reason"]
        await asyncio.sleep(0.05)
        assert asked == [(low, "train")]  # asked once, not on every placement attempt
        # The step saves its checkpoint and ends; its unit goes to the urgent step.
        store.hang_on = set()
        task = store.enqueued[0][1]
        task.mark_succeeded({"result": {"ok": "checkpointed"}, "job": None})
        return await asyncio.wait_for(first, 5), await asyncio.wait_for(second, 5)

    assert asyncio.run(scenario()) == ({"ok": "checkpointed"}, {"ok": unit_stream("box/gpu0")})
    assert placement.get_placer().claims == {}


# -- unit streams on a real Redis --------------------------------------------------------------------------------

REDIS_URL = os.environ.get("REDIS_TEST_URL", "redis://localhost:6379/15")


@pytest.fixture
def redis_db() -> Iterator[str]:
    client = redis.Redis.from_url(REDIS_URL, socket_connect_timeout=1)
    try:
        client.ping()
    except redis.RedisError:
        pytest.skip(f"Redis not reachable at {REDIS_URL}")
    for key in client.scan_iter(match="shared-memory:*"):
        client.delete(key)
    yield REDIS_URL
    for key in client.scan_iter(match="shared-memory:*"):
        client.delete(key)
    client.close()


def test_a_units_worker_takes_only_the_steps_sent_to_its_unit(redis_db: str) -> None:
    from backend.core.pipeline.engine.orchestration.worker import SharedMemoryWorker

    async def scenario() -> list[str]:
        seen: list[str] = []
        workers = []
        for unit in ("box/gpu0", "box/cpu0"):
            worker = SharedMemoryWorker(
                store=SharedMemoryStore(redis_db), worker_id=unit, unit_id=unit, heartbeat_interval_seconds=1
            )

            def handler(task: OrchestrationTask, name: str = unit) -> dict[str, Any]:
                seen.append(f"{name}:{task.payload['n']}")
                return {"ok": True}

            worker.register_handler("echo", handler)
            workers.append((worker, asyncio.create_task(worker.start())))
        sender = SharedMemoryStore(redis_db)
        # Sent before any worker read its stream: the unit's consumer group starts at the stream's beginning.
        tasks = [OrchestrationTask(name="echo", payload={"n": n}, max_retries=0) for n in range(3)]
        await sender.enqueue_task(tasks[0], stream=unit_stream("box/cpu0"))
        await sender.enqueue_task(tasks[1], stream=unit_stream("box/gpu0"))
        await sender.enqueue_task(tasks[2], stream=unit_stream("box/cpu0"))
        for _ in range(100):
            if len(seen) == 3:
                break
            await asyncio.sleep(0.05)
        for worker, running in workers:
            await worker.stop()
            await asyncio.wait_for(running, 10)
        await sender.close()
        return sorted(seen)

    assert asyncio.run(scenario()) == ["box/cpu0:0", "box/cpu0:2", "box/gpu0:1"]


def test_a_waiting_step_says_so_in_the_run_log_and_again_when_it_is_placed(monkeypatch: pytest.MonkeyPatch) -> None:
    store = FakeStore([_beat("box/gpu0", "box/gpu0", ["gpu"], [0])])
    dispatcher = _dispatcher(store, monkeypatch)
    monkeypatch.setattr(pipeline_bridge, "serialize_job", lambda job: {"job_id": str(job.job_id)})
    monkeypatch.setattr(pipeline_bridge, "PLACEMENT_REMINDER_SECONDS", 0.03)
    lines: list[tuple[str | None, dict[str, Any]]] = []

    async def reporter(execution_id: str, node_id: str | None, job_id: str, data: dict[str, Any]) -> None:
        lines.append((node_id, data))

    from backend.core.pipeline.engine.handlers import base_handler

    monkeypatch.setattr(base_handler, "stage_reporter", reporter)
    job = SimpleNamespace(job_id=uuid4(), execution_id="run-1", node_id="eval", metadata={"compute": {}})

    async def scenario() -> Any:
        placement.get_placer().claim("box/gpu0", "someone-else")  # busy: the step waits
        running = asyncio.create_task(dispatcher.dispatch("model_training", job))
        async with asyncio.timeout(5):  # until it reminds, however slow the machine is
            while not any(data["message"].startswith("Still waiting after") for _, data in lines):
                await asyncio.sleep(0.01)
        placement.get_placer().release("box/gpu0", "someone-else")
        return await asyncio.wait_for(running, 5)

    asyncio.run(scenario())
    messages = [data["message"] for node, data in lines if node == "eval"]
    assert messages[0].startswith("Not started yet: waiting for a unit") and "busy" in messages[0]
    assert any(m.startswith("Still waiting after") for m in messages[1:-1])
    assert messages[-1].startswith("Placed after") and "box/gpu0" in messages[-1]
    assert all(data["level"] == "warning" for _, data in lines[:-1]) and lines[-1][1]["level"] == "info"


# -- admission by the workers' memory (ISS-0721) ------------------------------------------------------------------


def _worker(worker_id: str, free_gb: float, unit_id: str | None = None, age: float = 0) -> WorkerHeartbeat:
    meta: dict[str, Any] = {
        "hardware": {"cpu_count": 16, "memory_gb": 64.0},
        "usage": {"memory_percent": 100 * (1 - free_gb / 64.0)},
    }
    if unit_id:
        meta["unit_id"] = unit_id
    seen = datetime.now(UTC) - timedelta(seconds=age)
    return WorkerHeartbeat(worker_id=worker_id, machine_id="box", last_seen=seen, metadata=meta)


def _resources(
    monkeypatch: pytest.MonkeyPatch, beats: list[WorkerHeartbeat], plans: list[Any] | None = None
) -> dict[str, float]:
    store = FakeStore(beats)
    dispatcher = _dispatcher(store, monkeypatch)

    async def stored() -> list[Any]:
        return plans or []

    monkeypatch.setattr(dispatcher, "_stored_plans", stored)
    return asyncio.run(dispatcher.available_resources())


def test_a_step_is_admitted_by_the_memory_of_the_freest_running_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    beats = [_worker("a", 2.0), _worker("b", 48.0), _worker("gone", 60.0, age=3600)]
    found = _resources(monkeypatch, beats)
    assert found["cpu"] == 16 and found["memory"] == pytest.approx(48.0)


def test_without_a_reporting_worker_the_placer_decides(monkeypatch: pytest.MonkeyPatch) -> None:
    unlimited = {"cpu": float("inf"), "memory": float("inf")}
    assert _resources(monkeypatch, []) == unlimited
    assert _resources(monkeypatch, [WorkerHeartbeat(worker_id="old", machine_id="box")]) == unlimited


# -- a step that reports no progress (ISS-0706) -------------------------------------------------------------------


class HungStore(FakeStore):
    """A worker takes the task and then does nothing."""

    async def enqueue_task(self, task: OrchestrationTask, stream: str | None = None) -> str:
        task.mark_running("w")
        self.enqueued.append((stream or self.task_stream_name, task))
        self.tasks[task.task_id] = task
        return "1-0"


def test_a_step_that_reports_no_progress_is_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    store = HungStore([])
    dispatcher = _dispatcher(store, monkeypatch)
    dispatcher.stall_seconds = 0.05
    monkeypatch.setattr(pipeline_bridge, "serialize_job", lambda job: {})

    async def run() -> None:
        await asyncio.wait_for(dispatcher.dispatch("data_ingestion", _job()), 10)

    with pytest.raises(RemoteNodeError, match="reported no progress"):
        asyncio.run(run())
    assert [task.state for task in store.tasks.values()] == [TaskState.CANCELLED]


def test_progress_and_a_pause_keep_a_step_alive(monkeypatch: pytest.MonkeyPatch) -> None:
    store = HungStore([])
    dispatcher = _dispatcher(store, monkeypatch)
    dispatcher.stall_seconds = 0.2
    monkeypatch.setattr(pipeline_bridge, "serialize_job", lambda job: {})
    job = _job()
    job.execution_id, job.node_id = uuid4(), "n"
    paused = [False]
    monkeypatch.setattr(pipeline_bridge.controls, "execution_paused", lambda _: paused[0])

    async def run() -> bool:
        waiting = asyncio.create_task(dispatcher.dispatch("data_ingestion", job))
        for _ in range(10):  # reports for longer than the limit
            await asyncio.sleep(0.05)
            dispatcher._seen_progress(str(job.job_id))
        paused[0] = True
        await asyncio.sleep(0.4)
        alive = not waiting.done()
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        return alive

    assert asyncio.run(run())


def test_a_deployment_goes_only_to_a_worker_that_can_deploy() -> None:
    req = step_requirements("model_deployment")
    server, joined = _unit("server/cpu0", ["cpu"]), _unit("joined/cpu0", ["cpu"], deploys=False)
    assert Placer().choose(req, [joined, server]).unit_id == "server/cpu0"
    assert Placer().choose(step_requirements("data_processing"), [joined]).unit_id == "joined/cpu0"
    assert Placer().choose(req, [joined], legacy_workers=1).shared
    with pytest.raises(PlacementError, match="no unit can deploy"):
        Placer().choose(req, [joined])


def test_heartbeats_say_which_workers_can_deploy() -> None:
    def beat(meta: dict[str, Any]) -> SimpleNamespace:
        return SimpleNamespace(metadata=meta, machine_id="m", active_tasks=0, last_seen=datetime.now(UTC))

    beats = [beat({"unit_id": "m/cpu0", "deploys": False}), beat({"deploys": False}), beat({})]
    units, legacy = units_from_heartbeats(beats)
    assert [u.deploys for u in units] == [False] and legacy == 2
    assert units_from_heartbeats(beats, deploying=True)[1] == 1  # a worker that does not say may be an older one
