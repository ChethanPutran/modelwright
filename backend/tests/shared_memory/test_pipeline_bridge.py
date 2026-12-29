"""
Integration tests for running pipeline nodes on shared-memory workers.

These use a real Redis server (REDIS_TEST_URL, default database 15 on
localhost) and are skipped when it is unreachable. Only the shared-memory
keys in that database are touched.
"""

import asyncio
import os
import threading
import time
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import redis

from backend.common.enums import NodeType
from backend.common.job_models import (
    BatchInferenceJob,
    DataCollectionJob,
    DeploymentJob,
    EvaluationJob,
    FinetuningJob,
    ModelGraphJob,
    OptimizationJob,
    PreprocessingJob,
    TokenizationJob,
    TrainingJob,
)
from backend.core.engines.runs.models import NodeConfig, Pipeline, PipelineEdge, PipelineNode
from backend.core.pipeline.engine.executor import NodeJobProxy, PipelineExecutor
from backend.core.pipeline.engine.handlers import base_handler
from backend.core.pipeline.engine.handlers.base_handler import BaseHandler, StepStopped
from backend.core.pipeline.engine.orchestration.models import TaskState
from backend.core.pipeline.engine.orchestration.pipeline_bridge import (
    NODE_TASK_NAME,
    RedisProgressPublisher,
    RemoteNodeError,
    SharedMemoryNodeDispatcher,
    deserialize_job,
    make_node_task_handler,
    serialize_job,
)
from backend.core.pipeline.engine.orchestration.shared_memory import SharedMemoryStore
from backend.core.pipeline.engine.orchestration.worker import SharedMemoryWorker

REDIS_URL = os.environ.get("REDIS_TEST_URL", "redis://localhost:6379/15")


def _clear_shared_memory_keys() -> None:
    client = redis.Redis.from_url(REDIS_URL)
    keys = list(client.scan_iter(match="shared-memory:*"))
    if keys:
        client.delete(*keys)
    client.close()


@pytest.fixture
def redis_db():
    try:
        redis.Redis.from_url(REDIS_URL, socket_connect_timeout=1).ping()
    except Exception:
        pytest.skip(f"Redis not reachable at {REDIS_URL}")
    _clear_shared_memory_keys()
    yield REDIS_URL
    _clear_shared_memory_keys()


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class RecordingHandler(BaseHandler):
    """Stage handler that reports progress like the real ones do."""

    def __init__(self, sleep_seconds: float = 0.0, fail_with: str = ""):
        self.sleep_seconds = sleep_seconds
        self.fail_with = fail_with
        self.calls = 0
        self.thread_names = []
        self._lock = threading.Lock()

    async def execute(self, job):
        with self._lock:
            self.calls += 1
            self.thread_names.append(threading.current_thread().name)
        await self._update_progress(job.job_id, 50, "halfway")
        if self.sleep_seconds:
            time.sleep(self.sleep_seconds)  # blocking, like trainer.train()
        if self.fail_with:
            raise ValueError(self.fail_with)
        job.update_progress(100)
        return {"output_path": f"/data/{job.node_id}", "node_id": job.node_id}


async def _start_worker(handlers, worker_id, lease_seconds=30):
    store = SharedMemoryStore(REDIS_URL)
    worker = SharedMemoryWorker(
        store=store,
        worker_id=worker_id,
        heartbeat_interval_seconds=1,
        lease_timeout_seconds=lease_seconds,
    )
    worker.register_handler(NODE_TASK_NAME, make_node_task_handler(handlers))
    task = asyncio.create_task(worker.start())
    return worker, task


async def _stop_worker(worker, task):
    await worker.stop()
    try:
        await asyncio.wait_for(task, timeout=5)
    except (TimeoutError, asyncio.CancelledError):
        task.cancel()


def _proxy_job(node_id="n1"):
    exec_id = uuid4()
    return NodeJobProxy(
        job_id=exec_id,
        execution_id=exec_id,
        pipeline_id=uuid4(),
        node_id=node_id,
        config={"lr": 0.001},
        metadata={"node_type": "model_training"},
    )


# ---------------------------------------------------------------------------
# Serialization (no Redis needed)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "job_cls",
    [
        DataCollectionJob,
        PreprocessingJob,
        TokenizationJob,
        TrainingJob,
        FinetuningJob,
        OptimizationJob,
        DeploymentJob,
        EvaluationJob,
        BatchInferenceJob,
        ModelGraphJob,
    ],
)
def test_every_job_type_survives_serialization(job_cls):
    job = job_cls()
    job.metadata["node_config"] = {"epochs": 2}
    job.execution_id = uuid4()

    rebuilt = deserialize_job(serialize_job(job))

    assert type(rebuilt) is job_cls
    assert rebuilt.job_id == job.job_id
    assert rebuilt.execution_id == job.execution_id
    assert rebuilt.model_dump() == job.model_dump()


def test_node_proxy_survives_serialization():
    job = _proxy_job()
    rebuilt = deserialize_job(serialize_job(job))
    assert isinstance(rebuilt, NodeJobProxy)
    assert rebuilt.job_id == job.job_id
    assert rebuilt.config == {"lr": 0.001}


def test_unknown_job_class_is_rejected():
    with pytest.raises(ValueError):
        deserialize_job({"kind": "base_job", "class": "os", "data": {}})


# ---------------------------------------------------------------------------
# Dispatcher <-> worker over Redis
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_node_runs_on_worker_and_returns_result(redis_db, monkeypatch):
    monkeypatch.setattr(base_handler, "manager", RedisProgressPublisher(redis_db))
    forwarded = AsyncMock()
    from backend.api import websocket

    monkeypatch.setattr(websocket.manager, "notify_job_update", forwarded)

    handler = RecordingHandler()
    worker, worker_task = await _start_worker({"model_training": handler}, "w1")
    dispatcher = SharedMemoryNodeDispatcher(redis_url=redis_db, poll_interval_seconds=0.1)
    await dispatcher.start()
    try:
        await asyncio.sleep(0.2)  # let the progress relay subscribe
        job = TrainingJob()
        job.node_id = "train-1"
        result = await asyncio.wait_for(dispatcher.dispatch("model_training", job), 15)

        assert result == {"output_path": "/data/train-1", "node_id": "train-1"}
        assert handler.calls == 1
        # Handler ran off the worker's event-loop thread.
        assert handler.thread_names[0] != threading.main_thread().name
        # The worker's job state was copied back to the API's job.
        assert job.progress == 100
        # Progress published on the worker reached the API's WebSocket manager.
        # Redis channels span its databases, so messages of tests in other processes arrive here too.
        mine = []
        for _ in range(20):
            mine = [call.args[1] for call in forwarded.await_args_list if call.args[0] == str(job.job_id)]
            if mine:
                break
            await asyncio.sleep(0.1)
        assert mine and mine[-1]["progress"] == 50
    finally:
        await dispatcher.stop()
        await _stop_worker(worker, worker_task)


class ChartingHandler(BaseHandler):
    """Reports training-style metrics from a blocking thread, then waits until told to finish."""

    def __init__(self):
        self.release = threading.Event()

    async def execute(self, job):
        def work(report):
            for step in (1, 2, 3):
                report(10 * step, f"Step {step}", {"step": step, "loss": 1.0 / step})
            self.release.wait(10)
            return {"output_path": "/data/x"}

        return await self._run_with_progress(job, work, min_interval=0.0)


@pytest.mark.asyncio
async def test_live_progress_and_chart_series_reach_the_api_job_while_the_step_runs(redis_db, monkeypatch):
    """ISS-0040: in shared_memory mode the API's job sees progress and the series before the step ends."""
    publisher = RedisProgressPublisher(redis_db)
    monkeypatch.setattr(base_handler, "manager", publisher)
    monkeypatch.setattr(base_handler, "stage_reporter", publisher.stage_report)  # as build_pipeline_worker does
    from backend.api import websocket

    forwarded = AsyncMock()
    monkeypatch.setattr(websocket.manager, "notify_job_update", forwarded)

    handler = ChartingHandler()
    worker, worker_task = await _start_worker({"model_training": handler}, "w-live")
    dispatcher = SharedMemoryNodeDispatcher(redis_url=redis_db, poll_interval_seconds=0.1)
    await dispatcher.start()
    try:
        await asyncio.sleep(0.2)
        job = TrainingJob()
        job.node_id = "train-live"
        job.execution_id = uuid4()
        running = asyncio.create_task(dispatcher.dispatch("model_training", job))
        for _ in range(100):
            if len(job.metadata.get("metric_series") or []) == 3:
                break
            await asyncio.sleep(0.1)
        assert not running.done()
        assert [p["step"] for p in job.metadata["metric_series"]] == [1, 2, 3]
        assert job.progress == 30 and job.metadata["stage_status"]["message"] == "Step 3"
        forwarded.assert_awaited()  # and the UI got the update
        handler.release.set()
        assert await asyncio.wait_for(running, 15) == {"output_path": "/data/x"}
    finally:
        handler.release.set()
        await dispatcher.stop()
        await _stop_worker(worker, worker_task)


@pytest.mark.asyncio
async def test_handler_failure_becomes_remote_node_error(redis_db, monkeypatch):
    monkeypatch.setattr(base_handler, "manager", RedisProgressPublisher(redis_db))
    worker, worker_task = await _start_worker({"model_training": RecordingHandler(fail_with="out of memory")}, "w1")
    dispatcher = SharedMemoryNodeDispatcher(redis_url=redis_db, poll_interval_seconds=0.1)
    await dispatcher.start()
    try:
        with pytest.raises(RemoteNodeError, match="out of memory"):
            await asyncio.wait_for(dispatcher.dispatch("model_training", _proxy_job()), 15)
    finally:
        await dispatcher.stop()
        await _stop_worker(worker, worker_task)


@pytest.mark.asyncio
async def test_unknown_node_type_fails_instead_of_succeeding(redis_db):
    worker, worker_task = await _start_worker({}, "w1")
    dispatcher = SharedMemoryNodeDispatcher(redis_url=redis_db, poll_interval_seconds=0.1)
    await dispatcher.start()
    try:
        with pytest.raises(RemoteNodeError, match="no handler"):
            await asyncio.wait_for(dispatcher.dispatch("model_training", _proxy_job()), 15)
    finally:
        await dispatcher.stop()
        await _stop_worker(worker, worker_task)


@pytest.mark.asyncio
async def test_long_blocking_node_is_not_run_twice(redis_db, monkeypatch):
    """A node longer than the lease must keep its lease, not be reclaimed."""
    monkeypatch.setattr(base_handler, "manager", RedisProgressPublisher(redis_db))
    handler = RecordingHandler(sleep_seconds=5)
    handlers = {"model_training": handler}
    w1, t1 = await _start_worker(handlers, "w1", lease_seconds=2)
    w2, t2 = await _start_worker(handlers, "w2", lease_seconds=2)
    dispatcher = SharedMemoryNodeDispatcher(redis_url=redis_db, poll_interval_seconds=0.1, lease_seconds=2)
    await dispatcher.start()
    try:
        result = await asyncio.wait_for(dispatcher.dispatch("model_training", _proxy_job()), 30)
        assert result["node_id"] == "n1"
        await asyncio.sleep(3)  # give the idle worker a chance to wrongly reclaim
        assert handler.calls == 1
    finally:
        await dispatcher.stop()
        await _stop_worker(w1, t1)
        await _stop_worker(w2, t2)


@pytest.mark.asyncio
async def test_node_is_recovered_when_its_worker_dies(redis_db, monkeypatch):
    """A worker killed mid-node leaves it unacknowledged; another finishes it."""
    monkeypatch.setattr(base_handler, "manager", RedisProgressPublisher(redis_db))
    handler = RecordingHandler(sleep_seconds=1)
    handlers = {"model_training": handler}
    dispatcher = SharedMemoryNodeDispatcher(redis_url=redis_db, poll_interval_seconds=0.1, lease_seconds=2)
    await dispatcher.start()
    _w1, t1 = await _start_worker(handlers, "w1", lease_seconds=2)
    try:
        pending = asyncio.create_task(dispatcher.dispatch("model_training", _proxy_job()))
        for _ in range(50):
            if handler.calls:
                break
            await asyncio.sleep(0.1)
        assert handler.calls == 1
        t1.cancel()  # simulate the worker process dying mid-node
        with pytest.raises(asyncio.CancelledError):
            await t1

        w2, t2 = await _start_worker(handlers, "w2", lease_seconds=2)
        try:
            result = await asyncio.wait_for(pending, 20)
        finally:
            await _stop_worker(w2, t2)
        assert result["node_id"] == "n1"
        assert handler.calls == 2
    finally:
        await dispatcher.stop()


@pytest.mark.asyncio
async def test_cancelling_the_pipeline_cancels_the_remote_task(redis_db, monkeypatch):
    monkeypatch.setattr(base_handler, "manager", RedisProgressPublisher(redis_db))
    worker, worker_task = await _start_worker({"model_training": RecordingHandler(sleep_seconds=2)}, "w1")
    dispatcher = SharedMemoryNodeDispatcher(redis_url=redis_db, poll_interval_seconds=0.1)
    await dispatcher.start()
    try:
        pending = asyncio.create_task(dispatcher.dispatch("model_training", _proxy_job()))
        await asyncio.sleep(0.5)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending

        tasks = await dispatcher.store.list_tasks()
        assert len(tasks) == 1
        assert tasks[0].state == TaskState.CANCELLED
    finally:
        await dispatcher.stop()
        await _stop_worker(worker, worker_task)


class TickingHandler(BaseHandler):
    """A step that never reads its stop request (like preprocessing): it only reports progress from its thread."""

    def __init__(self):
        self.ended = threading.Event()
        self.stopped = False
        self.finished = False

    async def execute(self, job):
        def work(report):
            try:
                for i in range(200):  # up to ~10 s
                    time.sleep(0.05)
                    report(i / 2, "tick")
                self.finished = True
            except StepStopped:
                self.stopped = True
            finally:
                self.ended.set()

        await self._run_with_progress(job, work, min_interval=0.0)
        return {}


@pytest.mark.asyncio
async def test_a_cancelled_step_stops_on_the_worker_instead_of_running_to_the_end(redis_db, monkeypatch):
    """ISS-0214: cancelling the task cancelled only the await; the step's thread ran on."""
    monkeypatch.setattr(base_handler, "manager", RedisProgressPublisher(redis_db))
    ticking = TickingHandler()
    worker, worker_task = await _start_worker({"model_training": ticking}, "w1", lease_seconds=3)
    dispatcher = SharedMemoryNodeDispatcher(redis_url=redis_db, poll_interval_seconds=0.1)
    await dispatcher.start()
    try:
        pending = asyncio.create_task(dispatcher.dispatch("model_training", _proxy_job()))
        await asyncio.sleep(0.5)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert await asyncio.to_thread(ticking.ended.wait, 6), "the step's thread kept running after the cancel"
        assert ticking.stopped and not ticking.finished
    finally:
        await dispatcher.stop()
        await _stop_worker(worker, worker_task)


@pytest.mark.asyncio
async def test_queued_cancelled_task_is_skipped_by_worker(redis_db, monkeypatch):
    monkeypatch.setattr(base_handler, "manager", RedisProgressPublisher(redis_db))
    handler = RecordingHandler()
    dispatcher = SharedMemoryNodeDispatcher(redis_url=redis_db, poll_interval_seconds=0.1)
    await dispatcher.start()
    try:
        # No worker yet: the node waits in the queue and is cancelled there.
        pending = asyncio.create_task(dispatcher.dispatch("model_training", _proxy_job()))
        await asyncio.sleep(0.3)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending

        worker, worker_task = await _start_worker({"model_training": handler}, "w1")
        await asyncio.sleep(2)
        await _stop_worker(worker, worker_task)
        assert handler.calls == 0
    finally:
        await dispatcher.stop()


# ---------------------------------------------------------------------------
# Full pipeline through PipelineExecutor
# ---------------------------------------------------------------------------


class _MemoryStateManager:
    def __init__(self):
        self.saves = 0

    async def save_state(self, execution_id, pipeline):
        self.saves += 1


@pytest.mark.asyncio
async def test_pipeline_executor_runs_dag_on_shared_memory_workers(redis_db, monkeypatch):
    monkeypatch.setattr(base_handler, "manager", RedisProgressPublisher(redis_db))
    collect, train = RecordingHandler(), RecordingHandler()
    handlers = {
        NodeType.DATA_INGESTION.value: collect,
        NodeType.MODEL_TRAINING.value: train,
    }
    w1, t1 = await _start_worker(handlers, "w1")
    w2, t2 = await _start_worker(handlers, "w2")

    dispatcher = SharedMemoryNodeDispatcher(redis_url=redis_db, poll_interval_seconds=0.1)
    await dispatcher.start()

    executor = PipelineExecutor(state_manager=_MemoryStateManager())
    # In-process handlers that must NOT be used once a dispatcher is set.
    local_calls = []
    executor.register_node_handler(NodeType.DATA_INGESTION.value, lambda job: local_calls.append(job))
    executor.register_node_handler(NodeType.MODEL_TRAINING.value, lambda job: local_calls.append(job))
    executor.set_node_dispatcher(dispatcher)

    no_retry = NodeConfig(retry_policy={"max_retries": 0})
    pipeline = Pipeline(name="remote-test")
    pipeline.add_node(PipelineNode(id="collect", type=NodeType.DATA_INGESTION, config=no_retry))
    pipeline.add_node(PipelineNode(id="train", type=NodeType.MODEL_TRAINING, config=no_retry))
    pipeline.add_edge(PipelineEdge(source="collect", target="train"))

    try:
        summary = await asyncio.wait_for(
            executor.execute_pipeline(pipeline, uuid4(), {"cpu": 8, "memory": 32}),
            30,
        )
    finally:
        await dispatcher.stop()
        await _stop_worker(w1, t1)
        await _stop_worker(w2, t2)

    assert summary["status"] == "completed", summary
    assert summary["completed_nodes"] == ["collect", "train"]
    assert summary["node_results"]["train"]["node_id"] == "train"
    assert collect.calls == 1 and train.calls == 1
    assert local_calls == []


@pytest.mark.asyncio
async def test_pipeline_executor_still_runs_in_process_without_dispatcher():
    calls = []

    async def local_handler(job):
        calls.append(job.node_id)
        return {"node_id": job.node_id}

    executor = PipelineExecutor(state_manager=_MemoryStateManager())
    executor.register_node_handler(NodeType.DATA_INGESTION.value, local_handler)
    executor.register_node_handler(NodeType.MODEL_TRAINING.value, local_handler)

    no_retry = NodeConfig(retry_policy={"max_retries": 0})
    pipeline = Pipeline(name="local-test")
    pipeline.add_node(PipelineNode(id="collect", type=NodeType.DATA_INGESTION, config=no_retry))
    pipeline.add_node(PipelineNode(id="train", type=NodeType.MODEL_TRAINING, config=no_retry))
    pipeline.add_edge(PipelineEdge(source="collect", target="train"))

    summary = await executor.execute_pipeline(pipeline, uuid4(), {"cpu": 8, "memory": 32})

    assert summary["status"] == "completed"
    assert calls == ["collect", "train"]


# ---------------------------------------------------------------------------
# Metering and registration (ISS-0185, ISS-0186)
# ---------------------------------------------------------------------------


async def _start_named_worker(handlers, worker_id, machine_id, join_token=None):
    store = SharedMemoryStore(REDIS_URL)
    worker = SharedMemoryWorker(
        store=store, worker_id=worker_id, machine_id=machine_id, heartbeat_interval_seconds=1, join_token=join_token
    )
    worker.register_handler(NODE_TASK_NAME, make_node_task_handler(handlers, worker.machine_id, worker.worker_id))
    return worker, asyncio.create_task(worker.start())


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_with", ["", "out of memory"])
async def test_the_worker_records_where_the_step_ran_and_the_api_keeps_it(redis_db, monkeypatch, fail_with):
    monkeypatch.setattr(base_handler, "manager", RedisProgressPublisher(redis_db))
    worker, worker_task = await _start_named_worker(
        {"model_training": RecordingHandler(fail_with=fail_with)}, "w-meter", "lab-meter"
    )
    dispatcher = SharedMemoryNodeDispatcher(redis_url=redis_db, poll_interval_seconds=0.1)
    await dispatcher.start()
    job = _proxy_job("train-metered")
    try:
        running = dispatcher.dispatch("model_training", job)
        if fail_with:
            with pytest.raises(RemoteNodeError, match=fail_with):
                await asyncio.wait_for(running, 15)
        else:
            await asyncio.wait_for(running, 15)
    finally:
        await dispatcher.stop()
        await _stop_worker(worker, worker_task)
    placement = job.metadata["placement"]
    assert placement["machine_id"] == "lab-meter" and placement["worker_id"] == "w-meter"
    assert job.metadata["resource_peak"]["ram_gb"] > 0


@pytest.mark.asyncio
async def test_with_registration_required_only_a_registered_machine_runs_the_step(
    redis_db, monkeypatch, tmp_path
):
    from backend.core.pipeline.compute import join, registration
    from backend.core.pipeline.compute.registration_store import get_registration_store, reset_registration_store
    from backend.core.pipeline.engine.orchestration import pipeline_bridge
    from backend.core.platform.config import settings

    monkeypatch.setattr(base_handler, "manager", RedisProgressPublisher(redis_db))
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "ORCHESTRATION_BACKEND", "shared_memory")
    monkeypatch.setattr(pipeline_bridge, "MAX_REASSIGNMENTS", 1)
    await reset_registration_store()
    registrations = get_registration_store()
    created = await registration.create_registration(registrations, "admin")
    token = created["command"].split("MW_JOIN_TOKEN=")[1].split()[0]

    dispatcher = SharedMemoryNodeDispatcher(redis_url=redis_db, poll_interval_seconds=0.1)
    await dispatcher.start()
    try:
        # Only an unregistered worker: it gets the step twice, the API takes it back both times and gives up.
        monkeypatch.setattr(settings, "COMPUTE_REQUIRE_REGISTRATION", False)  # this worker ignores the setting
        stranger = RecordingHandler(sleep_seconds=2)
        w1, t1 = await _start_named_worker({"model_training": stranger}, "w-stranger", "stranger")
        while not w1._running:  # past its registration check
            await asyncio.sleep(0.05)
        monkeypatch.setattr(settings, "COMPUTE_REQUIRE_REGISTRATION", True)
        with pytest.raises(RemoteNodeError, match="unregistered machines"):
            await asyncio.wait_for(dispatcher.dispatch("model_training", _proxy_job("n-1")), 30)
        await _stop_worker(w1, t1)
        assert stranger.calls == 2  # it ran, but its results were never used

        # A registered worker joins (the API answers its token) and its signed result is accepted.
        redeemer = asyncio.create_task(_redeem_until_cancelled(dispatcher.store, registrations, join))
        trusted = RecordingHandler()
        w2, t2 = await _start_named_worker({"model_training": trusted}, "w-trusted", "trusted", join_token=token)
        result = await asyncio.wait_for(dispatcher.dispatch("model_training", _proxy_job("n-2")), 30)
        assert result == {"output_path": "/data/n-2", "node_id": "n-2"} and trusted.calls == 1
        redeemer.cancel()
        await _stop_worker(w2, t2)
    finally:
        await dispatcher.stop()
        await reset_registration_store()


async def _redeem_until_cancelled(store, registrations, join):
    while True:
        await join.redeem_pending(store, registrations)
        await asyncio.sleep(0.2)


@pytest.mark.asyncio
async def test_a_machine_is_forgotten_with_its_workers_and_name(redis_db):
    from backend.core.pipeline.engine.orchestration.models import WorkerHeartbeat

    store = SharedMemoryStore(REDIS_URL)
    await store.write_heartbeat(WorkerHeartbeat(worker_id="wa", machine_id="box-a"))
    await store.write_heartbeat(WorkerHeartbeat(worker_id="wb", machine_id="box-b"))
    await store.set_machine_name("box-a", "Box A")
    assert await store.machine_names() == {"box-a": "Box A"}
    assert await store.delete_machine("box-a") == 1
    assert [b.machine_id for b in await store.list_worker_heartbeats()] == ["box-b"]
    assert await store.machine_names() == {}
    await store.set_machine_name("box-b", "")


@pytest.mark.asyncio
async def test_an_idle_worker_with_the_default_settings_keeps_waiting(redis_db):
    """The wait for a task ends without an error; it lasts as long as redis-py's own default timeout (ISS-0694)."""
    worker = SharedMemoryWorker(store=SharedMemoryStore(redis_db), worker_id="idle")
    task = asyncio.create_task(worker.start())
    done, _ = await asyncio.wait({task}, timeout=worker.heartbeat_interval_seconds + 1.5)
    assert not done, task.exception()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
