"""Pause / resume / stop for pipelines, steps and individual scrapers."""

import asyncio
import threading
from pathlib import Path
from uuid import uuid4

import pytest

from backend.common.enums import NodeStatus, NodeType
from backend.core.engines.runs.models import NodeConfig, Pipeline, PipelineEdge, PipelineNode
from backend.core.pipeline.engine.control import (
    PAUSED,
    STOPPED,
    RunControls,
    controls,
    execution_key,
    node_key,
    scraper_key,
)
from backend.core.pipeline.engine.executor import PipelineExecutor


class _State:
    async def save_state(self, execution_id, pipeline):
        pass


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_scopes_inherit_pause_and_stop_from_above():
    c = RunControls()
    assert c.scraper_state("e", "n", "web") is None

    c.apply(execution_key("e"), "pause")
    assert c.node_state("e", "n") == PAUSED
    assert c.scraper_state("e", "n", "web") == PAUSED
    c.apply(execution_key("e"), "resume")
    assert c.scraper_state("e", "n", "web") is None

    c.apply(scraper_key("e", "n", "web"), "pause")
    assert c.scraper_state("e", "n", "web") == PAUSED
    assert c.scraper_state("e", "n", "arxiv") is None

    c.apply(node_key("e", "n"), "stop")
    assert c.scraper_state("e", "n", "web") == STOPPED
    assert c.scraper_state("e", "n", "arxiv") == STOPPED


def test_stop_is_final():
    c = RunControls()
    c.apply("k", "stop")
    assert c.apply("k", "resume") == STOPPED
    assert c.get("k") == STOPPED
    with pytest.raises(ValueError):
        c.apply("k", "explode")


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------


def _two_step_pipeline():
    no_retry = NodeConfig(retry_policy={"max_retries": 0})
    p = Pipeline(name="controls")
    p.add_node(PipelineNode(id="a", name="A", type=NodeType.DATA_PROCESSING, config=no_retry))
    p.add_node(PipelineNode(id="b", name="B", type=NodeType.MODEL_TRAINING, config=no_retry))
    p.add_edge(PipelineEdge(source="a", target="b"))
    return p


@pytest.mark.asyncio
async def test_stopping_a_running_step_cancels_it_and_skips_dependents():
    started = asyncio.Event()
    ran_b = []

    async def slow(job):
        started.set()
        await asyncio.sleep(30)

    executor = PipelineExecutor(state_manager=_State())
    executor.register_node_handler(NodeType.DATA_PROCESSING.value, slow)
    executor.register_node_handler(NodeType.MODEL_TRAINING.value, lambda job: ran_b.append(job))
    execution_id = uuid4()
    pipeline = _two_step_pipeline()

    run = asyncio.create_task(executor.execute_pipeline(pipeline, execution_id, {"cpu": 8, "memory": 32}))
    await asyncio.wait_for(started.wait(), 5)
    assert executor.is_node_running(execution_id, "a")
    executor.stop_node(execution_id, "a", graceful=False)
    summary = await asyncio.wait_for(run, 5)

    assert summary["node_results"]["a"]["stopped"] is True
    assert pipeline.nodes["a"].status == NodeStatus.CANCELLED
    assert "stopped by the user" in pipeline.nodes["a"].error
    assert ran_b == []
    assert controls.get(node_key(execution_id, "a")) == STOPPED  # kept for a thread that looks later (ISS-0661)


@pytest.mark.asyncio
async def test_paused_pipeline_starts_no_new_step_until_resumed():
    order = []

    async def record(job):
        order.append(job.node_id)
        return {"ok": True}

    executor = PipelineExecutor(state_manager=_State())
    executor.register_node_handler(NodeType.DATA_PROCESSING.value, record)
    executor.register_node_handler(NodeType.MODEL_TRAINING.value, record)
    execution_id = uuid4()

    controls.apply(execution_key(execution_id), "pause")
    run = asyncio.create_task(executor.execute_pipeline(_two_step_pipeline(), execution_id, {"cpu": 8, "memory": 32}))
    await asyncio.sleep(1.5)
    assert order == []

    controls.apply(execution_key(execution_id), "resume")
    summary = await asyncio.wait_for(run, 10)
    assert summary["status"] == "completed"
    assert order == ["a", "b"]


@pytest.mark.asyncio
async def test_step_stopped_before_it_starts_is_skipped():
    order = []

    async def record(job):
        order.append(job.node_id)
        return {"ok": True}

    executor = PipelineExecutor(state_manager=_State())
    executor.register_node_handler(NodeType.DATA_PROCESSING.value, record)
    executor.register_node_handler(NodeType.MODEL_TRAINING.value, record)
    execution_id = uuid4()
    controls.apply(node_key(execution_id, "b"), "stop")

    summary = await asyncio.wait_for(
        executor.execute_pipeline(_two_step_pipeline(), execution_id, {"cpu": 8, "memory": 32}), 10
    )
    assert order == ["a"]
    assert summary["node_results"]["b"]["stopped"] is True


@pytest.mark.asyncio
async def test_stopping_the_pipeline_marks_unfinished_steps_cancelled():
    started = asyncio.Event()

    async def slow(job):
        started.set()
        await asyncio.sleep(30)

    executor = PipelineExecutor(state_manager=_State())
    executor.register_node_handler(NodeType.DATA_PROCESSING.value, slow)
    executor.register_node_handler(NodeType.MODEL_TRAINING.value, slow)
    execution_id = uuid4()
    pipeline = _two_step_pipeline()
    events = []
    from backend.common.enums import ExecutionEvent

    executor.register_handler(ExecutionEvent.PIPELINE_FAILED, lambda d: events.append(d))

    run = asyncio.create_task(executor.execute_pipeline(pipeline, execution_id, {"cpu": 8, "memory": 32}))
    await asyncio.wait_for(started.wait(), 5)
    assert executor.cancel_pipeline(execution_id)
    with pytest.raises(asyncio.CancelledError):
        await run

    assert {n.status for n in pipeline.nodes.values()} == {NodeStatus.CANCELLED}
    assert events and events[0]["cancelled"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["pipeline", "step"])
async def test_a_thread_that_looks_late_still_sees_the_stop(stop: str) -> None:
    """ISS-0661: the run ended and forgot the stop before the trainer's next look, so it trained to the end."""
    started, run_over, seen = threading.Event(), threading.Event(), threading.Event()
    execution_id = uuid4()

    def train() -> None:
        started.set()
        run_over.wait(10)  # one long training step
        if controls.node_state(execution_id, "a") == STOPPED:
            seen.set()

    async def handler(job: object) -> None:
        await asyncio.to_thread(train)

    executor = PipelineExecutor(state_manager=_State())
    for kind in (NodeType.DATA_PROCESSING, NodeType.MODEL_TRAINING):
        executor.register_node_handler(kind.value, handler)
    run = asyncio.create_task(executor.execute_pipeline(_two_step_pipeline(), execution_id, {"cpu": 8, "memory": 32}))
    assert await asyncio.to_thread(started.wait, 5)
    if stop == "pipeline":
        controls.apply(node_key(execution_id, "a"), "stop")  # as PipelineOrchestrator.cancel_execution does
        executor.cancel_pipeline(execution_id)
    else:
        executor.stop_node(execution_id, "a", graceful=False)
    await asyncio.wait([run], timeout=5)
    assert run.done()
    run_over.set()
    assert await asyncio.to_thread(seen.wait, 5)
    controls.clear_prefix(f"node:{execution_id}:")
    assert controls.node_state(execution_id, "a") is None


def test_a_run_refused_before_it_starts_is_kept_as_a_failed_run(tmp_path: Path) -> None:
    """ISS-0498: Runs lists it, its failure page names the step and reason, and its log holds the reason."""
    from types import SimpleNamespace

    from backend.core.pipeline.engine import run_insights
    from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator
    from backend.core.pipeline.engine.run_store import RunStore

    async def scenario() -> None:
        store = RunStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
        await store.start()
        owner = SimpleNamespace(run_store=store, active_executions={})
        owner._next_run_number = lambda project_id: PipelineOrchestrator._next_run_number(owner, project_id)
        document = {
            "name": "lm",
            "nodes": [{"id": "prep", "name": "Preprocess", "type": "preprocessing"},
                      {"id": "train", "name": "Train", "type": "training"}],
        }
        run_id = await PipelineOrchestrator.record_refused_run(
            owner, document, "Train -> Training Dataset: no upstream step produces clean_data", "p_x", "pl_1"
        )
        assert run_id is not None
        [listed] = await store.list(10, project_id="p_x")
        assert (listed["execution_id"], listed["status"], listed["pipeline_name"]) == (run_id, "failed", "lm")
        assert listed["run_number"] == 1 and listed["pipeline_id"] == "pl_1"
        assert "refused before it started" in listed["error"]
        failed = run_insights.failed_step(listed)
        assert failed is not None and failed["node_id"] == "train"  # the step the reason names
        assert [s["status"] for s in listed["steps"]] == ["pending", "failed"]
        assert any("no upstream step produces clean_data" in line for line in await store.logs(run_id))
        await store.close()

    asyncio.run(scenario())
