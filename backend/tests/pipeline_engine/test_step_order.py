"""A step starts as soon as the steps it needs ended, not when every step of its group did (ISS-0716)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import uuid4

import pytest

from backend.common.enums import NodeType
from backend.core.engines.runs.models import NodeConfig, Pipeline, PipelineEdge, PipelineNode
from backend.core.pipeline.engine.executor import PipelineExecutor
from backend.core.platform.config import settings

PLENTY = {"cpu": 8, "memory": 64}


class _State:
    async def save_state(self, execution_id: Any, pipeline: Pipeline) -> None:
        pass


def _pipeline(steps: list[str], edges: list[tuple[str, str]], retries: int = 0) -> Pipeline:
    pipeline = Pipeline(name="t")
    for step in steps:
        config = NodeConfig(retry_policy={"max_retries": retries, "retry_delay": 0.2, "exponential_backoff": False})
        pipeline.add_node(PipelineNode(id=step, name=step, type=NodeType.DATA_INGESTION, config=config))
    for source, target in edges:
        pipeline.add_edge(PipelineEdge(source=source, target=target))
    return pipeline


def _executor(work: Callable[[str], Awaitable[Any]], **options: Any) -> PipelineExecutor:
    executor = PipelineExecutor(state_manager=_State(), **options)  # type: ignore[arg-type]

    async def handler(job: Any) -> Any:
        return await work(job.node_id)

    executor.register_node_handler(NodeType.DATA_INGESTION.value, handler)
    return executor


@pytest.mark.asyncio
async def test_a_step_does_not_wait_for_steps_it_does_not_need() -> None:
    """A -> B beside a slow C: B runs while C does. C ends only once B ran, so a run in waves never finishes."""
    b_ran = asyncio.Event()
    order: list[str] = []

    async def work(step: str) -> str:
        if step == "C":
            await b_ran.wait()
        if step == "B":
            b_ran.set()
        order.append(step)
        return step

    run = _executor(work).execute_pipeline(_pipeline(["A", "B", "C"], [("A", "B")]), uuid4(), PLENTY)
    summary = await asyncio.wait_for(run, 10)

    assert summary["status"] == "completed" and order == ["A", "B", "C"]


@pytest.mark.asyncio
async def test_stopping_the_run_stops_every_running_step() -> None:
    started, cancelled = asyncio.Event(), []

    async def work(step: str) -> None:
        if step == "B":
            started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.append(step)
            raise

    pipeline = _pipeline(["A", "B"], [])
    run = asyncio.create_task(_executor(work).execute_pipeline(pipeline, uuid4(), PLENTY))
    await asyncio.wait_for(started.wait(), 10)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    assert sorted(cancelled) == ["A", "B"]
    assert {node.status.value for node in pipeline.nodes.values()} == {"cancelled"}


@pytest.mark.asyncio
async def test_a_step_between_two_attempts_is_not_started_again() -> None:
    """While A waits to retry, B ends and the run looks for ready steps."""
    tries: list[str] = []

    async def work(step: str) -> None:
        tries.append(step)
        if step == "A" and tries.count("A") == 1:
            raise RuntimeError("once")

    summary = await _executor(work).execute_pipeline(_pipeline(["A", "B"], [], retries=1), uuid4(), PLENTY)

    assert summary["status"] == "completed" and sorted(tries) == ["A", "A", "B"]


@pytest.mark.asyncio
async def test_a_step_waits_for_memory_while_another_runs() -> None:
    """After A ends the free memory is read again: B does not fit until C gives its memory back."""
    free = {"gb": 64.0}
    c_may_end = asyncio.Event()
    order: list[str] = []

    async def work(step: str) -> None:
        if step == "A":
            free["gb"] = 0.1  # what C took meanwhile
        if step == "C":
            await c_may_end.wait()
            free["gb"] = 64.0
        order.append(step)

    async def provider() -> dict[str, float]:
        return {"cpu": 8, "memory": free["gb"]}

    executor = _executor(work, resource_provider=provider)
    run = asyncio.create_task(executor.execute_pipeline(_pipeline(["A", "B", "C"], [("A", "B")]), uuid4(), PLENTY))
    await asyncio.sleep(0.3)
    assert order == ["A"]
    c_may_end.set()
    summary = await asyncio.wait_for(run, 10)

    assert summary["status"] == "completed" and order == ["A", "C", "B"]


@pytest.mark.asyncio
async def test_steps_on_workers_are_admitted_by_the_workers_memory() -> None:
    """The API's machine has too little memory for the step, a worker has enough (ISS-0721)."""

    class Dispatcher:
        async def available_resources(self) -> dict[str, float]:
            return {"cpu": 8, "memory": 64}

        async def dispatch(self, node_type: str, job: Any) -> str:
            return "ran on a worker"

    async def here() -> dict[str, float]:
        return {"cpu": 8, "memory": 0.1}

    async def work(step: str) -> None:
        raise AssertionError("ran here")

    executor = _executor(work, resource_provider=here, resource_wait_seconds=0.1)
    executor.set_node_dispatcher(Dispatcher())
    summary = await executor.execute_pipeline(_pipeline(["A"], []), uuid4(), await here())

    assert summary["status"] == "completed"


@pytest.mark.asyncio
async def test_no_more_steps_run_at_once_than_pipeline_workers_over_all_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """ISS-0194: "Parallel steps" limits the steps this process runs."""
    monkeypatch.setattr(settings, "PIPELINE_WORKERS", 2)
    running, most = 0, 0

    async def work(step: str) -> None:
        nonlocal running, most
        running += 1
        most = max(most, running)
        await asyncio.sleep(0.05)
        running -= 1

    executor = _executor(work)
    runs = [executor.execute_pipeline(_pipeline(["A", "B", "C"], []), uuid4(), PLENTY) for _ in range(2)]
    summaries = await asyncio.wait_for(asyncio.gather(*runs), 30)

    assert most == 2 and [s["status"] for s in summaries] == ["completed", "completed"]
