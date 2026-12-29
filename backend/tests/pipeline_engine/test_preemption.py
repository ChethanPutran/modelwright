"""Pause-to-checkpoint preemption (ISS-0450): a preempted training step saves a checkpoint and ends, then is queued
again to resume from it; the Placer picks the step to preempt when a more urgent one waits for a unit."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

from backend.common.enums import NodeStatus, NodeType
from backend.core.engines.runs.models import NodeConfig, Pipeline, PipelineNode
from backend.core.pipeline.engine.control import STOPPED, controls, node_key
from backend.core.pipeline.engine.executor import PipelineExecutor
from backend.core.pipeline.engine.placement import Placer, StepRequirements, UnitView
from backend.core.platform.config import settings

POLL_SECONDS = 0.01
WAIT_SECONDS = 10


class _State:
    async def save_state(self, *_: object) -> None:
        pass


def _training(out: Path) -> tuple[Pipeline, PipelineNode]:
    node = PipelineNode(
        id="t", name="Train", type=NodeType.MODEL_TRAINING, config=NodeConfig(retry_policy={"max_retries": 0})
    )
    node.job = SimpleNamespace(  # type: ignore[assignment]
        job_id=uuid4(), metadata={}, config=SimpleNamespace(output_model_path=str(out), resume_from="")
    )
    pipeline = Pipeline(name="preempt")
    pipeline.add_node(node)
    return pipeline, node


class _Trainer:
    """A fake training handler: the first run trains until its control says stop, then (if it honours the stop)
    saves a checkpoint and ends, as the real trainers do; later runs record where they resumed from and finish."""

    def __init__(self, out: Path, honours_stop: bool = True) -> None:
        self.out = out
        self.honours_stop = honours_stop
        self.started = asyncio.Event()
        self.resumed_from: list[str] = []
        self.cancelled = False

    async def run(self, job: Any) -> dict[str, Any]:
        if self.started.is_set():
            self.resumed_from.append(job.config.resume_from)
            return {"model_path": str(self.out)}
        self.started.set()
        try:
            while not (self.honours_stop and controls.node_state(job.execution_id, job.node_id) == STOPPED):
                await asyncio.sleep(POLL_SECONDS)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        (self.out / "checkpoints" / "checkpoint-7").mkdir(parents=True)
        return {"stopped_early": True}


async def _run_and_preempt(executor: PipelineExecutor, pipeline: Pipeline, trainer: _Trainer) -> dict[str, Any]:
    execution_id = uuid4()
    run = asyncio.create_task(executor.execute_pipeline(pipeline, execution_id, {"cpu": 8, "memory": 32}))
    await asyncio.wait_for(trainer.started.wait(), WAIT_SECONDS)
    assert executor.preempt_node(execution_id, "t")
    assert executor.preempt_node(execution_id, "t")  # asking again changes nothing
    summary: dict[str, Any] = await asyncio.wait_for(run, WAIT_SECONDS)
    return summary


@pytest.mark.asyncio
async def test_a_preempted_training_step_checkpoints_then_resumes_from_it(tmp_path: Path) -> None:
    executor = PipelineExecutor(_State())  # type: ignore[arg-type]
    trainer = _Trainer(tmp_path / "run")
    executor.register_node_handler(NodeType.MODEL_TRAINING.value, trainer.run)
    pipeline, node = _training(tmp_path / "run")

    summary = await _run_and_preempt(executor, pipeline, trainer)

    assert summary["status"] == "completed" and node.status == NodeStatus.COMPLETED
    assert not trainer.cancelled  # it ended on its own, after saving the checkpoint
    assert trainer.resumed_from == [str(tmp_path / "run")]
    (preemption,) = node.metadata["preemptions"]
    assert preemption["resume_from"] == str(tmp_path / "run") and preemption["cancelled"] is False


@pytest.mark.asyncio
async def test_a_step_that_does_not_end_within_the_grace_is_cancelled_and_still_queued_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "COMPUTE_PREEMPTION_GRACE_SECONDS", 0.05)
    executor = PipelineExecutor(_State())  # type: ignore[arg-type]
    trainer = _Trainer(tmp_path / "run", honours_stop=False)
    executor.register_node_handler(NodeType.MODEL_TRAINING.value, trainer.run)
    pipeline, node = _training(tmp_path / "run")

    summary = await _run_and_preempt(executor, pipeline, trainer)

    assert summary["status"] == "completed" and trainer.cancelled
    assert trainer.resumed_from == [""]  # no checkpoint was written, so it started over
    assert node.metadata["preemptions"][0] == {**node.metadata["preemptions"][0], "cancelled": True}


@pytest.mark.asyncio
async def test_a_step_that_cannot_resume_is_cancelled_at_once(tmp_path: Path) -> None:
    started = asyncio.Event()
    runs: list[str] = []

    async def clean(job: Any) -> dict[str, Any]:
        runs.append(job.node_id)
        if not started.is_set():
            started.set()
            await asyncio.sleep(WAIT_SECONDS * 3)
        return {"ok": True}

    executor = PipelineExecutor(_State())  # type: ignore[arg-type]
    executor.register_node_handler(NodeType.DATA_PROCESSING.value, clean)
    pipeline = Pipeline(name="preempt")
    pipeline.add_node(PipelineNode(id="t", name="Clean", type=NodeType.DATA_PROCESSING))
    trainer = SimpleNamespace(started=started)

    summary = await _run_and_preempt(executor, pipeline, trainer)  # type: ignore[arg-type]

    assert summary["status"] == "completed" and runs == ["t", "t"]
    assert pipeline.nodes["t"].metadata["preemptions"][0]["resume_from"] is None


@pytest.mark.asyncio
async def test_a_users_stop_during_the_grace_is_final(tmp_path: Path) -> None:
    executor = PipelineExecutor(_State())  # type: ignore[arg-type]
    trainer = _Trainer(tmp_path / "run", honours_stop=False)
    executor.register_node_handler(NodeType.MODEL_TRAINING.value, trainer.run)
    pipeline, node = _training(tmp_path / "run")
    execution_id = uuid4()

    run = asyncio.create_task(executor.execute_pipeline(pipeline, execution_id, {"cpu": 8, "memory": 32}))
    await asyncio.wait_for(trainer.started.wait(), WAIT_SECONDS)
    assert executor.preempt_node(execution_id, "t")
    executor.stop_node(execution_id, "t", graceful=False)
    summary = await asyncio.wait_for(run, WAIT_SECONDS)

    assert summary["node_results"]["t"]["stopped"] is True and node.status == NodeStatus.CANCELLED
    assert trainer.resumed_from == [] and "preemptions" not in node.metadata
    assert controls.get(node_key(execution_id, "t")) == STOPPED


# -- choosing the step to preempt (the Placer) ----------------------------------------------------------------------


def _unit(unit_id: str, gpus: int = 1, **extra: Any) -> UnitView:
    return UnitView(unit_id=unit_id, node_id=unit_id.split("/")[0], pools=["gpu"], gpus=gpus, **extra)


def _running(placer: Placer, unit_id: str, task_id: str, project: str, priority: int) -> None:
    placer.enter(task_id, StepRequirements(pool="gpu", project_id=project, priority=priority))
    placer.claim(unit_id, task_id, 1)
    placer.leave(task_id)


def test_the_placer_preempts_the_least_urgent_step_of_the_same_project_on_a_fitting_unit() -> None:
    clock = iter(range(100))
    placer = Placer(fair_share_hours=0, clock=lambda: float(next(clock)))
    units = [_unit("a/gpu0"), _unit("b/gpu0"), _unit("c/gpu0"), _unit("d/gpu0", project_ids=["p2"])]
    _running(placer, "a/gpu0", "normal", "p1", 2)
    _running(placer, "b/gpu0", "background-old", "p1", 4)
    _running(placer, "c/gpu0", "background-new", "p1", 4)
    _running(placer, "d/gpu0", "other-project", "p2", 4)
    urgent = StepRequirements(pool="gpu", project_id="p1", priority=0)

    assert placer.victim(urgent, units) == "background-new"  # least urgent, then newest
    placer.mark_preempting("background-new")
    assert placer.victim(urgent, units) == "background-old"  # one already giving up its unit is not asked again
    placer.mark_preempting("background-old")
    assert placer.victim(urgent, units) == "normal"
    placer.mark_preempting("normal")
    assert placer.victim(urgent, units) is None  # another project's step is never preempted (D23 §8.6)


def test_the_placer_preempts_nothing_for_an_equal_priority_a_misfit_or_a_multi_node_step() -> None:
    placer = Placer(fair_share_hours=0)
    _running(placer, "a/gpu0", "low", "p1", 4)
    units = [_unit("a/gpu0")]
    assert placer.victim(StepRequirements(pool="gpu", project_id="p1", priority=4), units) is None
    assert placer.victim(StepRequirements(pool="gpu", project_id="p1", priority=0, gpus=2), units) is None
    assert placer.victim(StepRequirements(pool="gpu", project_id="p1", priority=0, nodes=2), units) is None
    assert (
        placer.victim(StepRequirements(pool="gpu", project_id="p1", priority=0), [_unit("a/gpu0", online=False)])
        is None
    )
    assert placer.victim(StepRequirements(pool="gpu", project_id="p1", priority=0), units) == "low"
