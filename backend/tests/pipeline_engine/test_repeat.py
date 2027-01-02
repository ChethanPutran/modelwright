"""D29 §11: a group of steps runs in rounds until its condition holds, and is one step to the rest of the pipeline."""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

import pytest

from backend.common.enums import NodeStatus, NodeType
from backend.core.engines.runs.models import (
    BestRound,
    Carry,
    NodeConfig,
    Pipeline,
    PipelineEdge,
    PipelineNode,
    Repeat,
)
from backend.core.features.workspace import definitions
from backend.core.pipeline.engine.control import controls, node_key
from backend.core.pipeline.engine.executor import PipelineExecutor
from backend.core.pipeline.engine.job_builder import build_job
from backend.core.pipeline.engine.repeat import REPEAT_KEY, RepeatError, validate
from backend.core.pipeline.engine.stage_catalog import repeat_fields


class _State:
    async def save_state(self, execution_id: Any, pipeline: Any) -> None:
        pass


def _node(step: str, kind: NodeType, **metadata: Any) -> PipelineNode:
    return PipelineNode(
        id=step, name=step.title(), type=kind, config=NodeConfig(retry_policy={"max_retries": 0}), metadata=metadata
    )


def _pipeline(repeat: Repeat) -> Pipeline:
    """data → [train → eval] → ship"""
    p = Pipeline(name="loop", repeats=[repeat])
    p.add_node(_node("data", NodeType.DATA_PROCESSING))
    p.add_node(_node("train", NodeType.MODEL_TRAINING))
    p.add_node(_node("eval", NodeType.MODEL_EVALUATION))
    p.add_node(_node("ship", NodeType.MODEL_DEPLOYMENT))
    for source, target in [("data", "train"), ("train", "eval"), ("train", "ship")]:
        p.add_edge(PipelineEdge(source=source, target=target))
    return p


def _repeat(**settings: Any) -> Repeat:
    return Repeat(**{"id": "loop", "steps": ["train", "eval"], "until": "eval.score >= 3", "max_rounds": 5, **settings})


async def _run(
    pipeline: Pipeline, scores: list[float], seen: list[str] | None = None, execution_id: Any = None
) -> dict[str, Any]:
    ran = seen if seen is not None else []
    left = list(scores)

    async def handler(job: Any) -> dict[str, Any]:
        ran.append(job.node_id)
        if job.node_id.startswith("eval"):
            return {"score": left.pop(0)}
        return {"model_path": job.node_id}

    executor = PipelineExecutor(state_manager=_State())
    for kind in (
        NodeType.DATA_PROCESSING,
        NodeType.MODEL_TRAINING,
        NodeType.MODEL_EVALUATION,
        NodeType.MODEL_DEPLOYMENT,
    ):
        executor.register_node_handler(kind.value, handler)
    run = executor.execute_pipeline(pipeline, execution_id or uuid4(), {"cpu": 8, "memory": 32})
    return await asyncio.wait_for(run, 30)


def _ship_reads(pipeline: Pipeline) -> set[str]:
    return set(pipeline.get_dependencies("ship"))


@pytest.mark.asyncio
async def test_rounds_run_until_the_condition_holds_and_what_follows_waits_for_the_last() -> None:
    pipeline, ran = _pipeline(_repeat()), []
    summary = await _run(pipeline, [1, 2, 3], ran)
    assert summary["status"] == "completed"
    assert ran == ["data", "train", "eval", "train-r2", "eval-r2", "train-r3", "eval-r3", "ship"]
    assert summary["total_nodes"] == 8 and pipeline.nodes["eval-r3"].name == "Eval (round 3)"
    assert _ship_reads(pipeline) == {"train-r3", "eval-r3"}  # the last round, and nothing of the others
    assert pipeline.nodes["train"].metadata[REPEAT_KEY] == {
        "id": "loop",
        "name": "Repeat",
        "round": 1,
        "outcome": "met",
        "chosen": False,
    }
    assert pipeline.nodes["train-r3"].metadata[REPEAT_KEY]["chosen"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_running_out_of_rounds_is_reported_and_fails_the_run_only_when_asked(fail: bool) -> None:
    pipeline, ran = _pipeline(_repeat(max_rounds=2, fail_when_unmet=fail)), []
    summary = await _run(pipeline, [1, 2], ran)
    assert pipeline.nodes["train-r2"].metadata[REPEAT_KEY]["outcome"] == "unmet"
    if fail:
        assert summary["status"] == "failed" and "ship" not in ran
        assert pipeline.nodes["eval-r2"].status == NodeStatus.FAILED
        assert "ran out of rounds after 2 rounds" in (pipeline.nodes["eval-r2"].error or "")
    else:
        assert summary["status"] == "completed" and ran[-1] == "ship"


@pytest.mark.asyncio
async def test_the_best_round_is_given_out_and_rounds_without_a_better_value_end_it() -> None:
    best = BestRound(value="eval.score", patience=2)
    pipeline, ran = _pipeline(_repeat(until="eval.score >= 10", best=best)), []
    await _run(pipeline, [1, 5, 4, 3], ran)
    assert "train-r4" in ran and "train-r5" not in ran
    assert pipeline.nodes["train"].metadata[REPEAT_KEY]["outcome"] == "no_improvement"
    assert _ship_reads(pipeline) == {"train-r2", "eval-r2"}


@pytest.mark.asyncio
async def test_a_round_takes_what_the_one_before_made() -> None:
    repeat = _repeat(max_rounds=3, carry=[Carry(source="train", kind="model", target="eval")])
    pipeline = _pipeline(repeat)
    pipeline.nodes["train"].job = build_job("training", {"dataset_path": ""})
    pipeline.nodes["eval"].job = build_job("evaluation", {})
    assert pipeline.nodes["train"].job is not None and pipeline.nodes["eval"].job is not None
    taken: dict[str, tuple[str, str]] = {}

    async def handler(job: Any) -> dict[str, Any]:
        if job.node_id.startswith("eval"):
            taken[job.node_id] = (str(job.config.model_path), str(job.job_id))
            return {"score": len(taken)}
        return {"model_path": job.node_id, "output_path": job.node_id}

    executor = PipelineExecutor(state_manager=_State())
    for kind in (
        NodeType.DATA_PROCESSING,
        NodeType.MODEL_TRAINING,
        NodeType.MODEL_EVALUATION,
        NodeType.MODEL_DEPLOYMENT,
    ):
        executor.register_node_handler(kind.value, handler)
    pipeline.nodes["data"].metadata["reused"] = {"outputs": {"output_path": __file__}}
    summary = await asyncio.wait_for(executor.execute_pipeline(pipeline, uuid4(), {"cpu": 8, "memory": 32}), 30)
    assert summary["status"] == "completed", summary
    # Round 1 reads its own round's model; each later round reads the one carried from the round before.
    assert [taken[step][0] for step in ("eval", "eval-r2", "eval-r3")] == ["train", "train", "train-r2"]
    assert len({job for _, job in taken.values()}) == 3  # each round is its own job, so no files are overwritten


@pytest.mark.asyncio
async def test_a_gate_inside_a_round_reads_that_round() -> None:
    pipeline, ran = _pipeline(_repeat(max_rounds=3, until="train.model_path == train-r3")), []
    pipeline.nodes["eval"].metadata["run_if"] = "train.model_path != train-r2"
    summary = await _run(pipeline, [1, 2, 3], ran)
    assert summary["status"] == "completed"
    assert pipeline.nodes["eval-r2"].status == NodeStatus.SKIPPED
    assert "eval-r3" in ran and ran[-1] == "ship"


@pytest.mark.asyncio
async def test_a_stop_of_the_whole_repeat_reaches_later_rounds() -> None:
    pipeline, run_id, ran = _pipeline(_repeat()), uuid4(), []
    controls.apply(node_key(run_id, "loop"), "stop")
    await _run(pipeline, [1, 2, 3], ran, execution_id=run_id)
    assert "ship" not in ran and "train-r3" not in ran
    assert pipeline.nodes["train-r2"].status == NodeStatus.CANCELLED


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"steps": ["train", "nope"]}, "is not a step"),
        ({"until": "ship.ok"}, "must read a step of the group"),
        ({"steps": ["data", "eval"], "until": "eval.score > 1"}, "both before"),
        ({"carry": [Carry(source="ship", kind="model", target="train")]}, "not in the group"),
    ],
)
def test_a_group_that_cannot_run_is_refused(change: dict[str, Any], message: str) -> None:
    with pytest.raises(RepeatError, match=message):
        validate(_pipeline(_repeat(**change)))


def test_a_step_is_in_one_repeat_only() -> None:
    pipeline = _pipeline(_repeat())
    pipeline.repeats.append(_repeat(id="again"))
    with pytest.raises(RepeatError, match="already in another"):
        validate(pipeline)


def test_the_canvas_draws_later_rounds_on_the_groups_own_steps() -> None:
    rounds = [
        {"node_id": "train", "status": "completed", "repeat": {"round": 1}},
        {"node_id": "train-r2", "status": "running", "repeat": {"round": 2}, "depends_on": []},
        {"node_id": "export-r2", "status": "completed"},  # a step that is merely called that
    ]
    state = definitions.run_state({"execution_id": "x", "status": "running", "steps": rounds}, [])
    assert {k: v["status"] for k, v in state["nodes"].items()} == {"train": "running", "export-r2": "completed"}


def test_the_form_of_a_repeat_fills_every_setting_of_one() -> None:
    keys = {field["key"] for field in repeat_fields()}
    assert {"name", "steps", "until", "max_rounds", "fail_when_unmet"} <= keys
    assert {k.split("_")[0] for k in keys} >= {"best", "carry", "patience"}
