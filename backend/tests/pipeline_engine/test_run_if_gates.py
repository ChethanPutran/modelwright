"""D22 §4.7: a step with ``run_if`` runs only when an upstream output says so; otherwise it is skipped, not failed."""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

import pytest

from backend.common.enums import NodeStatus, NodeType
from backend.core.engines.runs.models import NodeConfig, Pipeline, PipelineEdge, PipelineNode
from backend.core.pipeline.engine import gates
from backend.core.pipeline.engine.executor import PipelineExecutor


def test_expressions_read_truthiness_and_comparisons() -> None:
    results = {"train": {"target_met": True, "metrics": {"loss": 1.5}, "name": "m"}}
    assert gates.evaluate("train.target_met", results)[0] is True
    assert gates.evaluate("train.metrics.loss <= 2", results)[0] is True
    assert gates.evaluate("train.metrics.loss > 2", results)[0] is False
    assert gates.evaluate("train.name == m", results)[0] is True
    assert gates.evaluate("train.missing", results)[0] is False
    assert gates.evaluate("train.target_met == false", results)[0] is False
    assert gates.references("train.target_met") == "train"
    with pytest.raises(gates.GateError):
        gates.evaluate("nope.x", results)
    with pytest.raises(gates.GateError):
        gates.references("target_met")


class _State:
    async def save_state(self, execution_id: Any, pipeline: Any) -> None:
        pass


def _chain(run_if: str) -> Pipeline:
    no_retry = NodeConfig(retry_policy={"max_retries": 0})
    p = Pipeline(name="gates")
    p.add_node(PipelineNode(id="train", name="Train", type=NodeType.MODEL_TRAINING, config=no_retry))
    p.add_node(
        PipelineNode(
            id="eval", name="Eval", type=NodeType.MODEL_EVALUATION, config=no_retry, metadata={"run_if": run_if}
        )
    )
    p.add_node(PipelineNode(id="ship", name="Ship", type=NodeType.MODEL_DEPLOYMENT, config=no_retry))
    p.add_edge(PipelineEdge(source="train", target="eval"))
    p.add_edge(PipelineEdge(source="eval", target="ship"))
    return p


async def _run(run_if: str, target_met: bool) -> tuple[dict[str, Any], Pipeline, list[str]]:
    ran: list[str] = []

    async def train(job: Any) -> dict[str, Any]:
        ran.append("train")
        return {"target_met": target_met}

    async def other(job: Any) -> dict[str, Any]:
        ran.append(job.node_id)
        return {"ok": True}

    executor = PipelineExecutor(state_manager=_State())
    executor.register_node_handler(NodeType.MODEL_TRAINING.value, train)
    executor.register_node_handler(NodeType.MODEL_EVALUATION.value, other)
    executor.register_node_handler(NodeType.MODEL_DEPLOYMENT.value, other)
    pipeline = _chain(run_if)
    summary = await asyncio.wait_for(executor.execute_pipeline(pipeline, uuid4(), {"cpu": 8, "memory": 32}), 15)
    return summary, pipeline, ran


@pytest.mark.asyncio
async def test_a_false_gate_skips_the_step_and_what_needs_it() -> None:
    summary, pipeline, ran = await _run("train.target_met", target_met=False)
    assert ran == ["train"] and summary["status"] == "completed"
    assert pipeline.nodes["eval"].status == NodeStatus.SKIPPED and pipeline.nodes["ship"].status == NodeStatus.SKIPPED
    assert summary["skipped_nodes"] == ["eval", "ship"]
    assert "run_if train.target_met is false" in summary["node_results"]["eval"]["reason"]
    assert "was skipped" in summary["node_results"]["ship"]["reason"]


@pytest.mark.asyncio
async def test_a_true_gate_lets_the_step_run() -> None:
    summary, pipeline, ran = await _run("train.target_met", target_met=True)
    assert ran == ["train", "eval", "ship"] and summary["skipped_nodes"] == []
    assert pipeline.nodes["ship"].status == NodeStatus.COMPLETED


@pytest.mark.asyncio
async def test_a_gate_that_cannot_be_read_fails_the_step() -> None:
    summary, pipeline, _ran = await _run("target_met", target_met=True)
    assert summary["status"] == "failed" and pipeline.nodes["eval"].status == NodeStatus.FAILED
    assert "Cannot read run_if" in pipeline.nodes["eval"].error
