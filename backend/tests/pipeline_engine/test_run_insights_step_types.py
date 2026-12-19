"""run_insights finds the training step of a snapshot built by the orchestrator's own step view (ISS-0193)."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest

from backend.common.enums import NodeStatus, NodeType
from backend.core.engines.runs.models import PipelineNode
from backend.core.pipeline.engine import run_insights
from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator


def _snapshot(*nodes: PipelineNode) -> dict:
    ctx = SimpleNamespace(execution_id=uuid4(), pipeline=SimpleNamespace(get_dependencies=lambda _id: []))
    orchestrator = PipelineOrchestrator.__new__(PipelineOrchestrator)
    return {"steps": [orchestrator._node_summary(ctx, node) for node in nodes]}


@pytest.mark.parametrize("node_type", [NodeType.MODEL_TRAINING, NodeType.MODEL_FINETUNING])
def test_training_step_finds_the_orchestrators_training_node(node_type: NodeType) -> None:
    prep = PipelineNode(name="Prep", type=NodeType.DATA_PROCESSING, status=NodeStatus.COMPLETED)
    train = PipelineNode(name="Train", type=node_type, status=NodeStatus.COMPLETED)
    snapshot = _snapshot(prep, train)
    step = run_insights.training_step(snapshot)
    assert step is not None and step["node_id"] == train.id
    assert run_insights.training_step(snapshot, train.id) is step
    assert run_insights.has_training_step(snapshot)


def test_old_job_type_spellings_still_count_and_other_steps_do_not() -> None:
    assert run_insights.training_step({"steps": [{"node_id": "t", "type": "training"}]}) is not None
    assert run_insights.training_step({"steps": [{"node_id": "f", "type": "finetuning"}]}) is not None
    prep = PipelineNode(name="Prep", type=NodeType.DATA_PROCESSING)
    assert not run_insights.has_training_step(_snapshot(prep))
