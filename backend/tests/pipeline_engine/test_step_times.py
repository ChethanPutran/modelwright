"""A run's step view carries when each step started and ended, for the Runs step timeline."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

from backend.common.enums import NodeStatus, NodeType
from backend.core.engines.runs.models import PipelineNode
from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator


def _summary(node: PipelineNode) -> dict:
    ctx = SimpleNamespace(execution_id=uuid4(), pipeline=SimpleNamespace(get_dependencies=lambda _id: []))
    orchestrator = PipelineOrchestrator.__new__(PipelineOrchestrator)
    return orchestrator._node_summary(ctx, node)


def test_step_view_has_start_and_end_times() -> None:
    start = datetime(2026, 12, 18, 10, 0, tzinfo=UTC)
    end = datetime(2026, 12, 18, 10, 5, tzinfo=UTC)
    node = PipelineNode(
        name="Train", type=NodeType.MODEL_TRAINING, status=NodeStatus.COMPLETED, start_time=start, end_time=end
    )
    view = _summary(node)
    assert view["started_at"] == start.isoformat()
    assert view["ended_at"] == end.isoformat()


def test_a_step_that_has_not_started_has_no_times() -> None:
    view = _summary(PipelineNode(name="Train", type=NodeType.MODEL_TRAINING))
    assert view["started_at"] is None and view["ended_at"] is None


def test_the_step_view_keeps_where_it_ran_its_peaks_and_its_reservation() -> None:
    """ISS-0185 / ISS-0091: the run snapshot records the placement, the measured peaks and the scheduler's reservation."""
    start = datetime(2026, 12, 18, 10, 0, tzinfo=UTC)
    node = PipelineNode(name="Train", type=NodeType.MODEL_TRAINING, status=NodeStatus.COMPLETED, start_time=start)
    node.config.resources = {"memory_gb": 6}
    node.metadata.update(placement={"machine_id": "lab-2", "gpu_count": 1}, resource_peak={"ram_gb": 2.0})
    view = _summary(node)
    assert view["placement"] == {"machine_id": "lab-2", "gpu_count": 1}
    assert view["resource_peak"] == {"ram_gb": 2.0} and view["memory_reserved_gb"] == 6.0
    assert _summary(PipelineNode(name="Train", type=NodeType.MODEL_TRAINING))["memory_reserved_gb"] is None
