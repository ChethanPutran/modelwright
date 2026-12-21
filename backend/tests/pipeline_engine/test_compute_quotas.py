"""Project quotas, budget enforcement and preemption at step admission (core/pipeline/engine/quotas.py)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from uuid import uuid4

import pytest

from backend.common.enums import NodeStatus, NodeType
from backend.core.engines.runs.models import NodeConfig, Pipeline, PipelineNode
from backend.core.pipeline.engine.executor import PipelineExecutor
from backend.core.pipeline.engine.quotas import MonthUsage, ProjectQuota, QuotaGate, QuotaStore
from backend.core.platform.config import settings


def _pipeline(node_type: NodeType = NodeType.MODEL_TRAINING, memory_gb: float = 1.0) -> tuple[Pipeline, PipelineNode]:
    node = PipelineNode(id="n", name="Train", type=node_type, config=NodeConfig(resources={"memory_gb": memory_gb}))
    pipeline = Pipeline(name="q")
    pipeline.add_node(node)
    return pipeline, node


def _gate(tmp_path: Path, usage: MonthUsage | None = None) -> QuotaGate:
    async def provider() -> MonthUsage:
        return usage or MonthUsage()

    return QuotaGate(store=QuotaStore(tmp_path / "quotas.json"), usage_provider=provider)


def _admit(gate: QuotaGate, execution_id, node, pipeline):
    return asyncio.run(gate.admit(execution_id, node, pipeline))


def test_unregistered_execution_is_not_limited(tmp_path: Path) -> None:
    pipeline, node = _pipeline()
    assert _admit(_gate(tmp_path), uuid4(), node, pipeline).outcome == "admit"


def test_concurrent_step_quota_queues_with_a_reason_and_frees_on_release(tmp_path: Path) -> None:
    gate = _gate(tmp_path)
    gate.store.set("p1", ProjectQuota(max_concurrent_steps=1))
    first, second = uuid4(), uuid4()
    gate.register_execution(first, "p1")
    gate.register_execution(second, "p1")
    pipeline, node = _pipeline()
    assert _admit(gate, first, node, pipeline).outcome == "admit"
    verdict = _admit(gate, second, node, pipeline)
    assert verdict.outcome == "wait"
    assert "1 of 1 concurrent steps" in verdict.reason
    gate.release(first, "n")
    assert _admit(gate, second, node, pipeline).outcome == "admit"


def test_memory_quota_refuses_a_step_that_can_never_fit_and_queues_one_that_must_wait(tmp_path: Path) -> None:
    gate = _gate(tmp_path)
    gate.store.set("p1", ProjectQuota(memory_gb=4))
    ids = [uuid4() for _ in range(3)]
    for i in ids:
        gate.register_execution(i, "p1")
    assert _admit(gate, ids[0], *reversed(_pipeline(memory_gb=8))).outcome == "refuse"
    assert _admit(gate, ids[1], *reversed(_pipeline(memory_gb=3))).outcome == "admit"
    verdict = _admit(gate, ids[2], *reversed(_pipeline(memory_gb=3)))
    assert verdict.outcome == "wait" and "memory quota" in verdict.reason


def test_gpu_hour_quota_refuses_gpu_steps_only(tmp_path: Path) -> None:
    gate = _gate(tmp_path, MonthUsage(gpu_hours={"p1": 10.0}))
    gate.store.set("p1", ProjectQuota(gpu_hours_per_month=10))
    execution_id = uuid4()
    gate.register_execution(execution_id, "p1")
    pipeline, node = _pipeline(NodeType.MODEL_TRAINING)
    verdict = _admit(gate, execution_id, node, pipeline)
    assert verdict.outcome == "refuse" and "GPU-hours" in verdict.reason
    other, cpu_node = _pipeline(NodeType.DATA_PROCESSING)
    assert _admit(gate, execution_id, cpu_node, other).outcome == "admit"


def test_budget_is_enforced_only_when_enabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gate = _gate(tmp_path, MonthUsage(total_cost=120.0, budget=100.0))
    execution_id = uuid4()
    gate.register_execution(execution_id, "p1")
    pipeline, node = _pipeline()
    monkeypatch.setattr(settings, "COMPUTE_ENFORCE_BUDGET", False)
    assert _admit(gate, execution_id, node, pipeline).outcome == "admit"
    gate.release(execution_id, "n")
    monkeypatch.setattr(settings, "COMPUTE_ENFORCE_BUDGET", True)
    verdict = _admit(gate, execution_id, node, pipeline)
    assert verdict.outcome == "refuse" and "budget" in verdict.reason


def test_quota_overrides_persist_and_fall_back_to_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "COMPUTE_QUOTA_MAX_CONCURRENT_STEPS", 5)
    gate = _gate(tmp_path)
    gate.store.set("p1", ProjectQuota(memory_gb=16))
    reread = QuotaStore(tmp_path / "quotas.json")
    effective = QuotaGate(store=reread).effective("p1")
    assert (effective.max_concurrent_steps, effective.memory_gb) == (5, 16)
    assert reread.clear("p1") and QuotaGate(store=reread).effective("p1").memory_gb == 0


def test_preemption_picks_lower_priority_steps_in_the_same_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "COMPUTE_PREEMPTION", True)
    gate = _gate(tmp_path)
    gate.store.set("p1", ProjectQuota(max_concurrent_steps=1))
    stopped: list[tuple] = []
    gate.preemptor = lambda execution_id, node_id: stopped.append((execution_id, node_id)) or True
    low, high, other = uuid4(), uuid4(), uuid4()
    gate.register_execution(low, "p1", priority=4)
    gate.register_execution(high, "p1", priority=0)
    gate.register_execution(other, "p1", priority=4)
    pipeline, node = _pipeline()
    assert _admit(gate, low, node, pipeline).outcome == "admit"
    # an equal-priority step never preempts
    assert "stopping" not in _admit(gate, other, node, pipeline).reason
    verdict = _admit(gate, high, node, pipeline)
    assert verdict.outcome == "wait" and "stopping lower-priority" in verdict.reason
    assert stopped == [(low, "n")]
    # once it is requeued the freed slot goes to the urgent step
    gate.release(low, "n")
    assert _admit(gate, high, node, pipeline).outcome == "admit"


def test_preemption_is_off_by_default(tmp_path: Path) -> None:
    gate = _gate(tmp_path)
    gate.preemptor = lambda *_: True
    assert gate.preempt(0, project=None, memory_to_free=1.0) is False


def test_executor_fails_a_refused_step_with_the_reason_and_marks_waiting_ones(tmp_path: Path) -> None:
    gate = _gate(tmp_path)
    gate.store.set("p1", ProjectQuota(memory_gb=2, max_concurrent_steps=1))
    execution_id = uuid4()
    gate.register_execution(execution_id, "p1")

    class _State:
        async def save_state(self, *_: object) -> None:
            pass

    executor = PipelineExecutor(_State(), quota_gate=gate)  # type: ignore[arg-type]
    pipeline = Pipeline(name="q")
    for node_id, memory in (("big", 8.0), ("a", 1.0), ("b", 1.0)):
        pipeline.add_node(
            PipelineNode(
                id=node_id,
                name=node_id,
                type=NodeType.DATA_PROCESSING,
                config=NodeConfig(resources={"memory_gb": memory}),
            )
        )
    failed: list[str] = []
    results: dict = {}
    admitted, waiting = asyncio.run(
        executor._admit_by_quota(pipeline, execution_id, ["big", "a", "b"], failed, results)
    )
    assert failed == ["big"] and pipeline.nodes["big"].status == NodeStatus.FAILED
    assert "quota allows" in pipeline.nodes["big"].error
    assert admitted == ["a"] and waiting
    assert "Queued" in pipeline.nodes["b"].metadata["queue_reason"]


def test_preempted_training_step_is_requeued_resuming_from_its_checkpoint(tmp_path: Path) -> None:
    class _State:
        async def save_state(self, *_: object) -> None:
            pass

    from types import SimpleNamespace

    out = tmp_path / "run"
    (out / "checkpoints" / "checkpoint-40").mkdir(parents=True)
    executor = PipelineExecutor(_State(), quota_gate=QuotaGate(store=QuotaStore(tmp_path / "q.json")))  # type: ignore[arg-type]
    node = PipelineNode(id="t", name="t", type=NodeType.MODEL_TRAINING)
    node.job = SimpleNamespace(config=SimpleNamespace(output_model_path=str(out), resume_from=""))  # type: ignore[assignment]
    node.status = NodeStatus.RUNNING
    executor._requeue_preempted(node, uuid4())
    assert node.status == NodeStatus.PENDING
    assert node.job.config.resume_from == str(out)  # type: ignore[union-attr]
    assert node.metadata["preemptions"][0]["resume_from"] == str(out)
