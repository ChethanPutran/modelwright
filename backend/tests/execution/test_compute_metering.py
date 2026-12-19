"""Metering (ISS-0185, ISS-0091, ISS-0005): where each step ran, its resource peaks, and GPU-hours from those records.

There is no GPU on the machines these tests run on: GPUs come from a fake NVML module.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

import pytest

from backend.common.enums import NodeType
from backend.core.engines.runs.models import NodeConfig, Pipeline, PipelineNode
from backend.core.pipeline.compute import costs, metering
from backend.core.pipeline.engine import run_insights
from backend.core.pipeline.engine.executor import PipelineExecutor
from backend.core.pipeline.execution import gpus
from backend.core.pipeline.step_resources import sampler
from backend.core.pipeline.step_resources import service as step_service
from backend.core.platform.config import settings

GIB = 1024**3
NOTHING = cast(Any, None)  # check_budget's stores are not read when cost_report is replaced


class FakeNvml:
    """Three GPUs of 24 GB as NVML reports them."""

    class NVMLError(Exception):
        pass

    NVML_TEMPERATURE_GPU = 0

    def nvmlInit(self) -> None: ...

    def nvmlShutdown(self) -> None: ...

    def nvmlDeviceGetCount(self) -> int:
        return 3

    def nvmlDeviceGetHandleByIndex(self, index: int) -> int:
        return index

    def nvmlDeviceGetName(self, handle: int) -> str:
        return f"NVIDIA L4 #{handle}"

    def nvmlDeviceGetMemoryInfo(self, handle: int) -> SimpleNamespace:
        return SimpleNamespace(total=24 * GIB, used=6 * GIB, free=18 * GIB)

    def nvmlDeviceGetUtilizationRates(self, handle: int) -> SimpleNamespace:
        return SimpleNamespace(gpu=50)

    def nvmlDeviceGetTemperature(self, handle: int, sensor: int) -> int:
        return 60


@pytest.fixture
def fake_gpus(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(torch_fallback: bool = True) -> list[gpus.GpuDevice]:
        return gpus.gpu_devices(FakeNvml(), torch_fallback=False)

    monkeypatch.setattr(metering, "gpu_devices", fake)
    monkeypatch.setattr(sampler, "gpu_devices", fake)


# ---------------------------------------------------------------- placement


def test_visible_devices_follow_cuda_visible_devices() -> None:
    devices = gpus.gpu_devices(FakeNvml(), torch_fallback=False)
    assert [d.index for d in metering.visible_devices(devices, None)] == [0, 1, 2]
    assert [d.index for d in metering.visible_devices(devices, "2,0")] == [0, 2]
    assert metering.visible_devices(devices, "") == [] and metering.visible_devices(devices, "-1") == []
    # UUIDs are not matched: every device is kept rather than none counted.
    assert len(metering.visible_devices(devices, "GPU-8f2c")) == 3


def test_a_model_step_records_the_gpus_it_can_see_and_a_data_step_none(
    fake_gpus: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(metering.VISIBLE_DEVICES_ENV, "1,2")
    placed = metering.placement("model_training", machine_id="lab-2", worker_id="w-1")
    assert placed["machine_id"] == "lab-2" and placed["worker_id"] == "w-1" and placed["ram_gb"] > 0
    assert placed["gpu_count"] == 2
    assert placed["gpus"] == [
        {"index": 1, "name": "NVIDIA L4 #1", "memory_gb": 24.0},
        {"index": 2, "name": "NVIDIA L4 #2", "memory_gb": 24.0},
    ]
    assert metering.placement("data_ingestion")["gpus"] == []


def test_without_nvml_a_model_step_records_no_gpus(monkeypatch: pytest.MonkeyPatch) -> None:
    class NoDriver(FakeNvml):
        def nvmlInit(self) -> None:
            raise self.NVMLError("NVML Shared Library Not Found")

    monkeypatch.setattr(metering, "gpu_devices", lambda torch_fallback=True: gpus.gpu_devices(NoDriver(), False))
    assert metering.placement("model_training")["gpu_count"] == 0


def _pipeline(*nodes: tuple[str, NodeType]) -> Pipeline:
    pipeline = Pipeline(name="metered")
    for node_id, node_type in nodes:
        pipeline.add_node(PipelineNode(id=node_id, type=node_type, config=NodeConfig(retry_policy={"max_retries": 0})))
    return pipeline


class _MemoryStateManager:
    async def save_state(self, execution_id: Any, pipeline: Any) -> None:
        return None


@pytest.mark.asyncio
async def test_every_step_keeps_its_placement_and_peaks_also_when_it_fails(fake_gpus: None) -> None:
    async def handler(job: Any) -> dict[str, Any]:
        if job.node_id == "evaluate":
            raise ValueError("out of memory")
        return {"node_id": job.node_id}

    executor = PipelineExecutor(state_manager=cast(Any, _MemoryStateManager()))
    for node_type in (NodeType.MODEL_TRAINING, NodeType.MODEL_EVALUATION, NodeType.DATA_INGESTION):
        executor.register_node_handler(node_type.value, metering.with_metering(handler, machine_id="box-1"))
    pipeline = _pipeline(
        ("train", NodeType.MODEL_TRAINING),
        ("evaluate", NodeType.MODEL_EVALUATION),
        ("collect", NodeType.DATA_INGESTION),
    )
    await executor.execute_pipeline(pipeline, uuid4(), {"cpu": 8, "memory": 32})

    for node_id in ("train", "evaluate", "collect"):
        node = pipeline.nodes[node_id]
        assert node.metadata[metering.PLACEMENT_KEY]["machine_id"] == "box-1", node_id
        peak = node.metadata[metering.PEAK_KEY]
        assert peak["ram_gb"] > 0 and peak["gpu_memory_gb"] is not None, node_id  # measured, every stage
    assert pipeline.nodes["evaluate"].status.value == "failed"
    assert pipeline.nodes["train"].metadata[metering.PLACEMENT_KEY]["gpu_count"] == 3
    assert pipeline.nodes["collect"].metadata[metering.PLACEMENT_KEY]["gpu_count"] == 0


def test_run_step_reports_the_measured_peak_and_the_reservation() -> None:
    now = datetime.now(UTC)
    gpu_step = {
        "node_id": "train",
        "placement": {"gpu_count": 1},
        "resource_peak": {"ram_gb": 3.5, "gpu_memory_gb": 9.4},
        "memory_reserved_gb": 12.0,
    }
    step = run_insights.run_step(gpu_step, now)
    assert step["memory_used_gb"] == 9.4 and step["memory_reserved_gb"] == 12.0
    cpu_step = {**gpu_step, "placement": {"gpu_count": 0}}
    assert run_insights.run_step(cpu_step, now)["memory_used_gb"] == 3.5
    old = run_insights.run_step({"node_id": "x"}, now)
    assert old["memory_used_gb"] is None and old["memory_reserved_gb"] is None


def test_resource_limits_come_from_the_machine_the_step_ran_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "ORCHESTRATION_BACKEND", "shared_memory")
    placed = {"ram_gb": 64.0, "gpus": [{"memory_gb": 24.0}, {"memory_gb": 24.0}]}
    assert step_service._limits(placed) == {"gpu_memory_gb": 48.0, "ram_gb": 64.0}
    assert step_service._limits({"ram_gb": 16.0, "gpus": []}) == {"gpu_memory_gb": None, "ram_gb": 16.0}
    assert step_service._limits(None) == {"gpu_memory_gb": None, "ram_gb": None}  # remote, before metering


# ---------------------------------------------------------------- cost report


def _at(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


def _step(step_type: str, start: str, end: str, placement: dict[str, Any] | None) -> dict[str, Any]:
    step: dict[str, Any] = {"type": step_type, "started_at": start, "ended_at": end}
    if placement is not None:
        step["placement"] = placement
    return step


def test_metered_gpu_hours_count_every_gpu_of_the_machine_the_step_ran_on() -> None:
    start, end = costs.month_range("2026-12")
    runs = [
        {
            "project_id": "p",
            "steps": [
                # 2 h on two GPUs of lab-2: 4 GPU-hours.
                _step(
                    "model_training",
                    "2026-12-02T10:00:00",
                    "2026-12-02T12:00:00",
                    {"machine_id": "lab-2", "gpu_count": 2},
                ),
                # A CPU-only worker: nothing, even though another machine had a GPU at the time.
                _step(
                    "model_evaluation",
                    "2026-12-02T10:00:00",
                    "2026-12-02T11:00:00",
                    {"machine_id": "cpu-box", "gpu_count": 0},
                ),
                # Recorded before metering: estimated from the GPU samples, machine unknown.
                _step("optimization", "2026-12-02T10:00:00", "2026-12-02T11:00:00", None),
            ],
        }
    ]
    records = costs.usage_records(runs, [_at("2026-12-02T10:30:00")], start, end, _at("2026-12-19T00:00:00"))
    assert sorted((r["machine_id"] or "", r["gpu_hours"], r["metered"]) for r in records) == [
        ("", 1.0, False),
        ("lab-2", 4.0, True),
    ]


@pytest.mark.asyncio
async def test_the_report_prices_each_machine_at_its_rate_and_flags_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs = [
        {
            "project_id": "p",
            "steps": [
                _step(
                    "model_training",
                    "2026-12-02T10:00:00",
                    "2026-12-02T12:00:00",
                    {"machine_id": "lab-2", "gpu_count": 2},
                ),
                _step(
                    "model_training",
                    "2026-12-03T10:00:00",
                    "2026-12-03T11:00:00",
                    {"machine_id": "workstation", "gpu_count": 1},
                ),
                _step("optimization", "2026-12-02T10:00:00", "2026-12-02T11:00:00", None),
            ],
        }
    ]

    class Runs:
        async def runs_between(self, start: datetime, end: datetime) -> list[dict[str, Any]]:
            return runs

    class Samples:
        async def gpu_sample_times(self, start: datetime, end: datetime) -> list[datetime]:
            return [_at("2026-12-02T10:30:00")]

    monkeypatch.setattr(settings, "COMPUTE_GPU_HOUR_RATE", 1.0)
    monkeypatch.setattr(settings, "COMPUTE_MACHINE_RATES", ["lab-2=3"])
    monkeypatch.setattr(settings, "COMPUTE_MONTHLY_BUDGET", 16.0)
    report = await costs.cost_report("2026-12", cast(Any, Runs()), cast(Any, Samples()), {"p": "Project"})
    # lab-2: 4 GPU-hours × 3; workstation: 1 × 1 (default rate); estimated: 1 × 1.
    assert report["total"] == 14.0 and report["by_project"][0]["gpu_hours"] == 6.0
    assert report["metered_gpu_hours"] == 5.0 and report["estimated_gpu_hours"] == 1.0
    assert report["budget_state"] == "warning" and report["budget_used_percent"] == 87.5
    assert "lab-2 3 USD per GPU-hour" in report["basis"] and "1.00 h are estimated" in report["basis"]
    monkeypatch.setattr(settings, "COMPUTE_MONTHLY_BUDGET", 10.0)
    again = await costs.cost_report("2026-12", cast(Any, Runs()), cast(Any, Samples()), {})
    assert again["budget_state"] == "exceeded"


def test_budget_states() -> None:
    assert costs.budget_state(5.0, 0.0) == ("none", None)
    assert costs.budget_state(5.0, 10.0) == ("ok", 50.0)
    assert costs.budget_state(8.0, 10.0) == ("warning", 80.0)
    assert costs.budget_state(10.0, 10.0) == ("exceeded", 100.0)


def test_machine_rates_must_be_named_prices() -> None:
    from pydantic import ValidationError

    from backend.core.platform.config import Settings

    assert Settings(COMPUTE_MACHINE_RATES=["a=1.5", "b = 0"]).COMPUTE_MACHINE_RATES == ["a=1.5", "b = 0"]
    for bad in ("a", "=1", "a=-1", "a=x"):
        with pytest.raises(ValidationError, match="COMPUTE_MACHINE_RATES"):
            Settings(COMPUTE_MACHINE_RATES=[bad])


def test_a_budget_alert_is_broadcast_once_per_month_and_level(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict[str, Any]] = []

    async def report(month: str, *args: Any) -> dict[str, Any]:
        state, used = costs.budget_state(total[0], 10.0)
        return {
            "total": total[0],
            "budget": 10.0,
            "currency": "USD",
            "budget_state": state,
            "budget_used_percent": used,
        }

    async def broadcast(message: dict[str, Any]) -> None:
        sent.append(message)

    from backend.core.pipeline.engine.connections import manager

    total = [5.0]
    monkeypatch.setattr(costs, "cost_report", report)
    monkeypatch.setattr(costs, "_alerted", set())
    monkeypatch.setattr(manager, "broadcast_to_all_clients", broadcast)
    monkeypatch.setattr(settings, "COMPUTE_MONTHLY_BUDGET", 10.0)

    async def scenario() -> None:
        assert await costs.check_budget(NOTHING, NOTHING) is None
        total[0] = 8.5
        assert (await costs.check_budget(NOTHING, NOTHING) or {})["state"] == "warning"
        assert await costs.check_budget(NOTHING, NOTHING) is None
        total[0] = 12.0
        assert (await costs.check_budget(NOTHING, NOTHING) or {})["state"] == "exceeded"

    asyncio.run(scenario())
    assert [m["state"] for m in sent] == ["warning", "exceeded"]
    assert all(m["type"] == costs.BUDGET_ALERT_EVENT for m in sent)
    monkeypatch.setattr(settings, "COMPUTE_MONTHLY_BUDGET", 0.0)
    assert asyncio.run(costs.check_budget(NOTHING, NOTHING)) is None
