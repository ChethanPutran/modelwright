"""Compute cost report (d21 "Compute", ISS-0083): GPU-hours of model steps while a GPU was sampled, times the rate."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.core.pipeline.compute import costs, samples
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.platform.config import settings
from backend.core.tenancy.audit.store import reset_audit_store
from backend.core.tenancy.identity import store as identity
from backend.dependencies.controller import get_orchestrator
from backend.main import app

GPU = {"cpu_percent": 10.0, "memory_percent": 20.0, "gpu_percent": 80.0, "vram_percent": 50.0}
NO_GPU = {"cpu_percent": 10.0, "memory_percent": 20.0, "gpu_percent": None, "vram_percent": None}


def _step(step_type: str, start: str, end: str | None) -> dict[str, Any]:
    return {"node_id": step_type, "type": step_type, "started_at": start, "ended_at": end}


def _at(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


def test_only_model_steps_with_gpu_evidence_count_and_are_clipped_to_the_month() -> None:
    start, end = costs.month_range("2026-12")
    runs = [
        {
            "project_id": "p_a",
            "steps": [
                _step("model_training", "2026-12-02T10:00:00+00:00", "2026-12-02T12:00:00+00:00"),  # 2 h, GPU seen
                _step("data_ingestion", "2026-12-02T10:00:00+00:00", "2026-12-02T12:00:00+00:00"),  # not GPU work
                _step("model_evaluation", "2026-12-05T10:00:00+00:00", "2026-12-05T11:00:00+00:00"),  # no GPU sample
            ],
        },
        # Started in November: only the December part counts.
        {
            "project_id": "p_b",
            "steps": [_step("model_finetuning", "2026-11-30T23:00:00+00:00", "2026-12-01T01:30:00+00:00")],
        },
    ]
    gpu_times = [_at("2026-12-01T00:00:00"), _at("2026-12-02T11:00:00")]
    hours = costs.gpu_hours_by_project(runs, gpu_times, start, end, _at("2026-12-19T00:00:00"))
    assert hours == {"p_a": 2.0, "p_b": 1.5}


def test_a_short_step_counts_with_a_sample_just_after_it() -> None:
    start, end = costs.month_range("2026-12")
    runs = [
        {"project_id": "p", "steps": [_step("optimization", "2026-12-03T10:00:00+00:00", "2026-12-03T10:01:00+00:00")]}
    ]
    near = [_at("2026-12-03T10:04:00")]  # within one sampling interval
    far = [_at("2026-12-03T11:00:00")]
    now = _at("2026-12-19T00:00:00")
    assert costs.gpu_hours_by_project(runs, near, start, end, now)["p"] == pytest.approx(1 / 60)
    assert costs.gpu_hours_by_project(runs, far, start, end, now) == {}


def test_month_ranges_and_bad_months() -> None:
    assert costs.month_range("2026-12") == (_at("2026-12-01T00:00:00"), _at("2027-01-01T00:00:00"))
    assert costs.month_range("2026-02")[1] == _at("2026-03-01T00:00:00")
    for bad in ("2026-13", "26-12", "2026-1", "december"):
        with pytest.raises(costs.CostMonthError):
            costs.month_range(bad)


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    asyncio.run(samples.reset_sample_store())
    url = f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}"
    for name, value in (("RUN_STORE_URL", url), ("API_TOKENS", ""), ("OIDC_ISSUER", "")):
        monkeypatch.setattr(settings, name, value)

    async def seed() -> None:
        store = RunStore(url)
        await store.start()
        for project, hours in (("default", 2), ("p_other", 1)):
            await store.save(
                {
                    "execution_id": f"run-{project}",
                    "project_id": project,
                    "status": "completed",
                    "started_at": "2026-12-02T10:00:00+00:00",
                    "ended_at": f"2026-12-02T1{hours}:00:00+00:00",
                    "steps": [_step("model_training", "2026-12-02T10:00:00+00:00", f"2026-12-02T1{hours}:00:00+00:00")],
                }
            )
        await store.close()
        sample_store = samples.SampleStore(url)
        await sample_store.record([{"id": "gpu-box", "status": "online", "usage": GPU}], at=_at("2026-12-02T10:30:00"))
        await sample_store.record(
            [{"id": "cpu-box", "status": "online", "usage": NO_GPU}], at=_at("2026-12-09T10:30:00")
        )
        await sample_store.close()

    asyncio.run(seed())
    monkeypatch.setattr(get_orchestrator(), "run_store", RunStore(url))
    yield TestClient(app)
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    asyncio.run(samples.reset_sample_store())


def test_cost_report_prices_gpu_hours_per_project(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "COMPUTE_GPU_HOUR_RATE", 2.5)
    monkeypatch.setattr(settings, "COMPUTE_CURRENCY", "EUR")
    monkeypatch.setattr(settings, "COMPUTE_MONTHLY_BUDGET", 100.0)
    report = client.get("/api/v1/compute/costs", params={"month": "2026-12"})
    assert report.status_code == 200, report.text
    body = report.json()
    assert body["month"] == "2026-12" and body["currency"] == "EUR" and body["budget"] == 100.0
    assert [(p["project_id"], p["gpu_hours"], p["amount"]) for p in body["by_project"]] == [
        ("default", 2.0, 5.0),
        ("p_other", 1.0, 2.5),
    ]
    assert body["by_project"][0]["project_name"] == "Default"
    assert body["total"] == 7.5 and "2.5 EUR per GPU-hour" in body["basis"]


def test_cost_report_without_rate_or_budget_and_other_months(client: TestClient) -> None:
    body = client.get("/api/v1/compute/costs", params={"month": "2026-12"}).json()
    assert body["total"] == 0 and body["budget"] is None and "no price per GPU-hour" in body["basis"]
    assert [p["gpu_hours"] for p in body["by_project"]] == [2.0, 1.0]
    assert client.get("/api/v1/compute/costs", params={"month": "2026-11"}).json()["by_project"] == []
    assert client.get("/api/v1/compute/costs", params={"month": "2026-13"}).status_code == 422
    assert client.get("/api/v1/compute/costs").json()["month"] == costs.current_month()


def test_the_settings_catalog_lists_the_cost_settings() -> None:
    from backend.core.platform.settings_catalog import settings_catalog

    keys = {f.key for s in settings_catalog() for g in s.groups for f in g.fields}
    assert {"COMPUTE_GPU_HOUR_RATE", "COMPUTE_CURRENCY", "COMPUTE_MONTHLY_BUDGET"} <= keys


def test_steps_on_compute_units_are_priced_by_the_unit_and_shared_gpus_by_their_share(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    start, end = costs.month_range("2026-12")

    def placed(unit: str | None, gpus: int, share: float | None = None) -> dict[str, Any]:
        step = _step("model_training", "2026-12-02T10:00:00+00:00", "2026-12-02T12:00:00+00:00")  # 2 h
        return {**step, "placement": {"machine_id": "box", "unit_id": unit, "gpu_count": gpus, "gpu_share": share}}

    runs = [
        {"project_id": "p_a", "steps": [placed("box/gpu0", 1)]},  # the unit has a rate: 2 h x 3.0
        {"project_id": "p_b", "steps": [placed("box/half", 1, 0.5)]},  # half a GPU, machine rate: 1 GPU-h x 2.0
        {"project_id": "p_c", "steps": [placed(None, 2)]},  # no unit (an older run): 4 GPU-h x 2.0
    ]
    records = costs.usage_records(runs, [], start, end, _at("2026-12-19T00:00:00"))
    by_project = {r["project_id"]: r for r in records}
    assert by_project["p_b"]["gpu_hours"] == 1.0 and by_project["p_a"]["unit_id"] == "box/gpu0"
    amounts = {
        p: costs.record_amount(r, {"box/gpu0": 3.0}, {"box": 2.0}, 1.0) for p, r in by_project.items()
    }
    assert amounts == {"p_a": 6.0, "p_b": 2.0, "p_c": 8.0}
