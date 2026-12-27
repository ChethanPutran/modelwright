"""ISS-0004: jobs outlive the process. Their list view is stored with each run save and read back after a restart."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.common.enums import NodeStatus
from backend.common.job_models import DataCollectionJob
from backend.core.pipeline.engine.job_view import job_summary
from backend.core.pipeline.engine.run_store import RunStore


def _url(path: Path) -> str:
    return f"sqlite+aiosqlite:///{path}"


def _job(project: str = "default", status: str = "running", **config: Any) -> DataCollectionJob:
    job = DataCollectionJob(execution_id=uuid4(), node_id="collect", config={"topic": "rivers", **config})
    job.status = type(job.status)(status)
    job.metadata["project_id"] = project
    return job


def test_summary_masks_credentials_and_names_the_project() -> None:
    from backend.core.pipeline.engine.job_view import _masked

    assert _masked({"api_key": "sk-live-123", "hf_token": "hf_x", "topic": "t", "password": ""}) == {
        "api_key": "***",
        "hf_token": "***",
        "topic": "t",
        "password": "",
    }
    view = job_summary(_job(project="vision"))
    assert view["project_id"] == "vision" and view["name"] == "Data collection: rivers"
    assert view["config"]["topic"] == "rivers"


@pytest.mark.asyncio
async def test_jobs_are_stored_without_config_and_interrupted_on_restart(tmp_path: Path) -> None:
    db = tmp_path / "runs.db"
    store = RunStore(_url(db))
    await store.start()
    running, done, other = _job(), _job(status="completed"), _job(project="vision", status="failed")
    await store.save_jobs([job_summary(j) for j in (running, done, other)])
    with sqlite3.connect(db) as conn:
        records = [r[0] for r in conn.execute("select record from jobs")]
    assert records and all("config" not in r and "rivers" in r for r in records)  # name kept, config not
    await store.close()

    again = RunStore(_url(db))  # a new process: the running job did not finish
    await again.start()
    jobs = {j["job_id"]: j for j in await again.list_jobs("default")}
    assert set(jobs) == {str(running.job_id), str(done.job_id)}
    assert jobs[str(running.job_id)]["status"] == "interrupted" and jobs[str(running.job_id)]["stored"] is True
    assert jobs[str(running.job_id)]["error"] == "Interrupted by a server restart"
    assert jobs[str(done.job_id)]["status"] == "completed" and not jobs[str(done.job_id)].get("error")
    assert [j["job_id"] for j in await again.list_jobs("vision", status="failed")] == [str(other.job_id)]
    assert (await again.get_job(str(other.job_id)))["project_id"] == "vision"
    assert await again.get_job(str(uuid4())) is None
    assert await again.delete(str(running.execution_id)) is False  # no run row, but its jobs go
    assert str(running.job_id) not in {j["job_id"] for j in await again.list_jobs()}
    await again.close()


@pytest.mark.asyncio
async def test_orchestrator_lists_live_jobs_then_stored_ones(tmp_path: Path) -> None:
    from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator

    store = RunStore(_url(tmp_path / "runs.db"))
    await store.start()
    orchestrator = PipelineOrchestrator.__new__(PipelineOrchestrator)
    orchestrator.run_store = store
    live, old = _job(), _job(status="completed")
    stale = job_summary(live) | {"status": "pending"}
    await store.save_jobs([job_summary(old), stale])
    orchestrator._jobs = {live.job_id: live}
    orchestrator.active_executions = {}

    jobs = await orchestrator.list_jobs_with_history(project_id="default")
    assert [j["job_id"] for j in jobs] == [str(live.job_id), str(old.job_id)]  # the live copy wins
    assert jobs[0]["status"] == "running" and "stored" not in jobs[0]
    assert (await orchestrator.job_record(str(old.job_id)))["stored"] is True
    assert await orchestrator.job_record("not-a-uuid") is None

    await orchestrator._persist_jobs([live])
    assert (await store.get_job(str(live.job_id)))["status"] == "running"
    await store.close()


def test_job_route_answers_only_inside_the_project(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.api.routes import general

    records = {"a": {"job_id": "a", "project_id": "vision"}}

    class _Orchestrator:
        async def job_record(self, job_id: str) -> dict[str, Any] | None:
            return records.get(job_id)

        async def list_jobs_with_history(self, status: str | None, limit: int) -> list[dict[str, Any]]:
            return [records["a"]][:limit]

    monkeypatch.setattr("backend.dependencies.controller.get_orchestrator", lambda: _Orchestrator())
    project = {"id": "vision"}
    monkeypatch.setattr(general, "current_project", lambda request: project["id"])
    app = FastAPI()
    app.include_router(general.router)
    client = TestClient(app)
    assert client.get("/jobs/a").json()["job_id"] == "a"
    assert client.get("/jobs").json() == {"total": 1, "jobs": [records["a"]]}
    project["id"] = "default"
    assert client.get("/jobs/a").status_code == 404
    assert client.get("/jobs/missing").status_code == 404


@pytest.mark.asyncio
async def test_a_paused_background_job_is_interrupted_on_restart(tmp_path: Path) -> None:
    db = tmp_path / "runs.db"
    store = RunStore(_url(db))
    await store.start()
    job_id = str(uuid4())
    record = {"job_id": job_id, "job_type": "labeling_suggestions", "status": "paused", "project_id": "default"}
    await store.save_jobs([record])
    await store.close()
    again = RunStore(_url(db))
    await again.start()
    stored = await again.get_job(job_id)
    assert stored is not None and stored["status"] == "interrupted"
    assert stored["error"] == "Interrupted by a server restart"
    await again.close()


@pytest.mark.parametrize(
    ("steps", "status"),
    [
        ([NodeStatus.COMPLETED, NodeStatus.FAILED], "failed"),
        ([NodeStatus.COMPLETED, NodeStatus.PENDING], "cancelled"),
        ([NodeStatus.COMPLETED, NodeStatus.SKIPPED], "completed"),
    ],
)
def test_a_run_known_only_from_its_saved_state_is_not_assumed_completed(steps: list[NodeStatus], status: str) -> None:
    """ISS-0603"""
    from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator

    class _State:
        async def load_state(self, _: Any) -> Any:
            return SimpleNamespace(name="p", nodes=nodes)

    orchestrator = PipelineOrchestrator()
    orchestrator.run_store = None
    nodes = {str(i): SimpleNamespace(status=s) for i, s in enumerate(steps)}
    orchestrator.state_manager = _State()  # type: ignore[assignment]
    assert asyncio.run(orchestrator.get_execution_status(uuid4()))["status"] == status
