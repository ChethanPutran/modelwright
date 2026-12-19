"""Background jobs (Hub import, labeling) can be stopped, and paused when their work allows it, from the Jobs API
(ISS-0151)."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi import FastAPI, Request, Response
from fastapi.testclient import TestClient

from backend.api.routes import general
from backend.core.platform.background_jobs import BackgroundJobs, JobControlError, Progress
from backend.dependencies import data as data_dependencies

STEP_SECONDS = 0.02


def _thread_work(steps: int, reached: list[int]) -> Callable[[Progress], Any]:
    """Work in a worker thread that reports after every step and records how far it got."""

    async def work(progress: Progress) -> dict[str, Any]:
        def run() -> dict[str, Any]:
            for step in range(steps):
                progress.update(100 * step / steps, f"step {step}")
                reached.append(step)
                time.sleep(STEP_SECONDS)
            return {"summary": "done", "steps": steps}

        return await asyncio.to_thread(run)

    return work


async def _until(condition: Callable[[], bool], timeout: float = 10) -> None:
    ends = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < ends, "timed out"
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_stop_cancels_a_running_job_at_its_next_report() -> None:
    records: dict[str, dict[str, Any]] = {}

    async def sink(record: dict[str, Any]) -> None:
        records[record["job_id"]] = record

    jobs, reached = BackgroundJobs(sink), []
    ended: list[str] = []

    async def on_end(status: str, result: dict[str, Any] | None, error: str | None) -> None:
        ended.append(status)

    job_id = await jobs.start("dataset_import", "Import x", "default", None, _thread_work(10_000, reached), on_end)
    await _until(lambda: len(reached) > 2)
    with pytest.raises(KeyError):
        await jobs.control(job_id, "stop", "other-project")
    assert (await jobs.control(job_id, "stop", "default"))["state"] == "stopping"
    await jobs.wait(job_id)
    assert records[job_id]["status"] == "cancelled" and ended == ["cancelled"] and len(reached) < 10_000
    with pytest.raises(KeyError):
        await jobs.control(job_id, "stop", "default")  # ended: no longer running here


@pytest.mark.asyncio
async def test_a_pausable_job_waits_while_paused_and_finishes_after_resume() -> None:
    records: dict[str, dict[str, Any]] = {}

    async def sink(record: dict[str, Any]) -> None:
        records[record["job_id"]] = dict(record)

    jobs, reached = BackgroundJobs(sink), []
    job_id = await jobs.start(
        "labeling_suggestions", "Score", "default", None, _thread_work(60, reached), pausable=True
    )
    await _until(lambda: len(reached) > 2)
    assert (await jobs.control(job_id, "pause", "default"))["state"] == "paused"
    assert records[job_id]["status"] == "paused"
    await asyncio.sleep(0.1)
    held = len(reached)
    await asyncio.sleep(0.2)
    assert len(reached) == held  # no step while paused
    assert (await jobs.control(job_id, "resume", "default"))["state"] == "running"
    await jobs.wait(job_id)
    assert records[job_id]["status"] == "completed" and len(reached) == 60


@pytest.mark.asyncio
async def test_a_paused_job_still_stops_and_shutdown_wakes_it() -> None:
    jobs, reached = BackgroundJobs(), []
    job_id = await jobs.start(
        "labeling_dataset_version", "Save", "default", None, _thread_work(500, reached), pausable=True
    )
    await _until(lambda: len(reached) > 1)
    await jobs.control(job_id, "pause", "default")
    await jobs.shutdown()
    assert job_id not in jobs.running() and len(reached) < 500


@pytest.mark.asyncio
async def test_a_job_that_cannot_pause_says_so() -> None:
    jobs, reached = BackgroundJobs(), []
    job_id = await jobs.start("dataset_import", "Import", "default", None, _thread_work(500, reached))
    with pytest.raises(JobControlError, match="cannot be paused"):
        await jobs.control(job_id, "pause", "default")
    await jobs.control(job_id, "stop", "default")
    await jobs.wait(job_id)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, BackgroundJobs]]:
    jobs = BackgroundJobs()
    monkeypatch.setattr(data_dependencies, "_jobs", jobs)
    app = FastAPI()

    @app.middleware("http")
    async def project(request: Request, call_next: Callable[[Request], Any]) -> Response:
        request.state.project_id = request.headers.get("X-Project-Id") or "default"
        response: Response = await call_next(request)
        return response

    app.include_router(general.router, prefix="/api/v1")
    with TestClient(app) as test_client:
        yield test_client, jobs


def test_the_jobs_route_stops_and_refuses_to_pause_a_background_job(client: tuple[TestClient, BackgroundJobs]) -> None:
    test_client, jobs = client
    started = threading.Event()
    job_ids: list[str] = []

    async def start() -> None:
        async def work(progress: Progress) -> dict[str, Any]:
            while True:
                started.set()
                progress.update(1, "waiting")
                await asyncio.sleep(STEP_SECONDS)

        job_ids.append(await jobs.start("dataset_import", "Import", "default", None, work))

    portal = test_client.portal
    assert portal is not None
    portal.call(start)
    assert started.wait(5)
    job_id = job_ids[0]
    assert test_client.post(f"/api/v1/jobs/{job_id}/pause").status_code == 400
    assert test_client.post(f"/api/v1/jobs/{job_id}/stop", headers={"X-Project-Id": "other"}).status_code == 404
    stopped = test_client.post(f"/api/v1/jobs/{job_id}/stop")
    assert stopped.status_code == 200 and stopped.json()["state"] == "stopping"
    portal.call(jobs.wait, job_id)
    assert job_id not in jobs.running()
