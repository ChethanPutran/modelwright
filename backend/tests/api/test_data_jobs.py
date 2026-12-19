"""The data jobs (Hub import, labeling suggestions, saving labels) run as orchestrator job types (ISS-0200): one-step
runs listed on the Jobs screen, stopped and paused through the run controls, failed cleanly by a restart, and run on
shared-memory workers. Suggestions and saving labels also run through the orchestrator in ``test_labeling.py``."""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from fastapi import Depends, FastAPI, Request, Response
from fastapi.testclient import TestClient

from backend.api.project_scope import job_in_project
from backend.api.routes import data_sources as data_source_routes
from backend.api.routes import general
from backend.api.routes import labeling as labeling_routes
from backend.common.enums import NodeType
from backend.common.job_models import DatasetImportJob
from backend.core.engines.datasets.data_job_configs import HubImportConfig
from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.data_sources import DataSourceService, get_data_source_store, reset_data_source_store
from backend.core.features.labeling import jobs as labeling_jobs
from backend.core.features.labeling import reset_labeling_store
from backend.core.features.stages import data_jobs
from backend.core.pipeline.engine.handlers.registry import build_node_handlers
from backend.core.pipeline.engine.run_store import INTERRUPTED, INTERRUPTED_ERROR, RunStore
from backend.core.pipeline.engine.scheduler import DEFAULT_MEMORY_GB
from backend.core.pipeline.engine.stage_catalog import stage_catalog
from backend.core.platform.config import settings
from backend.core.tenancy.identity.store import Principal
from backend.dependencies.data import get_data_jobs, get_data_source_service, get_dataset_store

from .data_jobs_harness import local_orchestrator
from .test_data_sources import REF, FakeHub
from .test_labeling import _create, _images_dataset, _label

IMPORTS = "/api/v1/data-sources/huggingface/imports"
TASKS = "/api/v1/labeling-tasks"
DATA_JOB_TYPES = ("dataset_import", "labeling_suggestions", "labeling_dataset_version")


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    asyncio.run(reset_data_source_store())
    asyncio.run(reset_labeling_store())
    url = f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}"
    monkeypatch.setattr(settings, "RUN_STORE_URL", url)
    monkeypatch.setattr(settings, "RUNTIME_PATH", tmp_path)
    datasets = DatasetStore(tmp_path / "uploads", 2**26)
    fake = FakeHub()

    @asynccontextmanager
    async def http(token: str | None = None) -> AsyncIterator[FakeHub]:
        yield fake

    async def no_secret(project_id: str, name: str, reader: str) -> str:
        raise PermissionError("no secrets here")

    monkeypatch.setattr(data_jobs, "hub_http", http)
    app = FastAPI(dependencies=[Depends(job_in_project)])

    @app.middleware("http")
    async def caller(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request.state.project_id = request.headers.get("X-Project-Id") or "default"
        user = request.headers.get("X-User") or "asha"
        request.state.principal = Principal(subject=user, name=user.title(), role="admin", via="token", user_id=user)
        return await call_next(request)

    for router in (general.router, data_source_routes.router, labeling_routes.router):
        app.include_router(router, prefix="/api/v1")
    app.dependency_overrides[get_dataset_store] = lambda: datasets
    with TestClient(app) as client, local_orchestrator(client, monkeypatch, datasets) as harness:
        service = DataSourceService(get_data_source_store(), datasets, harness.jobs, http, no_secret)
        app.dependency_overrides[get_data_source_service] = lambda: service
        app.dependency_overrides[get_data_jobs] = lambda: harness.jobs
        yield {"client": client, "harness": harness, "fake": fake, "store": datasets, "tmp": tmp_path, "url": url}
    asyncio.run(reset_data_source_store())
    asyncio.run(reset_labeling_store())


def test_the_data_jobs_are_internal_job_types_with_handlers_and_a_memory_reservation() -> None:
    handlers = build_node_handlers()
    assert set(DATA_JOB_TYPES) <= set(handlers) and set(DATA_JOB_TYPES) <= set(DEFAULT_MEMORY_GB)
    assert not handlers["dataset_import"].can_pause and handlers["labeling_dataset_version"].can_pause
    assert all(handlers[t].cooperative_stop for t in DATA_JOB_TYPES)
    stage_ids = {s["id"] for s in stage_catalog()}
    assert not stage_ids & set(DATA_JOB_TYPES)  # not in the builder


def test_an_import_is_a_one_step_run_on_the_jobs_screen_scoped_to_its_project(env: dict[str, Any]) -> None:
    client, harness = env["client"], env["harness"]
    accepted = client.post(IMPORTS, json={"ref": REF, "splits": ["train"], "name": "aptos"})
    assert accepted.status_code == 202, accepted.text
    job_id, execution_id = accepted.json()["job_id"], accepted.json()["execution_id"]
    assert execution_id  # a real run now, not a background task
    record = harness.wait(job_id)
    assert record["status"] == "completed" and record["execution_id"] == execution_id
    assert record["name"] == f"Import {REF}" and record["job_type"] == "dataset_import"
    assert record["metrics"]["dataset_version"] == "v1"
    listed = client.get("/api/v1/jobs").json()
    assert job_id in {j["job_id"] for j in listed["jobs"]}
    assert client.get(f"/api/v1/jobs/{job_id}", headers={"X-Project-Id": "other"}).status_code == 404
    assert client.post(f"/api/v1/jobs/{job_id}/stop", headers={"X-Project-Id": "other"}).status_code == 404
    rows = harness.call(get_data_source_store().imports, "default")
    assert [(r.status, r.job_id) for r in rows] == [("completed", job_id)]


def test_an_import_refuses_pause_and_stops_through_the_jobs_route(env: dict[str, Any]) -> None:
    client, harness, fake = env["client"], env["harness"], env["fake"]
    fake.download_steps = 100_000
    job_id = client.post(IMPORTS, json={"ref": REF, "splits": []}).json()["job_id"]
    harness.until(lambda: bool(fake.downloads))
    paused = client.post(f"/api/v1/jobs/{job_id}/pause")
    assert paused.status_code == 400 and "cannot be paused" in paused.json()["detail"]
    assert client.post(f"/api/v1/jobs/{job_id}/stop").status_code == 200
    record = harness.wait(job_id)
    assert record["status"] == "cancelled"
    assert not any((env["store"].root / ".imports").glob("*/*"))
    assert [r.status for r in harness.call(get_data_source_store().imports, "default")] == ["cancelled"]


def _slow_build(steps: int, reached: list[int]) -> Callable[..., dict[str, Any]]:
    """Stands in for versions.build_version: reports after every step from its worker thread."""

    def build(store: Any, meta: Any, chosen: Any, stored: Any, boxes: Any, provenance: Any, report: Any) -> Any:
        for step in range(steps):
            report(100 * step / steps, f"step {step}")
            reached.append(step)
            time.sleep(0.01)
        return {"id": "ds_new", "name": meta["name"], "version": "v2"}

    return build


def _labelled_task(env: dict[str, Any]) -> str:
    task = _create(env, _images_dataset(env)).json()
    item = env["client"].get(f"{TASKS}/{task['id']}/queue").json()["items"][0]["item_id"]
    assert _label(env, task["id"], item, "cat", "asha").status_code in (200, 201)
    return str(task["id"])


def test_saving_labels_pauses_resumes_and_stops_through_the_run_controls(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, harness = env["client"], env["harness"]
    reached: list[int] = []
    monkeypatch.setattr(labeling_jobs.versions, "build_version", _slow_build(80, reached))
    task_id = _labelled_task(env)
    job_id = client.post(f"{TASKS}/{task_id}/dataset-versions", json={"note": "", "resolve_disagreements": "exclude"})
    job_id = job_id.json()["job_id"]
    harness.until(lambda: len(reached) > 2)
    assert client.post(f"/api/v1/jobs/{job_id}/pause").status_code == 200
    time.sleep(0.5)
    held = len(reached)
    time.sleep(0.5)
    assert len(reached) == held < 80  # no step while paused
    assert client.post(f"/api/v1/jobs/{job_id}/resume").status_code == 200
    record = harness.wait(job_id)
    assert record["status"] == "completed" and len(reached) == 80 and record["metrics"]["items"] == 1

    reached.clear()
    second = client.post(f"{TASKS}/{task_id}/dataset-versions", json={"note": "", "resolve_disagreements": "first"})
    second_id = second.json()["job_id"]
    harness.until(lambda: len(reached) > 2)
    assert client.post(f"/api/v1/jobs/{second_id}/pause").status_code == 200
    assert client.post(f"/api/v1/jobs/{second_id}/stop").status_code == 200  # a paused job still stops
    assert harness.wait(second_id)["status"] == "cancelled" and len(reached) < 80


def test_a_restart_marks_a_running_import_interrupted_and_fails_its_import_row(env: dict[str, Any]) -> None:
    client, harness, fake = env["client"], env["harness"], env["fake"]
    fake.download_steps = 100_000
    job_id = client.post(IMPORTS, json={"ref": REF, "splits": []}).json()["job_id"]
    harness.until(lambda: bool(fake.downloads))
    run_store = harness.orchestrator.run_store
    assert run_store is not None
    harness.until(lambda: (harness.call(run_store.get_job, job_id) or {}).get("status") in ("pending", "running"))

    # What the next server process does at start: the run store, then the lifespan's fail_unfinished.
    restarted = RunStore(env["url"])
    try:
        assert harness.call(restarted.start) >= 1  # the import's run
        stored = harness.call(restarted.get_job, job_id)
        assert stored["status"] == INTERRUPTED and stored["error"] == INTERRUPTED_ERROR
    finally:
        harness.call(restarted.close)
    assert harness.call(get_data_source_store().fail_unfinished) == 1
    assert [r.status for r in harness.call(get_data_source_store().imports, "default")] == ["failed"]
    client.post(f"/api/v1/jobs/{job_id}/stop")
    harness.wait(job_id)


# ---------------------------------------------------------------------------- shared-memory workers

REDIS_URL = os.environ.get("REDIS_TEST_URL", "redis://localhost:6379/15")


@pytest.fixture
def redis_db() -> Iterator[str]:
    import redis

    try:
        redis.Redis.from_url(REDIS_URL, socket_connect_timeout=1).ping()
    except Exception:
        pytest.skip(f"Redis not reachable at {REDIS_URL}")
    client = redis.Redis.from_url(REDIS_URL)
    keys = list(client.scan_iter(match="shared-memory:*"))
    if keys:
        client.delete(*keys)
    yield REDIS_URL
    keys = list(client.scan_iter(match="shared-memory:*"))
    if keys:
        client.delete(*keys)
    client.close()


@pytest.mark.asyncio
async def test_an_import_runs_on_a_shared_memory_worker(
    redis_db: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.pipeline.engine.orchestration.pipeline_bridge import (
        NODE_TASK_NAME,
        SharedMemoryNodeDispatcher,
        make_node_task_handler,
    )
    from backend.core.pipeline.engine.orchestration.shared_memory import SharedMemoryStore
    from backend.core.pipeline.engine.orchestration.worker import SharedMemoryWorker

    await reset_data_source_store()
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    datasets = DatasetStore(tmp_path / "uploads", 2**26)
    fake = FakeHub()

    @asynccontextmanager
    async def http(token: str | None = None) -> AsyncIterator[FakeHub]:
        yield fake

    monkeypatch.setattr(data_jobs, "hub_http", http)
    monkeypatch.setattr(data_jobs, "dataset_store", lambda: datasets)
    row = await get_data_source_store().start_import("default", "huggingface", REF, None, [], "job")
    config = HubImportConfig(project_id="default", ref=REF, name="aptos", import_id=row.id)

    worker = SharedMemoryWorker(
        store=SharedMemoryStore(redis_db), worker_id="data-worker", heartbeat_interval_seconds=1
    )
    handlers = {NodeType.DATASET_IMPORT.value: data_jobs.DatasetImportHandler()}
    worker.register_handler(NODE_TASK_NAME, make_node_task_handler(handlers))
    worker_task = asyncio.create_task(worker.start())
    dispatcher = SharedMemoryNodeDispatcher(redis_url=redis_db, poll_interval_seconds=0.1)
    await dispatcher.start()
    try:
        job = DatasetImportJob(config=config)
        job.node_id = "import"
        job.metadata["project_id"] = "default"
        result = await asyncio.wait_for(dispatcher.dispatch(NodeType.DATASET_IMPORT.value, job), 30)
    finally:
        await dispatcher.stop()
        await worker.stop()
        try:
            await asyncio.wait_for(worker_task, timeout=5)
        except (TimeoutError, asyncio.CancelledError):
            worker_task.cancel()
    assert result["success"] and result["dataset_version"] == "v1"
    assert datasets.get(result["dataset_id"])["imported_from"]["ref"] == REF
    assert job.result is not None and job.result["dataset_id"] == result["dataset_id"]  # synced back to the API's job
    assert [r.status for r in await get_data_source_store().imports("default")] == ["completed"]
    await reset_data_source_store()
