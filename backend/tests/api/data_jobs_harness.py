"""A real pipeline orchestrator (``ORCHESTRATION_BACKEND=local``) running on a TestClient's event loop, for the data
jobs (Hub import, labeling suggestions, saving labels) that run as one-step runs since ISS-0200."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.controllers.data_jobs_controller import DataJobsController
from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.stages import data_jobs
from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator
from backend.core.pipeline.engine.state_manager import StateStorage
from backend.core.platform.config import settings
from backend.dependencies import controller as controller_dependencies

TERMINAL = {"completed", "failed", "cancelled", "interrupted"}
UNREACHABLE_REDIS = "redis://127.0.0.1:1/0"  # nothing here may need Redis (local mode)


class MemoryStateStorage(StateStorage):
    """The run state store in memory instead of Redis."""

    def __init__(self) -> None:
        self.values: dict[str, Any] = {}

    async def save(self, key: str, state: dict[str, Any] | list[Any]) -> None:
        self.values[key] = state

    async def load(self, key: str) -> Any:
        return self.values.get(key)

    async def delete(self, key: str) -> None:
        self.values.pop(key, None)

    async def exists(self, key: str) -> bool:
        return key in self.values

    async def list_keys(self, pattern: str) -> list[str]:
        prefix = pattern.rstrip("*")
        return [k for k in self.values if k.startswith(prefix)]


class Harness:
    def __init__(self, client: TestClient, orchestrator: PipelineOrchestrator) -> None:
        self.client = client
        self.orchestrator = orchestrator
        self.jobs = DataJobsController(orchestrator)
        self.records: dict[str, dict[str, Any]] = {}

    def call(self, fn: Any, *args: Any) -> Any:
        portal = self.client.portal
        assert portal is not None
        return portal.call(fn, *args)

    def record(self, job_id: str) -> dict[str, Any] | None:
        record: dict[str, Any] | None = self.call(self.orchestrator.job_record, job_id)
        if record is not None:
            self.records[job_id] = record
        return record

    def wait(self, job_id: str, timeout: float = 60) -> dict[str, Any]:
        """The job's list record once it ended (and its run finished)."""
        deadline = time.monotonic() + timeout
        while True:
            record = self.record(job_id)
            if record is not None and record["status"] in TERMINAL and not self.running(job_id):
                return record
            assert time.monotonic() < deadline, f"job {job_id} did not end: {record}"
            time.sleep(0.05)

    def running(self, job_id: str) -> bool:
        job = self.orchestrator.get_job(_uuid(job_id))
        if job is None or job.execution_id is None:
            return False
        context = self.orchestrator.active_executions.get(job.execution_id)
        return context is not None and context.status in ("running", "paused", "created", "pending")

    def until(self, condition: Any, timeout: float = 10) -> None:
        deadline = time.monotonic() + timeout
        while not condition():
            assert time.monotonic() < deadline, "timed out"
            time.sleep(0.01)

    def job_ids(self, job_type: str) -> list[str]:
        return [str(j.job_id) for j in self.orchestrator._jobs.values() if j.job_type.value == job_type]


def _uuid(value: str) -> Any:
    from uuid import UUID

    return UUID(value)


@contextmanager
def local_orchestrator(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, datasets: DatasetStore
) -> Iterator[Harness]:
    """Start an orchestrator on ``client``'s loop, used by the jobs routes and the data job handlers."""
    monkeypatch.setattr(settings, "ORCHESTRATION_BACKEND", "local")
    monkeypatch.setattr(settings, "REDIS_URL", UNREACHABLE_REDIS)
    monkeypatch.setattr(data_jobs, "dataset_store", lambda: datasets)
    orchestrator = PipelineOrchestrator(num_workers=1)
    orchestrator.state_manager.storage = MemoryStateStorage()
    monkeypatch.setattr(controller_dependencies, "_orchestrator", orchestrator)
    harness = Harness(client, orchestrator)
    harness.call(orchestrator.start)
    try:
        yield harness
    finally:
        harness.call(orchestrator.stop)
