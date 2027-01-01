"""A step whose worker died is requeued, resuming from its latest checkpoint, bounded by the setting.

Uses an in-memory store (no Redis): the worker's reclaim path only needs the store's task and event methods."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from backend.core.pipeline.engine.crash_resume import (
    CRASH_RESUMES_KEY,
    LOST_WORKER_KEY,
    next_attempt,
    plan_crash_resume,
)
from backend.core.pipeline.engine.orchestration import gang
from backend.core.pipeline.engine.orchestration.models import OrchestrationEvent, OrchestrationTask, TaskState
from backend.core.pipeline.engine.orchestration.worker import SharedMemoryWorker
from backend.core.platform.config import settings


class FakeStore:
    consumer_group = "g"

    def __init__(self) -> None:
        self.tasks: dict[UUID, OrchestrationTask] = {}
        self.events: list[OrchestrationEvent] = []
        self.acked: list[str] = []
        self.retries = 0

    async def load_task(self, task_id: UUID) -> OrchestrationTask | None:
        stored = self.tasks.get(task_id)  # a copy, as Redis returns: the worker's changes are not the record's
        return stored.model_copy(deep=True) if stored is not None else None

    async def update_task(self, task: OrchestrationTask) -> None:
        self.tasks[task.task_id] = task

    async def write_if_owner(self, task: OrchestrationTask, expected_token: str | None) -> bool:
        stored = self.tasks.get(task.task_id)
        if stored is not None and stored.lease_token != expected_token:
            return False
        self.tasks[task.task_id] = task.model_copy(deep=True)
        return True

    async def record_event(self, event: OrchestrationEvent) -> None:
        self.events.append(event)

    async def acknowledge_task(self, message_id: str) -> None:
        self.acked.append(message_id)

    async def renew_lease(self, *_: Any) -> None:
        return None

    async def schedule_retry(self, task: OrchestrationTask) -> bool:
        self.retries += 1
        return True


def _training_payload(output: Path, with_resume_field: bool = True) -> dict[str, Any]:
    config: dict[str, Any] = {"output_model_path": str(output)}
    if with_resume_field:
        config["resume_from"] = ""
    return {
        "node_type": "model_training",
        "job": {"kind": "node_proxy", "data": {"job_id": "j1", "config": config, "metadata": {}}},
    }


def _config(payload: dict[str, Any]) -> dict[str, Any]:
    return payload["job"]["data"]["config"]  # type: ignore[no-any-return]


def test_resumes_from_the_latest_checkpoint_and_records_the_attempt(tmp_path: Path) -> None:
    (tmp_path / "checkpoints" / "checkpoint-10").mkdir(parents=True)
    (tmp_path / "checkpoints" / "checkpoint-20").mkdir()
    payload = _training_payload(tmp_path)
    plan = plan_crash_resume(payload, max_attempts=3)
    assert plan is not None and plan.action == "resume" and plan.attempt == 1
    assert _config(payload)["resume_from"] == str(tmp_path)
    record = payload["job"]["data"]["metadata"][CRASH_RESUMES_KEY][0]
    assert record["action"] == "resume" and record["resume_from"] == str(tmp_path)


def test_restarts_when_there_is_no_checkpoint_or_the_step_cannot_resume(tmp_path: Path) -> None:
    assert plan_crash_resume(_training_payload(tmp_path), max_attempts=3).action == "restart"  # type: ignore[union-attr]
    (tmp_path / "checkpoints" / "checkpoint-5").mkdir(parents=True)
    other = _training_payload(tmp_path, with_resume_field=False)
    assert plan_crash_resume(other, max_attempts=3).action == "restart"  # type: ignore[union-attr]
    assert "resume_from" not in _config(other)


def test_gives_up_after_the_maximum_attempts_and_is_off_at_zero(tmp_path: Path) -> None:
    payload = _training_payload(tmp_path)
    assert plan_crash_resume(payload, max_attempts=0) is None
    assert plan_crash_resume(payload, max_attempts=1).action == "restart"  # type: ignore[union-attr]
    third = plan_crash_resume(payload, max_attempts=1)
    assert third is not None and third.action == "give_up" and "lost its worker 1 times" in third.reason


def _reclaim(store: FakeStore, task: OrchestrationTask) -> None:
    worker = SharedMemoryWorker(store=store, worker_id="w2")  # type: ignore[arg-type]
    ran: list[OrchestrationTask] = []

    async def handler(t: OrchestrationTask) -> dict[str, Any]:
        ran.append(t)
        return {"ok": True}

    worker.register_handler("pipeline.node", handler)
    asyncio.run(worker._process_messages([("1-0", {"task": task.model_dump_json()})]))
    store.ran = ran  # type: ignore[attr-defined]


def test_worker_resumes_a_task_left_running_by_a_dead_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "COMPUTE_CRASH_RESUME_MAX_ATTEMPTS", 2)
    (tmp_path / "checkpoints" / "checkpoint-7").mkdir(parents=True)
    task = OrchestrationTask(name="pipeline.node", payload=_training_payload(tmp_path))
    task.mark_running("w1")  # the worker that died
    store = FakeStore()
    store.tasks[task.task_id] = task
    _reclaim(store, task)
    ran = store.ran  # type: ignore[attr-defined]
    assert len(ran) == 1
    assert _config(ran[0].payload)["resume_from"] == str(tmp_path)
    assert next(e.event_type for e in store.events) == "task_crash_resumed"
    assert store.tasks[task.task_id].state == TaskState.SUCCEEDED


def test_worker_fails_a_task_that_keeps_losing_workers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "COMPUTE_CRASH_RESUME_MAX_ATTEMPTS", 1)
    task = OrchestrationTask(name="pipeline.node", payload=_training_payload(tmp_path))
    task.payload["crash_attempts"] = 1
    task.mark_running("w1")
    store = FakeStore()
    store.tasks[task.task_id] = task
    _reclaim(store, task)
    assert store.ran == []  # type: ignore[attr-defined]
    failed = store.tasks[task.task_id]
    assert failed.state == TaskState.FAILED and "lost its worker" in (failed.error or "")
    assert store.acked == ["1-0"]


def test_a_queued_task_is_not_treated_as_a_crash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "COMPUTE_CRASH_RESUME_MAX_ATTEMPTS", 3)
    task = OrchestrationTask(name="pipeline.node", payload=_training_payload(tmp_path))
    store = FakeStore()
    store.tasks[task.task_id] = task
    _reclaim(store, task)
    assert "crash_attempts" not in task.payload


def test_the_default_output_folder_is_the_projects_and_older_flat_folders_are_still_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ISS-0416: a training step writes to models/training/<project>/<job id>; one that ran before project folders
    wrote to models/training/<job id>, which crash resume still finds."""
    from backend.core.pipeline.engine.crash_resume import _default_output_dir

    monkeypatch.setattr(settings, "MODEL_STORAGE_PATH", tmp_path)
    data = {"job_id": "j1", "metadata": {"project_id": "p_0123456789ab"}}
    assert _default_output_dir(data) == tmp_path / "training" / "p_0123456789ab" / "j1"
    assert _default_output_dir({"job_id": "j1"}) == tmp_path / "training" / "default" / "j1"
    (tmp_path / "training" / "j1").mkdir(parents=True)
    assert _default_output_dir(data) == tmp_path / "training" / "j1"


def test_a_rank_of_a_multi_node_step_is_given_up_not_resumed_alone(tmp_path: Path) -> None:
    (tmp_path / "checkpoints" / "checkpoint-7").mkdir(parents=True)  # resumable on its own, but its gang is gone
    payload = _training_payload(tmp_path)
    payload[gang.GANG_PAYLOAD_KEY] = gang.GangMember("g1", 1, 2).payload()
    task = OrchestrationTask(name="pipeline.node", payload=payload)
    task.lease_token = "left-by-the-dead-worker"
    task.mark_running("w1")
    store = FakeStore()
    store.tasks[task.task_id] = task
    _reclaim(store, task)
    assert store.ran == []  # type: ignore[attr-defined]
    failed = store.tasks[task.task_id]
    assert failed.state == TaskState.FAILED and (failed.error or "").startswith(gang.RANK_LOST_ERROR)
    assert store.acked == ["1-0"]
    assert [e.event_type for e in store.events] == ["task_crash_gave_up"]


def test_a_task_that_replaces_a_lost_units_one_resumes_on_the_worker_that_takes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ISS-0717: the checkpoint is looked for where the step runs next, and the attempts keep counting."""
    monkeypatch.setattr(settings, "COMPUTE_CRASH_RESUME_MAX_ATTEMPTS", 2)
    (tmp_path / "checkpoints" / "checkpoint-7").mkdir(parents=True)
    lost = _training_payload(tmp_path)
    lost["crash_attempts"] = 1
    payload = {"node_type": "model_training", **next_attempt(lost), LOST_WORKER_KEY: True}
    task = OrchestrationTask(name="pipeline.node", payload=payload)
    store = FakeStore()
    store.tasks[task.task_id] = task
    _reclaim(store, task)
    ran = store.ran  # type: ignore[attr-defined]
    assert _config(ran[0].payload)["resume_from"] == str(tmp_path) and ran[0].payload["crash_attempts"] == 2
    assert LOST_WORKER_KEY not in store.tasks[task.task_id].payload
    assert _config(lost)["resume_from"] == ""  # the lost task's payload is left as it was

    again = OrchestrationTask(name="pipeline.node", payload={**next_attempt(ran[0].payload), LOST_WORKER_KEY: True})
    store.tasks[again.task_id] = again
    _reclaim(store, again)
    assert store.ran == []  # type: ignore[attr-defined]
    assert store.tasks[again.task_id].state == TaskState.FAILED
