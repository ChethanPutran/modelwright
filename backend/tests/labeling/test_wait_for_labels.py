"""The Wait for labels step: it holds the run until people have labeled, then writes the dataset version (D29 §11)."""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

import pytest
from api.test_data_jobs import env  # noqa: F401 (a fixture)

from backend.api.routes import pipeline as pipeline_routes
from backend.common.enums import NodeType
from backend.core.engines.runs.models import NodeConfig, Pipeline, PipelineNode
from backend.core.features.stages import data_jobs
from backend.core.pipeline.engine.executor import PipelineExecutor
from backend.core.pipeline.engine.scheduler import node_requirements

from .test_labeling import _create, _images_dataset, _label

TASKS = "/api/v1/labeling-tasks"
RUNS = "/api/v1/pipelines"


def _start(env: dict[str, Any], config: dict[str, Any]) -> str:
    node = {"id": "wait", "name": "Wait for labels", "type": "wait_for_labels", "config": config}
    body = {"config": {"pipeline_json": {"name": "w", "nodes": [node], "edges": []}}}
    response = env["client"].post(f"{RUNS}/execute", json=body)
    assert response.status_code == 200, response.text
    return str(response.json()["execution_id"])


def _run(env: dict[str, Any], execution_id: str) -> dict[str, Any]:
    return dict(env["client"].get(f"{RUNS}/executions/{execution_id}/status").json())


def _said(env: dict[str, Any], execution_id: str) -> str:
    return str(env["client"].get(f"{RUNS}/executions/{execution_id}/logs").json())


def _label_next(env: dict[str, Any], task_id: str) -> None:
    queue = env["client"].get(f"{TASKS}/{task_id}/queue").json()["items"]  # labeled items are listed too
    item = next(i["item_id"] for i in queue if i["state"] != "labelled")
    assert _label(env, task_id, item, "cat", "asha").status_code in (200, 201)


def test_the_step_holds_the_run_until_the_items_are_labeled(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data_jobs, "LABEL_POLL_SECONDS", 0.05)
    env["client"].app.include_router(pipeline_routes.router, prefix="/api/v1")
    task = _create(env, _images_dataset(env)).json()
    execution_id = _start(env, {"task_id": task["id"], "wait_until": "new_labels", "new_labels": 2})
    harness = env["harness"]
    harness.until(lambda: "0 of 2" in _said(env, execution_id))
    _label_next(env, task["id"])
    harness.until(lambda: "1 of 2" in _said(env, execution_id))
    assert _run(env, execution_id)["status"] == "running"
    _label_next(env, task["id"])
    harness.until(lambda: _run(env, execution_id)["status"] == "completed", timeout=30)
    versions = [m["produced_by_labeling"] for m in env["store"].list("default") if "produced_by_labeling" in m]
    assert [(v["task_id"], v["labeled"]) for v in versions] == [(task["id"], 2)]  # the next version of the dataset

    second = _start(env, {"task_id": task["id"], "wait_until": "new_labels", "new_labels": 2})
    harness.until(lambda: "2 of 4" in _said(env, second))  # counts from what the last version had
    assert env["client"].post(f"{RUNS}/executions/{second}/stop").status_code == 200
    harness.until(lambda: _run(env, second)["status"] == "cancelled")


def test_a_waiting_step_takes_no_memory_or_cpu() -> None:
    node = PipelineNode(id="w", name="w", type=NodeType.WAIT_FOR_LABELS, config=NodeConfig(parameters={}))
    assert node_requirements(node) == (0.0, 0.0)


@pytest.mark.asyncio
async def test_a_waiting_step_runs_here_with_no_free_worker_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every round of a repeat waits in this process, never on a worker, however busy the slots are."""

    class _State:
        async def save_state(self, execution_id: Any, pipeline: Any) -> None:
            pass

    class _Dispatcher:
        async def dispatch(self, node_type: str, job: Any) -> dict[str, Any]:
            raise AssertionError("a waiting step must not go to a worker")

    ran: list[str] = []

    async def handler(job: Any) -> dict[str, Any]:
        ran.append(job.node_id)
        return {}

    for remote in (False, True):
        pipeline = Pipeline(name="p")
        pipeline.add_node(PipelineNode(id="w", name="w", type=NodeType.WAIT_FOR_LABELS, config=NodeConfig()))
        executor = PipelineExecutor(state_manager=_State())
        executor.register_node_handler(NodeType.WAIT_FOR_LABELS.value, handler)
        if remote:
            executor.set_node_dispatcher(_Dispatcher())
        monkeypatch.setattr(executor, "_free_slots", lambda: 0)
        summary = await asyncio.wait_for(executor.execute_pipeline(pipeline, uuid4(), {"cpu": 1, "memory": 1}), 10)
        assert summary["status"] == "completed"
    assert ran == ["w", "w"]
