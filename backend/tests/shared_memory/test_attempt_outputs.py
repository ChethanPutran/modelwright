"""Two attempts of a step never upload to the same artifact keys (ISS-0709)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

from backend.core.pipeline.engine.orchestration import pipeline_bridge
from backend.core.pipeline.engine.orchestration.models import OrchestrationTask
from backend.core.platform.storage.step_artifacts import ATTEMPT_KEY, upload_outputs


class Store:
    def put(self, local: Path, prefix: str) -> str:
        return f"s3://bucket/{prefix}"


def test_each_attempt_of_a_step_uploads_under_its_own_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    uploads: list[str] = []
    step = {"job_id": uuid4(), "execution_id": "run-1", "node_id": "train"}

    class Handler:
        async def execute(self, job: Any) -> dict[str, Any]:
            uploads.append(upload_outputs(job, {"model_path": str(model)}, Store())["model_path"])  # type: ignore[arg-type]
            return {}

    monkeypatch.setattr(
        pipeline_bridge, "deserialize_job", lambda payload: SimpleNamespace(**step, config={}, metadata={})
    )
    monkeypatch.setattr(pipeline_bridge, "serialize_job", lambda job: {})
    run = pipeline_bridge.make_node_task_handler({"model_training": Handler()})
    for token in ("a" * 32, "b" * 32):
        task = OrchestrationTask(name="node", payload={"node_type": "model_training", "job": {}}, lease_token=token)
        asyncio.run(run(task))

    assert uploads == [
        f"s3://bucket/runs/run-1/train/attempt-{'a' * 12}/model_path",
        f"s3://bucket/runs/run-1/train/attempt-{'b' * 12}/model_path",
    ]


def test_a_step_run_by_the_api_keeps_the_plain_key(tmp_path: Path) -> None:
    job = SimpleNamespace(job_id=uuid4(), execution_id="run-1", node_id="train", metadata={})
    assert ATTEMPT_KEY not in job.metadata
    uploaded = upload_outputs(job, {"model_path": str(tmp_path)}, Store())  # type: ignore[arg-type]
    assert uploaded == {"model_path": "s3://bucket/runs/run-1/train/model_path"}
