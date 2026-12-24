"""The run list's run number ("#12") and headline metric ("acc 0.851"), shown by the Runs screen."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from backend.core.pipeline.engine.metric_series import headline_metric
from backend.core.pipeline.engine.run_store import RunStore, pipeline_kind, run_kinds


def _run(execution_id: str, started: str, number: int | None, project: str = "p1", **extra: Any) -> dict[str, Any]:
    return {
        "execution_id": execution_id,
        "pipeline_name": "retina-classifier",
        "project_id": project,
        "run_number": number,
        "status": "completed",
        "started_at": started,
        "steps": [],
        **extra,
    }


def test_headline_metric_prefers_accuracy_in_the_last_step_that_charted() -> None:
    steps = [
        {"node_id": "pre", "metric_series": []},
        {
            "node_id": "train",
            "metric_series": [
                {"step": 1, "train_loss": 1.2, "val_loss": 1.1, "val_accuracy": 0.6},
                {"step": 2, "train_loss": 0.9, "val_loss": 0.8, "val_accuracy": 0.851},
            ],
        },
        {"node_id": "deploy"},
    ]
    assert headline_metric(steps) == {"name": "val_accuracy", "label": "acc", "value": 0.851}
    assert headline_metric([{"metric_series": [{"step": 1, "train_loss": 0.5}]}]) == {
        "name": "train_loss",
        "label": "loss",
        "value": 0.5,
    }
    assert headline_metric([{"node_id": "a"}]) is None


@pytest.mark.asyncio
async def test_run_numbers_are_per_project_and_continue_after_the_highest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator

    store = RunStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    await store.start()
    await store.save(_run("a", "2026-12-17T10:00:00+00:00", 11))
    await store.save(_run("b", "2026-12-16T10:00:00+00:00", 7))
    await store.save(_run("c", "2026-12-16T10:00:00+00:00", 40, project="p2"))
    await store.save(_run("d", "2026-12-15T10:00:00+00:00", None))  # a run from before run numbers
    assert await store.max_run_number("p1") == 11
    assert await store.max_run_number("empty") == 0

    orchestrator = PipelineOrchestrator.__new__(PipelineOrchestrator)
    orchestrator.run_store = store
    orchestrator.active_executions = {}
    assert await orchestrator._next_run_number("p1") == 12
    assert await orchestrator._next_run_number("p2") == 41

    series = [{"step": 1, "val_accuracy": 0.851}]
    await store.save(_run("e", "2026-12-18T10:00:00+00:00", 12, steps=[{"node_id": "t", "metric_series": series}]))
    monkeypatch.setattr(orchestrator, "list_executions", lambda limit=20, project_id=None: [])
    runs = await orchestrator.list_executions_with_history(10, project_id="p1")
    assert [(r["execution_id"], r["run_number"]) for r in runs] == [("e", 12), ("a", 11), ("b", 7), ("d", None)]
    assert runs[0]["headline_metric"] == {"name": "val_accuracy", "label": "acc", "value": 0.851}
    assert runs[1]["headline_metric"] is None
    assert runs[0]["pipeline_kind"] == "model"
    assert runs[0]["run_kinds"] == ["other"]  # a step without a type
    await store.close()


def test_a_run_of_data_steps_only_is_a_data_pipeline() -> None:
    assert pipeline_kind([{"type": "data_ingestion"}, {"type": "data_processing"}]) == "data"
    assert pipeline_kind([{"type": "data_processing"}, {"type": "model_training"}]) == "model"
    assert pipeline_kind([]) == "model"


def test_a_run_lists_the_kinds_of_work_its_steps_do_in_pipeline_order() -> None:
    """The Runs screen's kind filter: node types of a run, and the Builder's stage ids of a run refused at start."""
    steps = [{"type": "model_deployment"}, {"type": "data_processing"}, {"type": "model_training"}, {"type": "release"}]
    assert run_kinds(steps) == ["data", "train", "release", "deploy"]
    assert run_kinds([{"type": "evaluation"}, {"type": "optimization"}, {"type": "batch_inference"}]) == [
        "evaluate",
        "optimize",
        "inference",
    ]
    assert run_kinds([{"type": "custom"}, {"type": "finetuning"}]) == ["train", "other"]
    assert run_kinds([]) == []


@pytest.mark.asyncio
async def test_the_run_list_is_read_a_page_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``offset`` skips the newest runs, so a screen can ask for the next page and get only runs it has not seen."""
    from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator

    store = RunStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    await store.start()
    for day in range(1, 8):  # seven runs, run number 1 the oldest
        await store.save(_run(f"r{day}", f"2026-12-{day:02d}T10:00:00+00:00", day))
    orchestrator = PipelineOrchestrator.__new__(PipelineOrchestrator)
    orchestrator.run_store = store
    orchestrator.active_executions = {}
    monkeypatch.setattr(orchestrator, "list_executions", lambda limit=20, project_id=None: [])

    async def page(limit: int, offset: int) -> list[str]:
        runs = await orchestrator.list_executions_with_history(limit, project_id="p1", offset=offset)
        return [r["execution_id"] for r in runs]

    assert await page(3, 0) == ["r7", "r6", "r5"]
    assert await page(3, 3) == ["r4", "r3", "r2"]
    assert await page(3, 6) == ["r1"]  # the last page is short: there is nothing further
    assert await page(3, 9) == []
    await store.close()
