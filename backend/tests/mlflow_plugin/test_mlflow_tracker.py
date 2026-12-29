"""The MLflow tracker against a real store in a folder: what a finished run looks like there."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from backend.core.platform.config import settings
from backend.core.platform.settings_catalog import settings_catalog
from backend.core.platform.trackers import TRACKERS

if TYPE_CHECKING:
    from mlflow import MlflowClient

pytest.importorskip("mlflow", reason="the mlflow plugin's packages are not installed")

STARTED, ENDED = "2026-12-29T10:00:00+00:00", "2026-12-29T10:05:00+00:00"


def _step(node_id: str, status: str = "completed", **more: Any) -> dict[str, Any]:
    started = {} if status == "pending" else {"started_at": STARTED, "ended_at": ENDED}
    return {"node_id": node_id, "name": node_id.title(), "type": node_id, "status": status, **started, **more}


def _finished(project: str = "eyes", status: str = "completed") -> dict[str, Any]:
    train = _step(
        "train",
        settings={"learning_rate": 0.01, "lora": {"rank": 8}, "note": None, "many": {f"k{i}": i for i in range(150)}},
        metrics={"val_loss": 0.4, "ok": True, "bad": float("nan")},
        metric_series=[{"step": 10, "val_loss": 0.5}, {"step": 20, "val_loss": 0.45}],
        train_seconds=12.5,
        outputs={"model_path": "/var/models/m1"},
    )
    return {
        "execution_id": "run-1", "pipeline_name": "Retina", "project_id": project, "run_number": 3, "status": status,
        "started_at": STARTED, "ended_at": ENDED, "error": None, "environment": {"code_version": "abc"},
        "steps": [train, _step("deploy", "pending")],
    }  # fmt: skip


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(settings, "MLFLOW_TRACKING_URI", str(tmp_path / "mlruns"))
    return tmp_path / "mlruns"


def _open(folder: Path) -> MlflowClient:
    from mlflow import MlflowClient

    return MlflowClient(tracking_uri=f"sqlite:///{folder / 'mlflow.db'}")


def _runs(client: MlflowClient, project: str = "eyes") -> tuple[Any, list[Any]]:
    """(the pipeline runs' newest, its step runs) of a project's experiment."""
    experiment = client.get_experiment_by_name(f"modelwright/{project}")
    assert experiment is not None
    found = list(client.search_runs([experiment.experiment_id]))
    parent = next(r for r in found if "mlflow.parentRunId" not in r.data.tags)
    return parent, [r for r in found if r.data.tags.get("mlflow.parentRunId") == parent.info.run_id]


def test_a_run_and_its_steps_are_copied(folder: Path) -> None:
    TRACKERS["mlflow"].log_run(_finished())
    client = _open(folder)
    parent, steps = _runs(client)
    assert parent.info.run_name == "Retina #3" and parent.info.status == "FINISHED"
    assert parent.info.end_time - parent.info.start_time == 300_000
    assert parent.data.tags["modelwright.execution_id"] == "run-1"
    [train] = steps  # the step that never started is not there
    assert train.data.params["learning_rate"] == "0.01" and train.data.params["lora.rank"] == "8"
    assert "note" not in train.data.params and len(train.data.params) == 152
    assert train.data.metrics == {"val_loss": 0.45, "final_val_loss": 0.4, "train_seconds": 12.5}
    assert [(m.step, m.value) for m in client.get_metric_history(train.info.run_id, "val_loss")] == [
        (10, 0.5),
        (20, 0.45),
    ]
    assert train.data.tags["modelwright.output.model_path"] == "/var/models/m1"
    assert os.environ["MLFLOW_DISABLE_TELEMETRY"] == "true"


def test_a_stopped_run_is_killed_and_projects_are_apart(folder: Path) -> None:
    TRACKERS["mlflow"].log_run(_finished("eyes", "cancelled"))
    TRACKERS["mlflow"].log_run(_finished("ears", "failed"))
    client = _open(folder)
    assert _runs(client, "eyes")[0].info.status == "KILLED"
    assert _runs(client, "ears")[0].info.status == "FAILED"


def test_a_deleted_experiment_is_restored(folder: Path) -> None:
    TRACKERS["mlflow"].log_run(_finished())
    client = _open(folder)
    experiment = client.get_experiment_by_name("modelwright/eyes")
    assert experiment is not None
    client.delete_experiment(experiment.experiment_id)
    TRACKERS["mlflow"].log_run(_finished())
    assert client.get_experiment(experiment.experiment_id).lifecycle_stage == "active"


def test_the_settings_screen_shows_where_runs_go() -> None:
    fields = [f.key for section in settings_catalog() for group in section.groups for f in group.fields]
    assert "MLFLOW_TRACKING_URI" in fields
