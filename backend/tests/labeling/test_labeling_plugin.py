"""The labeling plugin's jobs under the run controls, and what the platform says and keeps without the plugin."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from api.test_data_jobs import env  # noqa: F401 (a fixture)
from first_party_plugins import without_plugin_entries
from modelwright_labeling import jobs as labeling_jobs
from modelwright_labeling.suggestions import load_model
from pipeline_engine.test_project_path_readers import MINE, THEIRS, runtime  # noqa: F401 (runtime is a fixture)

from backend.common.job_models import LabelingVersionJob
from backend.core.engines.datasets.data_job_configs import LabelingVersionConfig
from backend.core.features.labeling import LabelingError
from backend.core.features.stages import data_jobs
from backend.core.platform.config import settings
from backend.core.platform.features import FeatureUnavailableError
from backend.core.tenancy.projects import project_output_path

from .test_labeling import _create, _images_dataset, _label

TASKS = "/api/v1/labeling-tasks"
HINT = "Labeling is not available: install or enable the Labeling plugin on the Plugins screen"


def _slow_build(steps: int, reached: list[int]) -> Callable[..., dict[str, Any]]:
    """Stands in for versions.build_version: reports after every step from its worker thread."""

    def build(store: Any, meta: Any, chosen: Any, stored: Any, boxes: Any, provenance: Any, report: Any) -> Any:
        for step in range(steps):
            report(100 * step / steps, f"step {step}")
            reached.append(step)
            time.sleep(0.01)
        return {"id": "ds_new", "name": meta["name"], "version": "v2", "path": "ds_new"}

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


def test_a_labeling_suggestion_model_of_another_project_is_refused(runtime: Path) -> None:
    theirs = project_output_path(settings.MODEL_STORAGE_PATH, "training", THEIRS, "j1")
    theirs.mkdir(parents=True)
    with pytest.raises(LabelingError, match="another project"):
        load_model(str(theirs), {"project_id": MINE})
    # The task's own project passes the check and fails later, on what the folder holds.
    with pytest.raises(LabelingError, match="not a trained Model Studio model"):
        load_model(str(theirs), {"project_id": THEIRS})


def test_without_the_plugin_tasks_are_kept_and_the_platform_names_it(env: dict[str, Any]) -> None:
    client, harness = env["client"], env["harness"]
    task_id = _labelled_task(env)
    with without_plugin_entries("feature"):
        for refused in (client.get(TASKS), client.get(f"{TASKS}/{task_id}"), client.delete(f"{TASKS}/{task_id}")):
            assert refused.status_code == 501 and refused.json()["detail"] == HINT
        job = LabelingVersionJob(config=LabelingVersionConfig(project_id="default", task_id=task_id, task_name="t"))
        with pytest.raises(FeatureUnavailableError, match=HINT):
            harness.call(data_jobs.LabelingVersionHandler().execute, job)
    assert [t["id"] for t in client.get(TASKS).json()] == [task_id]
