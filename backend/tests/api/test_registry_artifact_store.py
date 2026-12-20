"""An automation registers the folder a run wrote, not the run's copy in the S3 store (ISS-0352).

With ``ARTIFACT_STORE=s3`` a step records two paths for the same model: ``outputs.model_path`` (the folder the step
wrote) and ``artifacts.model_path`` (its copy in the object store). The automation merged them with the copy last and
registered the ``s3://`` URI as the version's model.
"""

from __future__ import annotations

from backend.controllers.automation_platform import _model_path

FOLDER = "/app/var/models/training/5963e28c"
COPY = "s3://llm-platform/runs/ce7aa21d/training-26bdce3b/model_path"
S3_STEP = {"node_id": "training", "outputs": {"model_path": FOLDER}, "artifacts": {"model_path": COPY}}


def test_an_automation_registers_the_folder_not_the_stores_copy() -> None:
    run = {"steps": [{"type": "training", **S3_STEP}]}
    assert _model_path(run) == FOLDER


def test_an_automation_falls_back_to_the_stores_copy_when_a_step_has_no_folder() -> None:
    run = {"steps": [{"type": "training", "outputs": {}, "artifacts": {"model_path": COPY}}]}
    assert _model_path(run) == COPY


def test_the_last_model_step_wins() -> None:
    other = {"outputs": {"model_path": "/app/var/models/optimized/1"}, "artifacts": {}}
    run = {"steps": [{"type": "training", **S3_STEP}, {"type": "optimization", **other}]}
    assert _model_path(run) == "/app/var/models/optimized/1"
