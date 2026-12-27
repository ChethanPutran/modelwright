"""Typed jobs for steps that arrive as plain settings (ISS-0191)."""

from typing import Any

import pytest

from backend.controllers.pipeline_controller import PipelineController
from backend.core.pipeline.engine.job_builder import BUILDERS, build_job
from backend.core.pipeline.engine.stage_catalog import stage_catalog


@pytest.mark.parametrize("stage", sorted(BUILDERS))
def test_every_stage_builds_a_job_from_empty_settings(stage):
    job = build_job(stage, {})
    assert job is not None


def test_training_settings_are_split_like_the_frontend_does():
    job = build_job("training", {"model_type": "graph", "model_name": "m", "dataset_path": "/d", "num_epochs": 2})
    assert job.train_model_config.model_type == "graph"
    assert job.dataset_config.dataset_path == "/d"


def test_unknown_stage_has_no_job():
    assert build_job("custom_node", {"a": 1}) is None


def test_invalid_settings_name_the_step():
    with pytest.raises(ValueError, match="Step 'train' has invalid settings"):
        build_job("training", {"num_epochs": "many"}, "train")


def test_node_without_job_id_gets_a_typed_job():
    controller = PipelineController.__new__(PipelineController)
    job = controller._job_from_node({"type": "model_graph", "config": {}})
    assert job is not None and job.config.allow_warnings is True
    assert controller._job_from_node({"type": "custom_node"}) is None


@pytest.mark.parametrize("stage", stage_catalog(), ids=lambda s: s["id"])
def test_every_input_chosen_in_a_form_reaches_the_job(stage: dict[str, Any]) -> None:
    """A form field may have another name than the job's config field; its value must not be dropped (ISS-0619)."""
    for field in [*stage["fields"], *stage["advancedFields"]]:
        if field["type"] == "artifact":
            job = build_job(stage["id"], {field["key"]: "/data/chosen"})
            assert job is None or "/data/chosen" in job.model_dump_json(), field["key"]
