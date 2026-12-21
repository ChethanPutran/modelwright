"""A step's compute settings (D23 phase 2a, 2f): from the stage catalog to the job the Placer reads, and where the
step ran in the run detail."""

from __future__ import annotations

from datetime import UTC, datetime

from backend.controllers.pipeline_controller import PipelineController
from backend.core.features.training.recipes import NON_SETTINGS
from backend.core.pipeline.engine.placement import COMPUTE_SETTING_KEYS
from backend.core.pipeline.engine.run_insights import run_detail
from backend.core.pipeline.engine.stage_catalog import stage_catalog


def test_every_stage_offers_the_compute_settings_as_advanced_fields() -> None:
    for stage in stage_catalog():
        keys = [f["key"] for f in stage["advancedFields"]]
        assert all(key in keys for key in COMPUTE_SETTING_KEYS), stage["id"]
    pool = next(f for f in stage_catalog()[0]["advancedFields"] if f["key"] == "compute_pool")
    assert [o["value"] for o in pool["options"]] == ["auto", "gpu", "cpu", "deploy"] and pool["default"] == "auto"
    assert set(COMPUTE_SETTING_KEYS) <= NON_SETTINGS  # recipes do not treat them as model settings


def test_the_steps_compute_settings_become_node_metadata() -> None:
    node = {"id": "train", "config": {"compute_pool": "gpu", "compute_gpus": 2, "compute_node": "", "lr": 0.1}}
    assert PipelineController._compute_of(node, "model_training") == {"compute": {"compute_pool": "gpu", "compute_gpus": 2}}
    assert PipelineController._compute_of({"id": "x", "config": {"compute_pool": "auto"}}, "preprocessing") == {}


def test_the_run_detail_shows_the_unit_each_step_ran_on() -> None:
    snapshot = {
        "execution_id": "e1",
        "steps": [
            {"node_id": "clean", "placement": {"machine_id": "box", "unit_id": "box/cpu0"}},
            {"node_id": "train", "placement": {"machine_id": "box", "unit_id": "box/gpu0"}},
            {"node_id": "old", "placement": {"machine_id": "lab-2"}},
            {"node_id": "eval"},
        ],
    }
    detail = run_detail(snapshot, None, None, datetime.now(UTC))
    assert [s["ran_on"] for s in detail["steps"]] == ["box/cpu0", "box/gpu0", "lab-2", None]
    assert detail["machine"] == "box/cpu0, box/gpu0, lab-2"
