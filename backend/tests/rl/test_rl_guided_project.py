"""The ``modelwright-rl`` plugin's guided project "Rover rescue": its steps fit the guided-project contract, the forms
it fills are within the stages' limits, and the stages it asks for are plugin stages the guide waits for."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import Any

import pytest
from first_party_plugins import registered

from backend.api.schemas.workspace import GuidedProject, GuidedProjectStarted
from backend.core.features.samples import SampleProjects
from backend.core.features.samples.guides import guided_projects
from backend.core.pipeline.engine.job_builder import build_job
from backend.core.pipeline.engine.plugin_stages import PLUGIN_STAGES


@pytest.fixture
def plugin() -> Iterator[Any]:
    with registered("modelwright-rl") as module:
        yield module


class Recorder:
    async def create_project(self, name: str, description: str | None, creator: str) -> dict[str, Any]:
        return {"id": "p-rover", "name": name}

    async def delete_project(self, project_id: str) -> None: ...


def test_rover_rescue_fits_the_contract_and_waits_for_plugin_stages(plugin: Any) -> None:
    [rescue] = [g for g in guided_projects() if g["id"] == "rover_rescue"]
    GuidedProject.model_validate(rescue)
    offered = {s["stage"]: s["done_when"] for s in rescue["steps"] if s.get("stage")}
    assert offered == {"train_policy": "stage_added", "evaluate_policy": "stage_added"}
    assert all(stage in PLUGIN_STAGES for stage in offered)


def test_starting_rover_rescue_fills_the_forms_within_the_stages_limits(plugin: Any) -> None:
    recorder = Recorder()
    started = asyncio.run(SampleProjects(recorder, None, None, recorder).start_guided("rover_rescue", "u1", {}))  # type: ignore[arg-type]
    GuidedProjectStarted.model_validate(started)
    assert started["graph_id"] is None, "nothing to prepare: the rover learns by driving"
    for stage, settings in started["stages"].items():
        assert build_job(stage, settings, stage) is not None


def test_the_guide_is_gone_without_the_plugin() -> None:
    # where the plugin is installed (CI installs every first-party one) it was loaded before the test: leaving the
    # test's registration must bring back exactly the state before it
    before = any(g["id"] == "rover_rescue" for g in guided_projects())
    with registered("modelwright-rl"):
        assert any(g["id"] == "rover_rescue" for g in guided_projects())
    assert any(g["id"] == "rover_rescue" for g in guided_projects()) == before
