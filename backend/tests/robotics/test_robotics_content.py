"""The ``modelwright-robotics`` plugin, third part: the ready pipelines and samples in the template gallery's "Robots"
group, and the guided project "Robot apprentice"."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from first_party_plugins import registered

from backend.api.schemas.workspace import GuidedProject, GuidedProjectStarted
from backend.core.features.samples import SampleProjects
from backend.core.features.samples.guides import guided_projects
from backend.core.features.samples.library import SAMPLES
from backend.core.pipeline.engine.job_builder import build_job
from backend.core.pipeline.engine.plugin_stages import PLUGIN_STAGES
from backend.core.pipeline.engine.templates import MODALITY_LABELS, TEMPLATES, check_templates, instantiate


@pytest.fixture
def plugin() -> Iterator[Any]:
    with registered("modelwright-robotics") as module:
        yield module


def test_the_ready_pipelines_and_samples_are_in_the_robots_group(plugin: Any) -> None:
    from modelwright_robotics import content

    ids = [t.id for t in content.PIPELINE_TEMPLATES]
    assert MODALITY_LABELS["robots"] == "Robots"
    assert set(ids) <= {t.id for t in TEMPLATES} and check_templates(list(content.PIPELINE_TEMPLATES)) == []
    assert ids[-2:] == ["robot_world_model", "robot_finetune_smolvla"]
    assert [s.type for s in instantiate(ids[-2]).stages][1] == "learn_world_model"
    assert [s.type for s in instantiate(ids[-1]).stages][1] == "finetune_smolvla"
    for template_id, method in zip(ids[:4], ["bc", "act", "diffusion", "vla"], strict=True):
        stages = instantiate(template_id).stages
        assert [s.type for s in stages] == [
            "record_demonstrations",
            "learn_from_demonstrations",
            "evaluate_robot_policy",
        ]
        assert stages[1].config["method"] == method
    samples = {s.id for s in SAMPLES}
    assert {f"{i}_sample" for i in ids[:-1]} <= samples and f"{ids[-1]}_sample" not in samples


def _content_present() -> tuple[bool, bool, bool]:
    return ("robots" in MODALITY_LABELS, any(g["id"] == "robot_apprentice" for g in guided_projects()),
            any(s.id == "robot_push_the_block_sample" for s in SAMPLES))  # fmt: skip


def test_disabling_the_plugin_removes_its_content() -> None:
    # where the plugin is installed (CI installs every first-party one) it was loaded before the test: leaving the
    # test's registration must bring back exactly the state before it
    before = _content_present()
    with registered("modelwright-robotics"):
        assert _content_present() == (True, True, True)
    assert _content_present() == before


class Recorder:
    def __init__(self) -> None:
        self.saved: dict[str, Any] = {}

    async def create_project(self, name: str, description: str | None, creator: str) -> dict[str, Any]:
        return {"id": "default", "name": name}

    async def delete_project(self, project_id: str) -> None: ...

    async def create_definition(self, project_id: str, name: str, document: dict[str, Any], actor: Any,
                                kind: str = "training") -> dict[str, Any]:  # fmt: skip
        self.saved[kind] = document
        return {"id": kind}


def test_robot_apprentice_fits_the_contract_and_fills_the_forms_within_their_limits(plugin: Any) -> None:
    [apprentice] = [g for g in guided_projects() if g["id"] == "robot_apprentice"]
    GuidedProject.model_validate(apprentice)
    offered = {s["stage"]: s["done_when"] for s in apprentice["steps"] if s.get("stage")}
    assert offered == dict.fromkeys(["record_demonstrations", "learn_from_demonstrations", "evaluate_robot_policy"],
                                    "stage_added")  # fmt: skip
    assert all(stage in PLUGIN_STAGES for stage in offered)
    recorder = Recorder()
    started = asyncio.run(SampleProjects(recorder, None, None, recorder).start_guided("robot_apprentice", "u1", {}))  # type: ignore[arg-type]
    GuidedProjectStarted.model_validate(started)
    assert started["graph_id"] is None
    for stage, settings in started["stages"].items():
        assert build_job(stage, settings, stage) is not None


SHORT = {"episodes": 3, "epochs": 1}  # each sample's pipeline, cut short


@pytest.mark.parametrize("sample_id", ["robot_push_the_block_sample", "robot_vision_language_action_sample"])
def test_a_sample_project_s_pipeline_runs_through_the_platform(plugin: Any, sample_id: str) -> None:
    from backend.core.features.workspace.store import TRAINING
    from backend.core.pipeline.engine.artifact_resolver import resolve_job_inputs
    from backend.core.pipeline.engine.handlers.registry import build_node_handlers
    from backend.core.pipeline.engine.plugin_stages import PLUGIN_STAGE_NODE_TYPE

    recorder = Recorder()
    asyncio.run(SampleProjects(recorder, None, None, recorder).instantiate(sample_id, "u1", {}))  # type: ignore[arg-type]
    document = recorder.saved[TRAINING]
    order = [n["id"] for n in document["nodes"]]
    nodes = {
        n["id"]: SimpleNamespace(name=n["name"], type=PLUGIN_STAGE_NODE_TYPE, metadata={}) for n in document["nodes"]
    }
    pipeline = SimpleNamespace(nodes=nodes, get_dependencies=lambda n: order[: order.index(n)][-1:])
    handler = build_node_handlers()[PLUGIN_STAGE_NODE_TYPE]
    result: dict[str, Any] = {}
    for node in document["nodes"]:
        settings = {**node["settings"], **{k: v for k, v in SHORT.items() if k in node["settings"]}}
        job = build_job(node["type"], settings, node["name"])
        assert job is not None
        job.metadata["project_id"] = "default"
        resolve_job_inputs(job, pipeline, node["id"])  # type: ignore[arg-type]
        result = asyncio.run(handler.execute(job))
        nodes[node["id"]].metadata["output"] = result
    assert result["produced"] == ["report"] and Path(result["report"]).exists()
