"""The ``modelwright-sciml`` plugin, third part: the ready pipelines and samples in the template gallery's "Physics"
group, and the guided project "Mystery metal"."""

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
    with registered("modelwright-sciml") as module:
        yield module


def test_the_ready_pipelines_and_samples_are_in_the_physics_group(plugin: Any) -> None:
    from modelwright_sciml import content

    ids = [t.id for t in content.PIPELINE_TEMPLATES]
    assert MODALITY_LABELS["physics"] == "Physics"
    assert set(ids) <= {t.id for t in TEMPLATES} and check_templates(list(content.PIPELINE_TEMPLATES)) == []
    for template_id in ids:
        assert instantiate(template_id).stages[-1].type == "evaluate_physics_model"
    assert {f"{i}_sample" for i in ids} <= {s.id for s in SAMPLES}


def _content_present() -> tuple[bool, bool, bool]:
    return ("physics" in MODALITY_LABELS, any(g["id"] == "mystery_metal" for g in guided_projects()),
            any(s.id == "physics_heat_plate_sample" for s in SAMPLES))  # fmt: skip


def test_disabling_the_plugin_removes_its_content() -> None:
    # where the plugin is installed (CI installs every first-party one) it was loaded before the test: leaving the
    # test's registration must bring back exactly the state before it
    before = _content_present()
    with registered("modelwright-sciml"):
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


def test_mystery_metal_fits_the_contract_and_fills_the_forms_within_their_limits(plugin: Any) -> None:
    [mystery] = [g for g in guided_projects() if g["id"] == "mystery_metal"]
    GuidedProject.model_validate(mystery)
    offered = {s["stage"]: s["done_when"] for s in mystery["steps"] if s.get("stage")}
    assert offered == dict.fromkeys(["simulate_physics", "solve_equation", "evaluate_physics_model"], "stage_added")
    assert all(stage in PLUGIN_STAGES for stage in offered)
    recorder = Recorder()
    started = asyncio.run(SampleProjects(recorder, None, None, recorder).start_guided("mystery_metal", "u1", {}))  # type: ignore[arg-type]
    GuidedProjectStarted.model_validate(started)
    assert started["graph_id"] is None
    for stage, settings in started["stages"].items():
        assert build_job(stage, settings, stage) is not None


SHORT = {"steps": 10, "epochs": 1, "cases": 4}  # each sample's pipeline, cut short


@pytest.mark.parametrize(
    "sample_id",
    [
        "physics_heat_plate_sample",
        "physics_mystery_metal_sample",
        "physics_neural_operator_sample",
        "physics_keep_the_energy_sample",
        "physics_find_the_equation_sample",
    ],
)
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


@pytest.mark.asyncio
async def test_the_training_step_solves_an_equation_with_a_graph_of_the_user(
    plugin: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulate physics -> Training (Task: Physics-informed) on a saved Model Studio graph -> Evaluation."""
    from modelwright_sciml.pinn import network

    from backend.common.job_models import TrainingJob
    from backend.core.engines.ml.evaluation.evaluators import evaluator_for
    from backend.core.engines.model_studio.mgir import ModelPackage
    from backend.core.engines.model_studio.store import ModelGraphStore
    from backend.core.pipeline.engine.artifact_resolver import resolve_job_inputs
    from backend.core.pipeline.engine.handlers.registry import build_node_handlers
    from backend.core.pipeline.engine.plugin_stages import PLUGIN_STAGE_NODE_TYPE
    from backend.core.pipeline.engine.stage_catalog import stage_catalog
    from backend.core.platform.config import settings

    monkeypatch.setattr(settings, "MODEL_STORAGE_PATH", tmp_path / "models")
    monkeypatch.setattr(settings, "DATA_STORAGE_PATH", tmp_path / "data")
    monkeypatch.setattr(settings, "RUNTIME_PATH", tmp_path)
    training = next(s for s in stage_catalog() if s["id"] == "training")
    tasks = next(f for f in [*training["fields"], *training["advancedFields"]] if f["key"] == "graph_task")
    assert "physics_informed" in {o["value"] for o in tasks["options"]}
    graph = ModelGraphStore(tmp_path / "models" / "graphs").create(
        ModelPackage.model_validate(network("mine", 2, 8, 2))
    )

    handlers = build_node_handlers()
    simulate = build_job("simulate_physics", {"system": "heat_rod", "cases": 1, "resolution": 17}, "simulate")
    assert simulate is not None
    nodes = {
        "simulate": SimpleNamespace(name="simulate", type=PLUGIN_STAGE_NODE_TYPE, metadata={}),
        "train": SimpleNamespace(name="train", type="model_training", metadata={}),
    }
    nodes["simulate"].metadata["output"] = await handlers[PLUGIN_STAGE_NODE_TYPE].execute(simulate)
    pipeline = SimpleNamespace(nodes=nodes, get_dependencies=lambda n: ["simulate"] if n == "train" else [])
    job = TrainingJob()
    job.train_model_config.model_type = "graph"
    job.config.model_graph, job.config.graph_task = graph["id"], "physics_informed"
    job.config.program_options, job.config.max_steps = "points=256,unknown=alpha:0.2", 6
    resolve_job_inputs(job, pipeline, "train")  # type: ignore[arg-type]
    result = await handlers["model_training"].execute(job)
    assert result["program"] == "physics_informed" and "alpha" in result["coefficients_found"]
    evaluator = evaluator_for(result["model_path"])
    assert evaluator is not None and evaluator.id == "physics_model"
