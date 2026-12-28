"""What the generative plugin provides, and what the platform says without it."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from api import test_project_from_template as projects
from api.test_project_from_template import client, stores  # noqa: F401 (fixtures)
from fastapi.testclient import TestClient
from first_party_plugins import PLUGINS, without_plugin_entries
from modelwright_generative import components, components_flow, components_tokens
from modelwright_generative.pipelines import PIPELINE_TEMPLATES
from modelwright_generative.programs import PROGRAMS
from modelwright_generative.templates import picture_templates
from modelwright_generative.templates_multimodal import multimodal_templates

from backend.common.job_models import TrainingJob
from backend.core.engines.ml.training.programs import ProgramError, ProgramParams, run_program
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.templates import missing_reason
from backend.core.engines.model_studio.validator import analyze
from backend.core.features.plugins.manifest import MANIFEST_FILE
from backend.core.features.stages.training import TrainingHandler
from backend.core.pipeline.engine.job_builder import build_job
from backend.core.pipeline.engine.stage_catalog import stage_catalog
from backend.core.platform.first_party import FIRST_PARTY

HINT = "install or enable the Generative models plugin on the Plugins screen"


def _tasks() -> dict[str, dict[str, Any]]:
    fields = next(s for s in stage_catalog() if s["id"] == "training")["fields"]
    return {o["value"]: o for o in next(f for f in fields if f["key"] == "graph_task")["options"]}


def test_what_moved_is_named_in_the_first_party_list() -> None:
    provides = next(p for p in FIRST_PARTY if p.name == "generative").provides
    assert provides["training_program"] == {p.name: p.label for p in PROGRAMS}
    parts = [
        *components.generative_components(),
        *components_flow.flow_components(),
        *components_tokens.token_components(),
    ]
    assert provides["component"] == {c.id: c.label for c in parts}
    assert provides["pipeline_template"] == {t.id: t.name for t in PIPELINE_TEMPLATES}
    graphs = [*picture_templates(), *multimodal_templates()]
    assert provides["graph_template"] == {t["id"]: t["name"] for t in graphs}
    assert not any(_tasks()[p.name].get("disabled") for p in PROGRAMS)


@pytest.mark.parametrize(
    ("template_id", "data"),
    [
        ("image_generation", "image_folder"),
        ("unified_autoregressive", "image_text"),
        ("unified_diffusion", "image_text"),
        ("multimodal_masked", "image_text"),
    ],
)
def test_a_project_from_a_template_gets_its_data_and_graph(
    client: TestClient,
    stores: projects.Stores,
    monkeypatch: pytest.MonkeyPatch,
    template_id: str,
    data: str,
) -> None:
    monkeypatch.setitem(projects.WITH_DATA, template_id, data)
    projects.test_every_gallery_template_creates_its_pipeline_data_and_graph(client, stores, template_id)


def test_the_plugins_that_build_on_it_say_so() -> None:
    for name in ("audio", "video"):
        folder = PLUGINS / f"modelwright-{name}"
        manifest = json.loads((folder / "src" / f"modelwright_{name}" / MANIFEST_FILE).read_text())
        assert manifest["requires"] == ["modelwright-generative"]
        assert 'dependencies = ["modelwright-generative"]' in (folder / "pyproject.toml").read_text()


def test_without_the_plugin_the_platform_names_it(tmp_path: Path) -> None:
    package = ModelPackage.model_validate(picture_templates()[0]["package"])
    with without_plugin_entries("training_program"), without_plugin_entries("component"):
        assert HINT in missing_reason("tiny_dit")
        tasks = _tasks()
        for program in PROGRAMS:
            assert tasks[program.name]["disabled"] and tasks[program.name]["note"] == HINT
        assert not tasks["seq2seq"].get("disabled")
        assert any(HINT in d.message for d in analyze(package).errors)
        with pytest.raises(ProgramError, match=HINT):
            run_program(ProgramParams("diffusion", str(tmp_path), str(tmp_path / "out")))
        settings = {"model_type": "graph", "graph_task": "gan", "dataset_path": str(tmp_path), "modality": "image"}
        job = build_job("training", settings, "Training")
        assert isinstance(job, TrainingJob)
        with pytest.raises(ProgramError, match=HINT):
            asyncio.run(TrainingHandler()._train_program(job, job.config, {}, str(tmp_path), tmp_path, None, []))
