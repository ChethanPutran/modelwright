"""What the llm plugin provides, and what the platform says without it."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from api import test_project_from_template as projects
from api.test_project_from_template import client, stores  # noqa: F401 (fixtures)
from fastapi.testclient import TestClient
from first_party_plugins import without_plugin_entries
from modelwright_llm.methods import METHODS
from modelwright_llm.pipelines import PIPELINE_TEMPLATES
from modelwright_llm.qlora import QLORA
from modelwright_llm.steps import STEPS

from backend.api.routes import finetuning as finetuning_routes
from backend.common.job_models import FinetuningJob
from backend.core.features.data_pipelines.graph import DocumentError, step_of
from backend.core.features.stages.finetuning import FinetuningHandler
from backend.core.pipeline.engine.job_builder import build_job
from backend.core.pipeline.engine.stage_catalog import stage_catalog
from backend.core.platform.first_party import FIRST_PARTY

HINT = "install or enable the Language-model tuning plugin on the Plugins screen"


def _options(key: str) -> dict[str, dict[str, Any]]:
    fields = next(s for s in stage_catalog() if s["id"] == "finetuning")["fields"]
    return {o["value"]: o for o in next(f for f in fields if f["key"] == key)["options"]}


def _run(folder: Path, **values: Any) -> dict[str, Any]:
    job = build_job("finetuning", {"model_name": "tiny", **values})
    assert isinstance(job, FinetuningJob)
    job.dataset_config.dataset_path = str(folder / "d.jsonl")
    job.config.output_model_path = str(folder / "out")
    return asyncio.run(FinetuningHandler().execute(job))


def test_what_moved_is_named_in_the_first_party_list() -> None:
    provides = next(p for p in FIRST_PARTY if p.name == "llm").provides
    assert provides["finetuning_method"] == {m.id: m.label for m in METHODS}
    assert provides["finetuning_strategy"] == {QLORA.id: QLORA.label}
    assert provides["data_step"] == {s.id: s.name for s in STEPS}
    assert provides["pipeline_template"] == {t.id: t.name for t in PIPELINE_TEMPLATES}


@pytest.mark.parametrize("template_id", [t.id for t in PIPELINE_TEMPLATES])
def test_a_project_from_a_template_gets_its_data(
    client: TestClient, stores: projects.Stores, monkeypatch: pytest.MonkeyPatch, template_id: str
) -> None:
    monkeypatch.setitem(projects.WITH_DATA, template_id, "text")
    projects.test_every_gallery_template_creates_its_pipeline_data_and_graph(client, stores, template_id)


def test_without_the_plugin_the_platform_names_it(tmp_path: Path) -> None:
    kinds = ("finetuning_method", "finetuning_strategy", "data_step")
    with (
        without_plugin_entries(kinds[0]),
        without_plugin_entries(kinds[1]),
        without_plugin_entries(kinds[2]),
    ):
        methods, strategies = _options("method"), _options("strategy_type")
        for method in METHODS:
            assert methods[method.id]["disabled"] and methods[method.id]["note"] == HINT
        assert strategies["qlora"]["disabled"] and strategies["qlora"]["note"] == HINT
        assert not methods["sft"].get("disabled") and not strategies["lora"].get("disabled")
        with pytest.raises(ValueError, match=HINT):
            _run(tmp_path, method="dpo")
        with pytest.raises(ValueError, match=HINT):
            _run(tmp_path, strategy_type="qlora")
        with pytest.raises(DocumentError, match=HINT):
            step_of({"id": "judge", "step": "judge_preferences"})


def test_the_strategies_route_lists_the_plugins_too() -> None:
    listed = asyncio.run(finetuning_routes.get_strategies()).items
    assert {"name": "qlora", "description": QLORA.label} in listed


def test_an_unknown_method_is_refused_with_the_ones_there_are(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="'nope' is not supported; use one of sft"):
        _run(tmp_path, method="nope")
