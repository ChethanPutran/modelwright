"""A recipe, model graph or data pipeline that a saved pipeline uses is not deleted (the refusal names the pipeline)."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from backend.controllers import dependents
from backend.core.features.workspace.store import DATA, get_workspace_store, reset_workspace_store
from backend.core.platform.config import settings


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    asyncio.run(reset_workspace_store())
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    yield
    asyncio.run(reset_workspace_store())


def step(step_id: str, stage: str, **settings_: Any) -> dict[str, Any]:
    return {"id": step_id, "type": stage, "name": stage, "settings": settings_, "position": {"x": 0.0, "y": 0.0}}


async def save(name: str, *steps: dict[str, Any], kind: str = "training") -> None:
    await get_workspace_store().create_definition("default", name, {"nodes": list(steps), "edges": []}, None, kind)


async def scenario() -> dict[str, list[dict[str, str]]]:
    await save("Gamma", step("t", "training", recipe="rc_1"), step("g", "model_graph", model_graph="mg_1"))
    await save("Other", step("t", "training", recipe="rc_2"))
    await save("Clean", step("w", "write"), kind=DATA)
    await save("Report", step("d", "data_pipeline", pipeline_id="dp_1"))
    return {
        "recipe": await dependents.users_of_recipe("default", "rc_1"),
        "unused_recipe": await dependents.users_of_recipe("default", "rc_9"),
        "graph_in_the_model_graph_step": await dependents.users_of_graph("default", "mg_1"),
        "data_pipeline": await dependents.users_of_data_pipeline("default", "dp_1"),
        "other_project": await dependents.users_of_recipe("elsewhere", "rc_1"),
    }


def test_the_saved_pipelines_that_name_an_object_are_its_users(workspace: None) -> None:
    found = asyncio.run(scenario())
    assert [u["name"] for u in found["recipe"]] == ["Gamma"]
    assert [u["name"] for u in found["graph_in_the_model_graph_step"]] == ["Gamma"]
    assert [u["name"] for u in found["data_pipeline"]] == ["Report"]
    assert found["unused_recipe"] == [] and found["other_project"] == []


def test_the_refusal_names_what_uses_it() -> None:
    text = dependents.refusal("recipe", [{"kind": "pipeline", "id": "pl_1", "name": "Gamma"}])
    assert text == "This recipe is used by saved pipeline 'Gamma'. Remove it from those first."


class _Lineage:
    def __init__(self, upstream: dict[str, list[str]]) -> None:
        self.upstream = upstream

    async def lineage(self, uri: str, project_id: str, direction: str) -> dict[str, Any]:
        assert direction == "up"
        nodes = [{"uri": u, "kind": u.split(":")[0]} for u in self.upstream.get(f"{project_id}/{uri}", [])]
        return {"nodes": nodes, "edges": []}


class _Registry:
    async def list_models(self, project_id: str) -> list[dict[str, Any]]:
        return [
            {"name": "digits", "versions": [{"model_uri": "m/v2"}, {"model_uri": "m/v1"}]},
            {"name": "other", "versions": [{"model_uri": "m/o1"}]},
        ]


def test_a_registered_model_trained_from_a_graph_uses_it() -> None:
    runs = _Lineage({"default/m/v1": ["dataset:d1", "graph:mg_1"], "default/m/o1": ["graph:mg_2"]})
    found = asyncio.run(dependents.models_trained_from("default", "mg_1", runs, _Registry()))
    assert found == [{"kind": "registered_model", "id": "digits", "name": "digits"}]  # an older version is enough
    assert asyncio.run(dependents.models_trained_from("elsewhere", "mg_1", runs, _Registry())) == []
    text = dependents.refusal("model graph", found)
    assert text == "This model graph is used by registered model 'digits'. Remove it from those first."
