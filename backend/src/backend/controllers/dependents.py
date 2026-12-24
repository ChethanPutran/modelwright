"""Who uses a recipe, a model graph, a data pipeline or a saved pipeline: the saved pipelines, recipes and automations
of the project that name it. Deleting one that is used is refused (409, naming the users), so a pipeline, recipe or
automation does not fail or go silent later for something that is gone. Datasets have the same guard in
``dataset_readers``; a registered model is refused while it is deployed (``ModelRegistry``).

Saved pipelines name a recipe or graph by id in a step's settings (``recipe``, ``model_graph``, ``graph_artifact``) and a
data pipeline by ``pipeline_id`` of its step; a recipe names its graph by ``model_graph_id``; an automation names a
pipeline by ``pipeline_id`` anywhere in its trigger, conditions or actions. A registered model was trained from a graph
when the graph is upstream of one of its versions in the run lineage.
"""

from __future__ import annotations

from typing import Any

from backend.controllers.dataset_readers import _has_value
from backend.core.features.automations import get_automation_store
from backend.core.features.workspace.store import TRAINING, get_workspace_store

KIND_NAMES = {
    "pipeline": "saved pipeline",
    "recipe": "recipe",
    "automation": "automation",
    "data_pipeline": "data pipeline",
    "registered_model": "registered model",
}


def _steps(document: dict[str, Any]) -> list[dict[str, Any]]:
    return [step for step in document.get("nodes") or [] if isinstance(step, dict)]


async def _pipelines_with(
    project_id: str, keys: tuple[str, ...], wanted: str, step_type: str | None = None
) -> list[dict[str, str]]:
    found = []
    for saved in await get_workspace_store().list_definitions(project_id, kind=TRAINING):
        for step in _steps(saved["document"]):
            settings = step.get("settings") or {}
            if (step_type is None or step.get("type") == step_type) and any(
                settings.get(key) == wanted for key in keys
            ):
                found.append({"kind": "pipeline", "id": saved["id"], "name": saved["name"]})
                break
    return found


async def _automations_with(project_id: str, key: str, wanted: str) -> list[dict[str, str]]:
    return [
        {"kind": "automation", "id": a["id"], "name": a["name"]}
        for a in await get_automation_store().list_automations(project_id)
        if _has_value([a["trigger"], a["conditions"], a["actions"]], key, wanted)
    ]


async def users_of_recipe(project_id: str, recipe_id: str) -> list[dict[str, str]]:
    return await _pipelines_with(project_id, ("recipe",), recipe_id)


async def users_of_graph(project_id: str, graph_id: str) -> list[dict[str, str]]:
    from backend.controllers.recipe_controller import get_recipe_controller

    found = await _pipelines_with(project_id, ("model_graph", "graph_artifact"), graph_id)
    found += [
        {"kind": "recipe", "id": str(r["id"]), "name": str(r.get("name") or r["id"])}
        for r in await get_recipe_controller().list_recipes(project_id)
        if r.get("model_graph_id") == graph_id
    ]
    found += await _registered_models_from(project_id, graph_id)
    return found


async def models_trained_from(project_id: str, graph_id: str, run_store: Any, registry: Any) -> list[dict[str, str]]:
    """Registered models with a version whose run lineage has the graph upstream."""
    wanted = f"graph:{graph_id}"
    found = []
    for model in await registry.list_models(project_id):
        for version in model["versions"]:
            lineage = await run_store.lineage(version["model_uri"], project_id, "up")
            if any(node["kind"] == "graph" and node["uri"] == wanted for node in lineage["nodes"]):
                found.append({"kind": "registered_model", "id": model["name"], "name": model["name"]})
                break
    return found


async def _registered_models_from(project_id: str, graph_id: str) -> list[dict[str, str]]:
    from backend.core.features.registry.store import get_registry_store
    from backend.dependencies.controller import get_orchestrator

    run_store = get_orchestrator().run_store
    if run_store is None:  # no run history to follow: nothing is known to come from the graph
        return []
    return await models_trained_from(project_id, graph_id, run_store, get_registry_store())


async def users_of_data_pipeline(project_id: str, data_pipeline_id: str) -> list[dict[str, str]]:
    return await _pipelines_with(project_id, ("pipeline_id",), data_pipeline_id, step_type="data_pipeline")


async def users_of_pipeline(project_id: str, pipeline_id: str) -> list[dict[str, str]]:
    return await _automations_with(project_id, "pipeline_id", pipeline_id)


def refusal(what: str, items: list[dict[str, str]]) -> str:
    """The 409 text: what uses it, in words."""
    listed = ", ".join(f"{KIND_NAMES[i['kind']]} '{i['name']}'" for i in items)
    return f"This {what} is used by {listed}. Remove it from those first."
