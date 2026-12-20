"""Who reads a dataset (ISS-0244, ISS-0321): the labeling tasks, data pipelines, saved training pipelines, training
recipes and automations of the project that name it. A dataset with readers is not deleted, so none of them fails or
goes silent later for a dataset that is gone.

Labeling tasks, data pipelines and automations name a dataset by id. Saved training pipelines and recipes name it by
the path of its folder or file (a recipe also by id), so they are matched by path: any string in the document that is
the dataset's path or lies under it.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

from backend.core.features.automations import get_automation_store
from backend.core.features.labeling.store import get_labeling_store
from backend.core.features.workspace.store import DATA, TRAINING, get_workspace_store

KIND_NAMES = {
    "labeling_task": "labeling task",
    "data_pipeline": "data pipeline",
    "training_pipeline": "saved training pipeline",
    "recipe": "training recipe",
    "automation": "automation",
}


async def readers(project_id: str, dataset: dict[str, Any]) -> list[dict[str, str]]:
    """``[{kind, id, name}]`` of the project's objects that read ``dataset`` (its metadata: ``id`` and ``path``)."""
    from backend.controllers.recipe_controller import get_recipe_controller

    dataset_id, path = str(dataset["id"]), str(dataset.get("path") or "")
    found: list[dict[str, str]] = [
        {"kind": "labeling_task", "id": task.id, "name": task.name}
        for task in await get_labeling_store().list_tasks(project_id)
        if task.dataset_id == dataset_id
    ]
    workspace = get_workspace_store()
    for saved in await workspace.list_definitions(project_id, kind=DATA):
        if _reads_by_id(saved["document"], dataset_id):
            found.append({"kind": "data_pipeline", "id": saved["id"], "name": saved["name"]})
    for saved in await workspace.list_definitions(project_id, kind=TRAINING):
        if _names_path(saved["document"], path):
            found.append({"kind": "training_pipeline", "id": saved["id"], "name": saved["name"]})
    for recipe in await get_recipe_controller().list_recipes(project_id):
        if recipe.get("dataset_id") == dataset_id or _names_path(recipe.get("settings") or {}, path):
            found.append({"kind": "recipe", "id": str(recipe["id"]), "name": str(recipe.get("name") or recipe["id"])})
    for automation in await get_automation_store().list_automations(project_id):
        if _has_value(
            [automation["trigger"], automation["conditions"], automation["actions"]], "dataset_id", dataset_id
        ):
            found.append({"kind": "automation", "id": automation["id"], "name": automation["name"]})
    return found


def _reads_by_id(document: dict[str, Any], dataset_id: str) -> bool:
    return any((node.get("settings") or {}).get("dataset_id") == dataset_id for node in (document.get("nodes") or []))


def _has_value(value: Any, key: str, wanted: str) -> bool:
    """Whether a nested document has ``key: wanted`` anywhere."""
    if isinstance(value, dict):
        return any(v == wanted if k == key else _has_value(v, key, wanted) for k, v in value.items())
    if isinstance(value, list):
        return any(_has_value(v, key, wanted) for v in value)
    return False


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def _names_path(document: Any, path: str) -> bool:
    """Whether any string of the document is ``path`` or a path under it."""
    if not path:
        return False
    root = os.path.normpath(path)
    return any(
        os.path.isabs(text) and (os.path.normpath(text) == root or os.path.normpath(text).startswith(root + os.sep))
        for text in _strings(document)
    )


def refusal(items: list[dict[str, str]]) -> str:
    """The 409 text: what reads the dataset, in words."""
    listed = ", ".join(f"{KIND_NAMES[i['kind']]} '{i['name']}'" for i in items)
    return f"This dataset is read by {listed}. Delete those or point them at another dataset first."
