"""Who reads a dataset (ISS-0244): the labeling tasks and data pipelines of the project that name it. A dataset with
readers is not deleted, so a pipeline or a task never fails later for a dataset that is gone."""

from __future__ import annotations

from typing import Any

from backend.core.features.labeling.store import get_labeling_store
from backend.core.features.workspace.store import DATA, get_workspace_store


async def readers(project_id: str, dataset_id: str) -> list[dict[str, str]]:
    """``[{kind: 'labeling_task' | 'data_pipeline', id, name}]`` of the project's objects that read ``dataset_id``."""
    found: list[dict[str, str]] = [
        {"kind": "labeling_task", "id": task.id, "name": task.name}
        for task in await get_labeling_store().list_tasks(project_id)
        if task.dataset_id == dataset_id
    ]
    for saved in await get_workspace_store().list_definitions(project_id, kind=DATA):
        if _reads(saved["document"], dataset_id):
            found.append({"kind": "data_pipeline", "id": saved["id"], "name": saved["name"]})
    return found


def _reads(document: dict[str, Any], dataset_id: str) -> bool:
    return any((node.get("settings") or {}).get("dataset_id") == dataset_id for node in (document.get("nodes") or []))


def refusal(items: list[dict[str, str]]) -> str:
    """The 409 text: what reads the dataset, in words."""
    names = {"labeling_task": "labeling task", "data_pipeline": "data pipeline"}
    listed = ", ".join(f"{names[i['kind']]} '{i['name']}'" for i in items)
    return f"This dataset is read by {listed}. Delete those or point them at another dataset first."
