"""What the new-model wizard offers (d21 TaskWizard, steps 1-2): the modalities and, for each, the tasks a starter
template exists for. Derived from ``templates.TEMPLATES``, so a task appears when a template for it is added."""

from __future__ import annotations

from typing import Any

from backend.core.engines.model_studio.templates import TEMPLATES

# Modality id -> (label, what one example is called, dataset kinds that fit), in the wizard's order.
MODALITIES: dict[str, tuple[str, str, list[str]]] = {
    "vision": ("Vision", "images", ["image_folder"]),
    "video": ("Video", "clips", ["image_folder"]),  # featurized video: an image folder of frames with video.json
    "text": ("Text", "documents", ["text", "table"]),
    "tabular": ("Tabular", "rows", ["table"]),
    "time_series": ("Time series", "sequences", ["time_series", "table"]),
}
TASK_LABELS = {"classification": "Classification", "regression": "Regression", "forecasting": "Forecasting"}


def modality_tasks() -> list[dict[str, Any]]:
    """ModalityTasks per modality that has at least one template, tasks in template rank order."""
    out = []
    for modality, (label, item_label, kinds) in MODALITIES.items():
        templates = sorted((t for t in TEMPLATES if t["modality"] == modality), key=lambda t: t["rank"])
        task_ids = list(dict.fromkeys(str(t["task_id"]) for t in templates if t["task_id"]))
        if not task_ids:
            continue
        out.append(
            {
                "modality": modality,
                "label": label,
                "item_label": item_label,
                "dataset_kinds": kinds,
                "tasks": [
                    {
                        "id": task,
                        "label": TASK_LABELS.get(task, task.replace("_", " ").capitalize()),
                        "disabled": False,
                        "disabled_reason": None,
                    }
                    for task in task_ids
                ],
            }
        )
    return out
