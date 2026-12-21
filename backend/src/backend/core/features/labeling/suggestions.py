"""Model suggestions for labeling: a trained Model Studio classifier scores every item of a task.

A task may name a ``suggestion_model``: the folder of a classification graph model (``core/engines/model_studio``) that takes
the task's kind of item (images for an image task, table rows for a table task). The model must load; otherwise the
task is refused. Each item's suggestion is the model's class probabilities; the queue order ``uncertainty`` puts the
items the model is least sure of first (active learning). Without a model, items have no suggestion and
``uncertainty`` order is not available. Plain module: callers run it in a thread.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from backend.core.features.labeling import items as item_source
from backend.core.features.labeling.models import LabelingError

logger = logging.getLogger(__name__)

BATCH = 64
UNCERTAIN_REASON = "The queue puts the items the model is least sure of first (active learning)."
CONFIDENT_REASON = "The suggestion model's most likely class."


def load_model(model_path: str, dataset_meta: dict[str, Any]) -> Any:
    """The suggestion model, loaded; LabelingError when it is not a loadable classifier for this dataset's items."""
    from backend.core.engines.ml.runtime import graph_runtime
    from backend.core.pipeline.engine.artifact_resolver import (
        ArtifactResolutionError,
        check_input_path,
        check_input_project,
    )
    from backend.core.tenancy.projects import project_of

    try:
        check_input_path(model_path, "suggestion_model")
        # The task's dataset is of the task's project, so its model must not be another project's (ISS-0416).
        check_input_project(model_path, "suggestion_model", project_of(dataset_meta))
    except ArtifactResolutionError as exc:
        raise LabelingError(str(exc)) from exc
    if not graph_runtime.is_graph_model(model_path):
        raise LabelingError(f"{model_path} is not a trained Model Studio model, so it cannot suggest labels")
    try:
        model = graph_runtime.load(model_path)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        raise LabelingError(f"The suggestion model cannot be loaded: {exc}") from exc
    if model.task != "classification":
        raise LabelingError("The suggestion model is not a classifier")
    wants_images = item_source.is_image_dataset(dataset_meta)
    if wants_images != (model.kind == "image_folder"):
        noun = "images" if model.kind == "image_folder" else "table rows"
        raise LabelingError(f"The suggestion model takes {noun}, which this dataset does not hold")
    return model


def _suggestion(prediction: dict[str, Any], classes: Sequence[str]) -> dict[str, Any]:
    """Stored form: the top label, its probability and every class's probability."""
    return {
        "label": prediction["label"],
        "confidence": prediction["score"],
        "scores": [{"label": c["label"], "score": c["score"]} for c in prediction.get("top", [])],
        "classes": len(classes),
    }


def score(
    model: Any,
    dataset_meta: dict[str, Any],
    stored: Sequence[tuple[str, dict[str, Any]]],
    report: Callable[[float, str], None],
    stopped: Callable[[], bool],
) -> dict[str, dict[str, Any]]:
    """Suggestions for ``stored`` (item id, stored metadata) pairs, item id -> suggestion. Stops early (returning what
    was scored) when ``stopped()`` turns true."""
    from PIL import Image

    classes = model.classes
    top_k = len(classes)
    rows: list[dict[str, Any]] = []
    if model.kind != "image_folder":  # read the table once, not once per item
        rows = [row for _, row in item_source.table_rows(Path(dataset_meta["path"]))]
    out: dict[str, dict[str, Any]] = {}
    total = len(stored)
    for start in range(0, total, BATCH):
        if stopped():
            break
        chunk = stored[start : start + BATCH]
        if model.kind == "image_folder":
            images = []
            for _, metadata in chunk:
                with Image.open(item_source.image_file(dataset_meta, metadata)) as img:
                    images.append(img.convert("RGB").copy())
            predictions = model.predict_images(images, top_k)
        else:
            predictions = model.predict_rows([rows[int(metadata[item_source.ROW_KEY])] for _, metadata in chunk], top_k)
        for (item_id, _), prediction in zip(chunk, predictions, strict=True):
            out[item_id] = _suggestion(prediction, classes)
        done = min(total, start + BATCH)
        report(100.0 * done / total, f"Scored {done}/{total} items")
    return out


def view(suggestion: dict[str, Any] | None, uncertainty_order: bool) -> dict[str, Any] | None:
    """``LabelingItemSuggestion`` of a stored suggestion."""
    if not suggestion:
        return None
    return {
        "label": suggestion["label"],
        "confidence": suggestion["confidence"],
        "scores": [{"label": s["label"], "short_label": None, "score": s["score"]} for s in suggestion["scores"]],
        "reason": UNCERTAIN_REASON if uncertainty_order else CONFIDENT_REASON,
    }
