"""The work of the labeling data jobs (ISS-0200), run by their orchestrator handlers wherever the step runs (the API
process or a shared-memory worker): scoring a task's items with its suggestion model, and writing the labelled items
as the next version of the task's dataset. Both read the task from the store when they run and report through a
``JobProgress`` from their worker thread, so pause holds them and stop ends them."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from backend.core.engines.datasets import explorer
from backend.core.engines.datasets.data_job_configs import LabelingSuggestionsConfig, LabelingVersionConfig
from backend.core.engines.datasets.store import DatasetError, DatasetStore
from modelwright_labeling import agreement, suggestions, versions
from backend.core.features.labeling.models import LabelingError, LabelingNotFoundError
from backend.core.features.labeling.store import LabelingStore
from backend.core.platform.job_progress import JobProgress, JobStopped

logger = logging.getLogger(__name__)


def dataset_version(datasets: DatasetStore, project_id: str, dataset_id: str, version: str | None) -> dict[str, Any]:
    """A version of one of the project's datasets; LabelingNotFoundError when there is none."""
    try:
        family = explorer.family(datasets, dataset_id, project_id)
        return explorer.pick_version(family, dataset_id, version)
    except DatasetError as exc:
        raise LabelingNotFoundError(str(exc)) from exc


async def score_items(
    config: LabelingSuggestionsConfig, store: LabelingStore, datasets: DatasetStore, progress: JobProgress
) -> dict[str, Any]:
    """Score every item of the task with its suggestion model and store the suggestions (reordering the queue when
    the task is ordered by uncertainty)."""
    task = await store.get_task(config.project_id, config.task_id)
    if not task.suggestion_model:
        raise LabelingError(f"Task {task.id} has no suggestion model")
    meta = await asyncio.to_thread(dataset_version, datasets, task.project_id, task.dataset_id, task.dataset_version)
    model = await asyncio.to_thread(suggestions.load_model, task.suggestion_model, meta)
    stored = [(i.item_id, i.meta) for i in await store.items(task.id)]
    scored = await asyncio.to_thread(suggestions.score, model, meta, stored, progress.update, progress.stopped)
    if progress.stopped():  # stopped between two batches: keep nothing half-scored
        raise JobStopped(f"Job {progress.job_id} was stopped")
    await store.set_suggestions(task.id, scored, reorder=task.queue_order == "uncertainty")
    return {"summary": f"Scored {len(scored)} items for {task.name}", "items": len(scored), "task_id": task.id}


async def save_labels(
    config: LabelingVersionConfig, store: LabelingStore, datasets: DatasetStore, progress: JobProgress
) -> dict[str, Any]:
    """Write the task's labelled items as the next version of its dataset (conflicts resolved by ``config.rule``)."""
    task = await store.get_task(config.project_id, config.task_id)
    meta = await asyncio.to_thread(dataset_version, datasets, task.project_id, task.dataset_id, task.dataset_version)
    notes = await store.annotations(task.id)
    if not notes:
        raise LabelingError("Nothing is labelled yet")
    labels = agreement.labels_by_item((a.item_id, a.user_id, a.label) for a in notes)
    first: dict[str, str] = {}
    for a in notes:
        first.setdefault(a.item_id, a.label)
    chosen = {i: lab for i, by in labels.items() if (lab := agreement.resolve(by, first[i], config.rule)) is not None}
    stored = {r.item_id: r.meta for r in await store.items(task.id)}
    boxes = [
        {"item_id": a.item_id, "label": a.label, "labeler": a.user_name, **b}
        for a in notes
        if a.item_id in chosen
        for b in a.boxes or []
    ]
    provenance = {
        "task_id": task.id,
        "note": config.note,
        "resolve_disagreements": config.rule,
        "source_version": task.dataset_version,
        "labeled": len(labels),
    }
    progress.update(0.0, f"Writing {len(chosen)} labelled items")
    new = await asyncio.to_thread(
        versions.build_version, datasets, meta, chosen, stored, boxes, provenance, progress.update
    )
    return {
        "summary": f"Saved {len(chosen)} labelled items as {new['name']} {new.get('version')}",
        "dataset_id": new["id"],
        "dataset_version": new.get("version") or "",
        "output_path": new["path"],  # what a pipeline step after it reads
        "items": len(chosen),
        "excluded": len(labels) - len(chosen),
    }
