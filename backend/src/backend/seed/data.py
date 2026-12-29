"""Data area of the demo: a labeling task on the sample dataset with some labelled items, and a storage connection."""

from __future__ import annotations

import logging
from pathlib import Path

from backend.core.features.data_sources.store import get_data_source_store
from backend.core.features.labeling import LabelingService
from backend.seed.context import SeedContext

logger = logging.getLogger(__name__)

LABELLED_ITEMS = 8  # items the demo user has labelled with the class of their folder


def _classes(dataset: dict[str, object]) -> list[str]:
    """The class names of an image-folder dataset: its sub-folders."""
    root = Path(str(dataset["path"]))
    return sorted(d.name for d in root.iterdir() if d.is_dir())


async def seed_labeling(ctx: SeedContext, labeling: LabelingService) -> None:
    """A sequential task on the demo images; the first items are labelled with their folder's class (the truth)."""
    classes = _classes(ctx.dataset)
    user = (ctx.user_id, ctx.user_name)
    task = await labeling.create(
        ctx.project_id,
        {
            "name": f"{ctx.dataset['name']} labels",
            "dataset_id": ctx.dataset["id"],
            "dataset_version": None,
            "task_label": "Shape",
            "classes": classes,
            "tools": ["class"],
            "queue_order": "sequential",
            "suggestion_model": None,
        },
        user,
    )
    ctx.count("labeling_tasks")
    rows = await labeling.store.items(task["id"])
    step = max(1, len(rows) // LABELLED_ITEMS)  # spread over the dataset: its folders are in class order
    for row in rows[::step][:LABELLED_ITEMS]:
        truth = Path(str(row.meta.get("_path", ""))).parent.name
        if truth in classes:
            await labeling.annotate(ctx.project_id, task["id"], row.item_id, user, truth, [])
            ctx.count("annotations")


async def seed_connection(ctx: SeedContext) -> None:
    """A read connection to the folder the demo dataset lives in (a local folder needs no credentials)."""
    folder = str(Path(str(ctx.dataset["path"])).parent)
    await get_data_source_store().add_connection(ctx.project_id, "local", folder, "read_only", None, ctx.user_id)
    ctx.count("storage_connections")
