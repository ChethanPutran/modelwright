"""The labeling service: tasks on dataset versions, each labeler's queue, annotations, agreement, export, and saving
the labels as a new dataset version.

Long work runs as orchestrator data jobs (``jobs.py``, ISS-0200): scoring the items with a suggestion model when a task
is created with one, and writing a new dataset version. File reads run in worker threads.
"""

from __future__ import annotations

import asyncio
import logging
import random
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.core.engines.datasets import explorer
from backend.core.engines.datasets.data_job_configs import LabelingSuggestionsConfig, LabelingVersionConfig
from backend.core.engines.datasets.store import DatasetError, DatasetStore
from backend.core.features.labeling import agreement, items, suggestions, views
from backend.core.features.labeling.export import export as export_annotations
from backend.core.features.labeling.jobs import dataset_version
from backend.core.features.labeling.models import LabelingError, LabelingTaskRow
from backend.core.features.labeling.store import TASK_PREFIX, LabelingStore, aware, new_id
from backend.core.platform.job_progress import JobStarter

logger = logging.getLogger(__name__)

# Keys of the class buttons, in order: digits, then letters that are not other shortcuts (S skips, B draws a box).
CLASS_KEYS = [*"1234567890", *"qwertyuiop"]
TOOL_KEYS = {"box": "B"}
MAX_CLASS_CHARS = 128
QUEUE_HISTORY = 2  # labelled items shown before the current one
User = tuple[str, str]  # (id, display name)


def _check_classes(classes: list[str]) -> list[str]:
    names = [c.strip() for c in classes]
    if not names or any(not n or len(n) > MAX_CLASS_CHARS for n in names):
        raise LabelingError(f"Give at least one class; each name 1 to {MAX_CLASS_CHARS} characters")
    if len(set(names)) != len(names):
        raise LabelingError("Class names must be unique")
    if len(names) > len(CLASS_KEYS):
        raise LabelingError(f"A task has at most {len(CLASS_KEYS)} classes (one keyboard key each)")
    return names


def suggestions_job_id(task_id: str) -> str:
    """The id of a task's suggestions job: derived from the task, so deleting the task can find and stop it."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"labeling-suggestions:{task_id}"))


def _check_boxes(boxes: list[dict[str, Any]], width: int | None, height: int | None) -> None:
    for box in boxes:
        if box["w"] <= 0 or box["h"] <= 0 or box["x"] < 0 or box["y"] < 0:
            raise LabelingError("A box needs a positive width and height and a position inside the image")
        if width and height and (box["x"] + box["w"] > width or box["y"] + box["h"] > height):
            raise LabelingError(f"A box reaches outside the {width} x {height} image")


class LabelingService:
    """Labeling over the project's datasets; one per request (cheap), sharing the store and the job starter."""

    def __init__(self, store: LabelingStore, datasets: DatasetStore, jobs: JobStarter) -> None:
        self.store = store
        self.datasets = datasets
        self.jobs = jobs

    # ---------------------------------------------------------------- datasets

    def _version(self, project_id: str, dataset_id: str, version: str | None) -> dict[str, Any]:
        return dataset_version(self.datasets, project_id, dataset_id, version)

    async def _dataset_of(self, task: LabelingTaskRow) -> dict[str, Any]:
        return await asyncio.to_thread(self._version, task.project_id, task.dataset_id, task.dataset_version)

    # ---------------------------------------------------------------- tasks

    async def create(self, project_id: str, body: dict[str, Any], user: User) -> dict[str, Any]:
        """Create a task on a dataset version: its items are read now; a suggestion model, when given, must load,
        and scores the items in a background job."""
        classes = _check_classes(list(body["classes"]))
        tools = list(dict.fromkeys(body["tools"]))
        if "class" not in tools:
            raise LabelingError("The class tool is required: every annotation has a class")
        order = str(body["queue_order"])
        model_path = (body.get("suggestion_model") or "").strip() or None
        if order == "uncertainty" and model_path is None:
            raise LabelingError("Ordering by model uncertainty needs a suggestion model")
        meta = await asyncio.to_thread(self._version, project_id, str(body["dataset_id"]), body.get("dataset_version"))
        source = await asyncio.to_thread(items.read_items, meta)
        if model_path:  # it must load now; the scoring job loads it again where it runs
            await asyncio.to_thread(suggestions.load_model, model_path, meta)
        task_id = new_id(TASK_PREFIX)
        if order == "random":
            random.Random(task_id).shuffle(source)
        row = LabelingTaskRow(
            id=task_id,
            project_id=project_id,
            name=str(body["name"]).strip()[:255] or task_id,
            dataset_id=str(body["dataset_id"]),
            dataset_version=str(meta.get("version") or "v1"),
            task_label=str(body["task_label"]).strip()[:128],
            classes=[{"name": n, "key": CLASS_KEYS[i]} for i, n in enumerate(classes)],
            tools=tools,
            tool_keys={t: k for t, k in TOOL_KEYS.items() if t in tools},
            class_noun=None,
            queue_order=order,
            suggestion_model=model_path,
            created_by_id=user[0],
            created_by_name=user[1],
            created_at=datetime.now(UTC),
        )
        await self.store.create_task(row, source)
        logger.info(
            "Labeling task %s created on dataset %s %s (%d items)",
            task_id,
            row.dataset_id,
            row.dataset_version,
            len(source),
        )
        if model_path:
            config = LabelingSuggestionsConfig(project_id=project_id, task_id=task_id, task_name=row.name)
            await self.jobs.start_data_job(
                config, f"Suggestions for {row.name}", project_id, user[0], suggestions_job_id(task_id)
            )
        return views.task(row, len(source), [])

    async def _view(self, row: LabelingTaskRow) -> dict[str, Any]:
        return views.task(row, await self.store.count_items(row.id), await self.store.annotations(row.id))

    async def list_tasks(self, project_id: str) -> list[dict[str, Any]]:
        return [await self._view(row) for row in await self.store.list_tasks(project_id)]

    async def get(self, project_id: str, task_id: str) -> dict[str, Any]:
        return await self._view(await self.store.get_task(project_id, task_id))

    async def update(self, project_id: str, task_id: str, changes: dict[str, Any]) -> dict[str, Any]:
        """Rename a task, change its question or add classes. Classes are append-only: existing ones keep their name,
        order and key, so no annotation changes meaning."""
        row = await self.store.get_task(project_id, task_id)
        values: dict[str, Any] = {}
        if changes.get("name") is not None:
            name = str(changes["name"]).strip()[:255]
            if not name:
                raise LabelingError("A task needs a name")
            values["name"] = name
        if changes.get("task_label") is not None:
            question = str(changes["task_label"]).strip()[:128]
            if not question:
                raise LabelingError("A task needs a question")
            values["task_label"] = question
        if changes.get("classes") is not None:
            names = _check_classes(list(changes["classes"]))
            current = [c["name"] for c in row.classes]
            if names[: len(current)] != current:
                raise LabelingError(
                    "Classes can only be added at the end: existing classes keep their name and order "
                    "(annotations refer to them)"
                )
            values["classes"] = [{"name": n, "key": CLASS_KEYS[i]} for i, n in enumerate(names)]
        if values:
            row = await self.store.update_task(project_id, task_id, values)
        return await self._view(row)

    async def delete(self, project_id: str, task_id: str) -> dict[str, Any]:
        """Delete a task and its annotations; dataset versions saved from it are kept. A suggestions job still
        running for it is stopped first. Returns ``{id, name}``."""
        await self.store.get_task(project_id, task_id)  # 404 before anything is stopped
        if await self.jobs.stop_data_job(suggestions_job_id(task_id)):
            logger.info("Stopped the suggestions job of labeling task %s before deleting it", task_id)
        row = await self.store.delete_task(project_id, task_id)
        return {"id": row.id, "name": row.name}

    # ---------------------------------------------------------------- queue and items

    async def queue(
        self, project_id: str, task_id: str, user_id: str, limit: int, cursor: str | None
    ) -> dict[str, Any]:
        """The labeler's queue: open items in position order, then the ones they skipped (oldest skip first). The
        first page starts with the last items they labelled and marks the current one; ``cursor`` pages through the
        items ahead."""
        task = await self.store.get_task(project_id, task_id)
        rows = await self.store.items(task_id)
        mine = {a.item_id: a for a in await self.store.annotations(task_id) if a.user_id == user_id}
        skipped = await self.store.skips(task_id, user_id)
        ahead = [r for r in rows if r.item_id not in mine and r.item_id not in skipped]
        ahead += sorted(
            (r for r in rows if r.item_id in skipped and r.item_id not in mine), key=lambda r: skipped[r.item_id]
        )
        if cursor is not None and not cursor.isdigit():
            raise LabelingError("Invalid cursor")
        start = int(cursor or 0)
        entries: list[dict[str, Any]] = []
        if cursor is None:
            by_id = {r.item_id: r for r in rows}
            done = sorted(mine.values(), key=lambda a: aware(a.created_at))[-QUEUE_HISTORY:]
            entries = [views.queue_entry(task.id, by_id[a.item_id], "labelled") for a in done][: max(0, limit - 1)]
        end = start + max(0, limit - len(entries))
        for index, row in enumerate(ahead[start:end], start=start):
            state = "skipped" if row.item_id in skipped else "current" if index == 0 else "pending"
            entries.append(views.queue_entry(task.id, row, state))
        return {"items": entries, "next_cursor": str(end) if end < len(ahead) else None}

    async def item(self, project_id: str, task_id: str, item_id: str) -> dict[str, Any]:
        task = await self.store.get_task(project_id, task_id)
        row = await self.store.item(task_id, item_id)
        notes = await self.store.annotations(task_id, item_id)
        return views.item(row, task, await self.store.count_items(task_id), notes)

    async def content(self, project_id: str, task_id: str, item_id: str, thumb: int | None) -> tuple[Path | bytes, str]:
        """An item's bytes: the image file (or a PNG thumbnail), or a table row as JSON."""
        import json

        task = await self.store.get_task(project_id, task_id)
        row = await self.store.item(task_id, item_id)
        meta = await self._dataset_of(task)
        if row.meta.get(items.PATH_KEY):
            file = await asyncio.to_thread(items.image_file, meta, row.meta)
            if thumb:
                try:
                    return await asyncio.to_thread(explorer.thumbnail, file, thumb)
                except DatasetError as exc:
                    raise LabelingError(str(exc)) from exc
            return file, ""
        values = await asyncio.to_thread(items.table_row, meta, row.meta)
        return json.dumps(values).encode("utf-8"), "application/json"

    # ---------------------------------------------------------------- annotations

    async def annotate(
        self, project_id: str, task_id: str, item_id: str, user: User, label: str, boxes: list[dict[str, Any]]
    ) -> dict[str, Any]:
        task = await self.store.get_task(project_id, task_id)
        if label not in {c["name"] for c in task.classes}:
            raise LabelingError(f"{label!r} is not a class of this task")
        if boxes and "box" not in task.tools:
            raise LabelingError("This task has no box tool")
        row = await self.store.item(task_id, item_id)
        _check_boxes(boxes, row.width, row.height)
        return views.annotation(await self.store.annotate(task_id, item_id, user, label, boxes))

    async def delete_annotation(self, project_id: str, task_id: str, annotation_id: str, user_id: str) -> None:
        await self.store.get_task(project_id, task_id)
        await self.store.delete_annotation(task_id, annotation_id, user_id)

    async def skip(self, project_id: str, task_id: str, item_id: str, user_id: str) -> None:
        await self.store.get_task(project_id, task_id)
        await self.store.skip(task_id, item_id, user_id)

    async def disagreements(self, project_id: str, task_id: str, limit: int, cursor: str | None) -> dict[str, Any]:
        """Items given more than one distinct label, in queue position order, paged by offset."""
        await self.store.get_task(project_id, task_id)
        notes = await self.store.annotations(task_id)
        labels = agreement.labels_by_item((a.item_id, a.user_id, a.label) for a in notes)
        names = {a.user_id: a.user_name for a in notes}
        wanted = set(agreement.disagreeing_items(labels))
        rows = [r for r in await self.store.items(task_id) if r.item_id in wanted]
        if cursor is not None and not cursor.isdigit():
            raise LabelingError("Invalid cursor")
        start = int(cursor or 0)
        page = rows[start : start + limit]
        out = [
            {
                "item_id": r.item_id,
                "file_name": r.file_name,
                "labels": [{"user_name": names[u], "label": lab} for u, lab in labels[r.item_id].items()],
            }
            for r in page
        ]
        return {"items": out, "next_cursor": str(start + limit) if start + limit < len(rows) else None}

    async def export(self, project_id: str, task_id: str, fmt: str) -> tuple[bytes, str, str]:
        task = await self.store.get_task(project_id, task_id)
        rows = [views.export_item(r) for r in await self.store.items(task_id)]
        notes = [views.annotation(a) for a in await self.store.annotations(task_id)]
        task_view = {"id": task.id, "tools": task.tools, "classes": task.classes}
        return await asyncio.to_thread(export_annotations, fmt, task_view, rows, notes)

    # ---------------------------------------------------------------- new dataset version

    async def save_version(self, project_id: str, task_id: str, note: str, rule: str, user: User) -> dict[str, Any]:
        """Start a job that writes the labelled items as the next version of the task's dataset."""
        task = await self.store.get_task(project_id, task_id)
        await self._dataset_of(task)
        if not await self.store.annotations(task_id):
            raise LabelingError("Nothing is labelled yet")
        config = LabelingVersionConfig(project_id=project_id, task_id=task_id, task_name=task.name, note=note, rule=rule)
        started = await self.jobs.start_data_job(config, f"Save labels of {task.name}", project_id, user[0])
        return {"job_id": str(started["job_id"]), "execution_id": started.get("execution_id")}
