"""Persistence of labeling tasks, items, annotations and skips (tables of revision 0014, in the run-store database).

Every read takes the project id, and a task of another project is reported as missing. A labeler has at most one
annotation per item: a new one replaces the labeler's earlier one and clears the labeler's skip of that item.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from backend.core.features.labeling.items import SourceItem
from backend.core.features.labeling.models import (
    AnnotationRow,
    LabelingForbiddenError,
    LabelingItemRow,
    LabelingNotFoundError,
    LabelingSkipRow,
    LabelingTaskRow,
)
from backend.core.platform.database.base import create_engine

TASK_PREFIX, ANNOTATION_PREFIX = "lt_", "an_"


def new_id(prefix: str) -> str:
    return f"{prefix}{uuid.uuid4().hex[:16]}"


def aware(value: datetime) -> datetime:
    """A stored time as UTC (SQLite drops the zone)."""
    return value if value.tzinfo else value.replace(tzinfo=UTC)


class LabelingStore:
    """Async store of the labeling tables; the schema is migrated on first use."""

    def __init__(self, url: str, migrate: bool = True) -> None:
        """``migrate=False``: the schema is known to be current (a data job's own store, ISS-0200), so it is not
        checked again (Alembic is not safe to run twice at once in one process)."""
        self.url = url
        self._engine: AsyncEngine = create_engine(url)
        self._session = async_sessionmaker(self._engine, expire_on_commit=False)
        self._ready = not migrate
        self._lock = asyncio.Lock()

    async def ready(self) -> None:
        if self._ready:
            return
        async with self._lock:
            if not self._ready:
                from backend.core.platform.database.base import migrate_engine

                await migrate_engine(self._engine)
                self._ready = True

    async def close(self) -> None:
        await self._engine.dispose()

    # ---------------------------------------------------------------- tasks

    async def create_task(self, task: LabelingTaskRow, items: Sequence[SourceItem]) -> LabelingTaskRow:
        """Store a task and its items (positions 1..n in the given order)."""
        await self.ready()
        async with self._session() as session, session.begin():
            session.add(task)
            await session.flush()
            session.add_all(
                LabelingItemRow(
                    task_id=task.id,
                    item_id=item.item_id,
                    position=position,
                    file_name=item.file_name[:512],
                    width=item.width,
                    height=item.height,
                    meta=item.metadata,
                    suggestion=None,
                )
                for position, item in enumerate(items, start=1)
            )
        return task

    async def list_tasks(self, project_id: str) -> list[LabelingTaskRow]:
        await self.ready()
        query = (
            select(LabelingTaskRow)
            .where(LabelingTaskRow.project_id == project_id)
            .order_by(LabelingTaskRow.created_at.desc())
        )
        async with self._session() as session:
            return list((await session.execute(query)).scalars().all())

    async def _task(self, session: AsyncSession, project_id: str, task_id: str) -> LabelingTaskRow:
        row = await session.get(LabelingTaskRow, task_id)
        if row is None or row.project_id != project_id:
            raise LabelingNotFoundError(f"No labeling task {task_id!r} in this project")
        return row

    async def get_task(self, project_id: str, task_id: str) -> LabelingTaskRow:
        await self.ready()
        async with self._session() as session:
            return await self._task(session, project_id, task_id)

    async def update_task(self, project_id: str, task_id: str, values: dict[str, Any]) -> LabelingTaskRow:
        """Set ``name``, ``task_label`` and/or ``classes`` of a task; returns the task."""
        await self.ready()
        async with self._session() as session, session.begin():
            row = await self._task(session, project_id, task_id)
            for key, value in values.items():
                setattr(row, key, value)
        return row

    async def delete_task(self, project_id: str, task_id: str) -> LabelingTaskRow:
        """Delete a task with its items, annotations and skips (children explicitly: SQLite does not enforce the
        cascades by default). Returns the deleted task."""
        await self.ready()
        async with self._session() as session, session.begin():
            row = await self._task(session, project_id, task_id)
            await session.execute(delete(LabelingSkipRow).where(LabelingSkipRow.task_id == task_id))
            await session.execute(delete(AnnotationRow).where(AnnotationRow.task_id == task_id))
            await session.execute(delete(LabelingItemRow).where(LabelingItemRow.task_id == task_id))
            await session.delete(row)
        return row

    # ---------------------------------------------------------------- items

    async def items(self, task_id: str) -> list[LabelingItemRow]:
        """The task's items in queue position order."""
        await self.ready()
        query = select(LabelingItemRow).where(LabelingItemRow.task_id == task_id).order_by(LabelingItemRow.position)
        async with self._session() as session:
            return list((await session.execute(query)).scalars().all())

    async def item(self, task_id: str, item_id: str) -> LabelingItemRow:
        await self.ready()
        async with self._session() as session:
            row = await session.get(LabelingItemRow, (task_id, item_id))
        if row is None:
            raise LabelingNotFoundError(f"No item {item_id!r} in this task")
        return row

    async def count_items(self, task_id: str) -> int:
        await self.ready()
        query = select(func.count()).select_from(LabelingItemRow).where(LabelingItemRow.task_id == task_id)
        async with self._session() as session:
            return int((await session.execute(query)).scalar_one())

    async def set_suggestions(self, task_id: str, suggestions: dict[str, dict[str, Any]], reorder: bool) -> None:
        """Cache the model's suggestions; with ``reorder`` the least confident items move to the front of the
        queue (items without a suggestion keep their order after them)."""
        await self.ready()
        async with self._session() as session, session.begin():
            rows = (
                (await session.execute(select(LabelingItemRow).where(LabelingItemRow.task_id == task_id)))
                .scalars()
                .all()
            )
            for row in rows:
                if row.item_id in suggestions:
                    row.suggestion = suggestions[row.item_id]
            if reorder:

                def key(row: LabelingItemRow) -> tuple[int, float, int]:
                    s = row.suggestion
                    return (0, float(s["confidence"]), row.position) if s else (1, 0.0, row.position)

                for position, row in enumerate(sorted(rows, key=key), start=1):
                    row.position = position

    # ---------------------------------------------------------------- annotations and skips

    async def annotations(self, task_id: str, item_id: str | None = None) -> list[AnnotationRow]:
        """The task's annotations (of one item), oldest first."""
        await self.ready()
        query = select(AnnotationRow).where(AnnotationRow.task_id == task_id)
        if item_id is not None:
            query = query.where(AnnotationRow.item_id == item_id)
        async with self._session() as session:
            return list((await session.execute(query.order_by(AnnotationRow.created_at, AnnotationRow.id))).scalars())

    async def annotate(
        self, task_id: str, item_id: str, user: tuple[str, str], label: str, boxes: list[dict[str, Any]]
    ) -> AnnotationRow:
        """The labeler's annotation of an item, replacing their earlier one; ``user`` is (id, name)."""
        await self.ready()
        row = AnnotationRow(
            id=new_id(ANNOTATION_PREFIX),
            task_id=task_id,
            item_id=item_id,
            user_id=user[0],
            user_name=user[1],
            label=label,
            boxes=boxes,
            created_at=datetime.now(UTC),
        )
        async with self._session() as session, session.begin():
            if await session.get(LabelingItemRow, (task_id, item_id)) is None:
                raise LabelingNotFoundError(f"No item {item_id!r} in this task")
            mine = (
                AnnotationRow.task_id == task_id,
                AnnotationRow.item_id == item_id,
                AnnotationRow.user_id == user[0],
            )
            await session.execute(delete(AnnotationRow).where(*mine))
            await session.execute(
                delete(LabelingSkipRow).where(
                    LabelingSkipRow.task_id == task_id,
                    LabelingSkipRow.item_id == item_id,
                    LabelingSkipRow.user_id == user[0],
                )
            )
            session.add(row)
        return row

    async def delete_annotation(self, task_id: str, annotation_id: str, user_id: str) -> AnnotationRow:
        """Remove one of the labeler's own annotations."""
        await self.ready()
        async with self._session() as session, session.begin():
            row = await session.get(AnnotationRow, annotation_id)
            if row is None or row.task_id != task_id:
                raise LabelingNotFoundError(f"No annotation {annotation_id!r} in this task")
            if row.user_id != user_id:
                raise LabelingForbiddenError("Only the labeler who made an annotation can undo it")
            await session.delete(row)
        return row

    async def skip(self, task_id: str, item_id: str, user_id: str) -> None:
        """Skip an item for one labeler (it moves to the end of their queue)."""
        await self.ready()
        async with self._session() as session, session.begin():
            if await session.get(LabelingItemRow, (task_id, item_id)) is None:
                raise LabelingNotFoundError(f"No item {item_id!r} in this task")
            row = await session.get(LabelingSkipRow, (task_id, item_id, user_id))
            if row is None:
                session.add(
                    LabelingSkipRow(task_id=task_id, item_id=item_id, user_id=user_id, skipped_at=datetime.now(UTC))
                )
            else:
                row.skipped_at = datetime.now(UTC)

    async def skips(self, task_id: str, user_id: str) -> dict[str, datetime]:
        """item id -> when the labeler skipped it."""
        await self.ready()
        query = select(LabelingSkipRow).where(LabelingSkipRow.task_id == task_id, LabelingSkipRow.user_id == user_id)
        async with self._session() as session:
            return {r.item_id: aware(r.skipped_at) for r in (await session.execute(query)).scalars()}


_store: LabelingStore | None = None


def get_labeling_store() -> LabelingStore:
    """The process's store on the run-store database (re-made when ``RUN_STORE_URL`` changes, as in tests)."""
    global _store
    from backend.core.platform.database.base import default_url

    url = default_url()
    if _store is None or _store.url != url:
        _store = LabelingStore(url)
    return _store


async def reset_labeling_store() -> None:
    """Tests and shutdown: drop the cached store."""
    global _store
    if _store is not None:
        await _store.close()
    _store = None
