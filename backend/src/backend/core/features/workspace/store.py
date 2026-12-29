"""Saved pipelines and notification read state, in the run-store database (Alembic revisions 0009 and 0015).

A saved pipeline is the Workspace canvas of a project: a document of stage nodes and edges, with a revision number
for optimistic concurrency. ``kind`` tells the training pipelines (the Workspace canvas, the default) from the data
pipelines (``core/features/data_pipelines``) and the data generators (``core/features/data_generators``); every method works on one kind, so neither screen sees the other's documents.
Notifications are derived from runs (``core/features/workspace/notifications.py``); only whether a user has read one is stored
here.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Integer, String, delete, func, select
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from backend.core.features.workspace.people import actor_ref
from backend.core.platform.database.base import create_engine
from backend.core.platform.db import utc

TRAINING = "training"
DATA = "data"
GENERATOR = "generator"  # data generators (core/features/data_generators, D25)
ID_PREFIX = {TRAINING: "pl", DATA: "dp", GENERATOR: "dg"}


class DefinitionNotFoundError(LookupError):
    """No saved pipeline with that id in the project."""


class RevisionConflictError(ValueError):
    """The canvas was saved from an older revision than the stored one."""


class _Base(DeclarativeBase):
    pass


class PipelineDefinitionRow(_Base):
    __tablename__ = "pipeline_definitions"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    kind: Mapped[str] = mapped_column(String(16), default=TRAINING, server_default=TRAINING)
    name: Mapped[str] = mapped_column(String(255))
    revision: Mapped[int] = mapped_column(Integer)
    document: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_by_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    updated_by_name: Mapped[str | None] = mapped_column(String(255), nullable=True)


class PipelineRevisionRow(_Base):
    """One saved revision of a definition: its name and document as they were (migration 0028)."""

    __tablename__ = "pipeline_definition_revisions"

    definition_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    revision: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(255))
    document: Mapped[dict[str, Any]] = mapped_column(JSON)
    saved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class NotificationRead(_Base):
    __tablename__ = "notification_reads"

    subject: Mapped[str] = mapped_column(String(255), primary_key=True)
    notification_id: Mapped[str] = mapped_column(String(80), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    read: Mapped[bool] = mapped_column(Boolean)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


def _aware(value: datetime) -> datetime:
    """SQLite returns naive datetimes; everything here is UTC."""
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _definition(row: PipelineDefinitionRow) -> dict[str, Any]:
    return {
        "id": row.id,
        "project_id": row.project_id,
        "kind": row.kind,
        "name": row.name,
        "revision": row.revision,
        "document": row.document,
        "created_at": _aware(row.created_at),
        "updated_at": _aware(row.updated_at),
        "updated_by": actor_ref(row.updated_by_id, row.updated_by_name),
    }


def _snapshot(row: PipelineDefinitionRow) -> PipelineRevisionRow:
    return PipelineRevisionRow(
        definition_id=row.id, revision=row.revision, name=row.name, document=row.document, saved_at=row.updated_at
    )


class WorkspaceStore:
    """Async store of saved pipelines and notification reads; the schema is migrated on first use."""

    def __init__(self, url: str) -> None:
        self.url = url
        self._engine: AsyncEngine = create_engine(url)
        self._session = async_sessionmaker(self._engine, expire_on_commit=False)
        self._ready = False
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

    # --- saved pipelines -------------------------------------------------------------------------------------------

    async def list_definitions(self, project_id: str, kind: str = TRAINING) -> list[dict[str, Any]]:
        """The project's saved pipelines of ``kind``, most recently edited first."""
        await self.ready()
        async with self._session() as session:
            rows = await session.execute(
                select(PipelineDefinitionRow)
                .where(PipelineDefinitionRow.project_id == project_id, PipelineDefinitionRow.kind == kind)
                .order_by(PipelineDefinitionRow.updated_at.desc())
            )
            return [_definition(row) for row in rows.scalars()]

    async def count_definitions(self, project_id: str, kind: str = TRAINING) -> int:
        await self.ready()
        async with self._session() as session:
            query = select(func.count()).where(
                PipelineDefinitionRow.project_id == project_id, PipelineDefinitionRow.kind == kind
            )
            return int((await session.execute(query)).scalar_one())

    async def get_definition(self, project_id: str, definition_id: str, kind: str = TRAINING) -> dict[str, Any]:
        await self.ready()
        async with self._session() as session:
            row = await session.get(PipelineDefinitionRow, definition_id)
        if row is None or row.project_id != project_id or row.kind != kind:
            raise DefinitionNotFoundError(f"No saved pipeline {definition_id!r} in this project")
        return _definition(row)

    async def get_revision(
        self, project_id: str, definition_id: str, revision: int, kind: str = TRAINING
    ) -> dict[str, Any]:
        """The definition as it was saved at ``revision`` (``DefinitionNotFoundError`` when it, or that revision, does
        not exist; a revision saved before revisions were kept cannot be read)."""
        current = await self.get_definition(project_id, definition_id, kind)
        if revision == current["revision"]:
            return current
        async with self._session() as session:
            row = await session.get(PipelineRevisionRow, (definition_id, revision))
        if row is None:
            raise DefinitionNotFoundError(
                f"Pipeline {definition_id!r} has no revision {revision} (it is at {current['revision']}; revisions "
                "saved before revisions were kept cannot be read)"
            )
        return {**current, "revision": row.revision, "name": row.name, "document": row.document}

    async def list_revisions(self, project_id: str, definition_id: str, kind: str = TRAINING) -> list[dict[str, Any]]:
        """The saved revisions of a pipeline, newest first: ``{revision, name, saved_at}``."""
        await self.get_definition(project_id, definition_id, kind)
        async with self._session() as session:
            rows = (
                await session.execute(
                    select(PipelineRevisionRow)
                    .where(PipelineRevisionRow.definition_id == definition_id)
                    .order_by(PipelineRevisionRow.revision.desc())
                )
            ).scalars()
            return [{"revision": r.revision, "name": r.name, "saved_at": utc(r.saved_at)} for r in rows]

    async def create_definition(
        self,
        project_id: str,
        name: str,
        document: dict[str, Any],
        actor: dict[str, Any] | None,
        kind: str = TRAINING,
    ) -> dict[str, Any]:
        await self.ready()
        now = datetime.now(UTC)
        row = PipelineDefinitionRow(
            id=f"{ID_PREFIX.get(kind, 'pl')}_{uuid.uuid4().hex[:12]}",
            project_id=project_id,
            kind=kind,
            name=name,
            revision=1,
            document=document,
            created_at=now,
            updated_at=now,
            updated_by_id=(actor or {}).get("user_id"),
            updated_by_name=(actor or {}).get("name"),
        )
        async with self._session() as session, session.begin():
            session.add(row)
            session.add(_snapshot(row))
        return _definition(row)

    async def update_definition(
        self,
        project_id: str,
        definition_id: str,
        name: str,
        document: dict[str, Any],
        base_revision: int,
        actor: dict[str, Any] | None,
        kind: str = TRAINING,
    ) -> dict[str, Any]:
        """Replace the document; raises RevisionConflictError unless ``base_revision`` is the stored revision."""
        await self.ready()
        async with self._session() as session, session.begin():
            row = await session.get(PipelineDefinitionRow, definition_id, with_for_update=True)
            if row is None or row.project_id != project_id or row.kind != kind:
                raise DefinitionNotFoundError(f"No saved pipeline {definition_id!r} in this project")
            if row.revision != base_revision:
                raise RevisionConflictError(
                    f"The pipeline was saved by someone else (revision {row.revision}, yours {base_revision}); "
                    "reload it and apply your change again"
                )
            row.name = name
            row.document = document
            row.revision += 1
            row.updated_at = datetime.now(UTC)
            row.updated_by_id = (actor or {}).get("user_id")
            row.updated_by_name = (actor or {}).get("name")
            session.add(_snapshot(row))
        return _definition(row)

    async def delete_definition(self, project_id: str, definition_id: str, kind: str = TRAINING) -> None:
        await self.ready()
        async with self._session() as session, session.begin():
            row = await session.get(PipelineDefinitionRow, definition_id)
            if row is None or row.project_id != project_id or row.kind != kind:
                raise DefinitionNotFoundError(f"No saved pipeline {definition_id!r} in this project")
            await session.delete(row)
            await session.execute(delete(PipelineRevisionRow).where(PipelineRevisionRow.definition_id == definition_id))

    # --- notification read state -----------------------------------------------------------------------------------

    async def read_state(self, subject: str, project_id: str) -> dict[str, bool]:
        """Notification id -> read, for the ones the user marked in the project."""
        await self.ready()
        async with self._session() as session:
            rows = await session.execute(
                select(NotificationRead).where(
                    NotificationRead.subject == subject, NotificationRead.project_id == project_id
                )
            )
            return {row.notification_id: row.read for row in rows.scalars()}

    async def set_read(self, subject: str, project_id: str, notification_ids: list[str], read: bool) -> None:
        await self.ready()
        now = datetime.now(UTC)
        async with self._session() as session, session.begin():
            for notification_id in notification_ids:
                row = await session.get(NotificationRead, (subject, notification_id))
                if row is None:
                    session.add(
                        NotificationRead(
                            subject=subject,
                            notification_id=notification_id,
                            project_id=project_id,
                            read=read,
                            updated_at=now,
                        )
                    )
                else:
                    row.read, row.updated_at = read, now


_store: WorkspaceStore | None = None


def get_workspace_store() -> WorkspaceStore:
    global _store
    if _store is None:
        from backend.core.platform.database.base import default_url

        _store = WorkspaceStore(default_url())
    return _store


async def reset_workspace_store() -> None:
    """Tests: drop the cached store so the next call reads the settings again."""
    global _store
    if _store is not None:
        await _store.close()
    _store = None
