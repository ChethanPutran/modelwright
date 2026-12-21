"""Classroom tables (Alembic revision 0031): the course, students, assignments, submissions and bundles of a project."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import DateTime, Float, Integer, String, Text, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import Mapped, mapped_column

from backend.core.platform.database.base import Base, create_engine

ASSIGNMENT_PREFIX = "as_"
BUNDLE_PREFIX = "cb_"


class ClassroomRecordNotFoundError(LookupError):
    """No such row in the project."""


class ClassroomRow(Base):
    __tablename__ = "classrooms"

    project_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    code: Mapped[str] = mapped_column(String(32))
    title: Mapped[str] = mapped_column(String(120))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class StudentRow(Base):
    __tablename__ = "classroom_students"

    project_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    enrolled_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class BundleRow(Base):
    __tablename__ = "classroom_bundles"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    title: Mapped[str] = mapped_column(String(200))
    export_id: Mapped[str] = mapped_column(String(64))
    file_name: Mapped[str] = mapped_column(String(255))
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class AssignmentRow(Base):
    __tablename__ = "classroom_assignments"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    title: Mapped[str] = mapped_column(String(120))
    brief: Mapped[str] = mapped_column(Text)
    starting_point: Mapped[str] = mapped_column(String(500))
    due_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    starter_bundle_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    gpu_quota_hours: Mapped[float] = mapped_column(Float)
    metric_name: Mapped[str] = mapped_column(String(64))
    metric_label: Mapped[str] = mapped_column(String(64))
    metric_direction: Mapped[str] = mapped_column(String(3))
    baseline_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    reminders_sent: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class SubmissionRow(Base):
    __tablename__ = "classroom_submissions"

    assignment_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    status: Mapped[str] = mapped_column(String(16))
    execution_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    model_name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    metric_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    gpu_hours_used: Mapped[float] = mapped_column(Float)
    validation_errors: Mapped[int | None] = mapped_column(Integer, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


def _utc(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _assignment(row: AssignmentRow) -> dict[str, Any]:
    return {
        "id": row.id,
        "project_id": row.project_id,
        "title": row.title,
        "brief": row.brief,
        "starting_point": row.starting_point,
        "due_at": _utc(row.due_at),
        "starter_bundle_id": row.starter_bundle_id,
        "gpu_quota_hours": row.gpu_quota_hours,
        "metric": {"name": row.metric_name, "label": row.metric_label, "direction": row.metric_direction},
        "baseline_value": row.baseline_value,
        "reminders_sent": row.reminders_sent,
    }


def _bundle(row: BundleRow) -> dict[str, Any]:
    return {
        "id": row.id,
        "title": row.title,
        "export_id": row.export_id,
        "file_name": row.file_name,
        "published_at": _utc(row.published_at),
    }


def _submission(row: SubmissionRow) -> dict[str, Any]:
    return {
        "user_id": row.user_id,
        "status": row.status,
        "execution_id": row.execution_id,
        "model_name": row.model_name,
        "metric_value": row.metric_value,
        "gpu_hours_used": row.gpu_hours_used,
        "validation_errors": row.validation_errors,
    }


class ClassroomStore:
    """Async store of the classroom tables; every read and write names the project."""

    def __init__(self, url: str) -> None:
        self._engine: AsyncEngine = create_engine(url)
        self._session = async_sessionmaker(self._engine, expire_on_commit=False)
        self._ready = False
        self._lock = asyncio.Lock()

    async def ready(self) -> None:
        """Apply pending migrations once."""
        if self._ready:
            return
        async with self._lock:
            if not self._ready:
                from backend.core.platform.database.base import migrate_engine

                await migrate_engine(self._engine)
                self._ready = True

    async def close(self) -> None:
        """Dispose of the engine."""
        await self._engine.dispose()

    async def _run(self, work: Any) -> Any:
        await self.ready()
        async with self._session() as session, session.begin():
            return await work(session)

    # --- course and students -------------------------------------------------

    async def classroom(self, project_id: str) -> dict[str, Any] | None:
        """The project's course (code, title) or None."""

        async def work(session: AsyncSession) -> dict[str, Any] | None:
            row = await session.get(ClassroomRow, project_id)
            return None if row is None else {"project_id": row.project_id, "code": row.code, "title": row.title}

        result: dict[str, Any] | None = await self._run(work)
        return result

    async def set_classroom(self, project_id: str, code: str, title: str) -> None:
        """Create the project's course or change its code and title."""

        async def work(session: AsyncSession) -> None:
            row = await session.get(ClassroomRow, project_id)
            if row is None:
                session.add(ClassroomRow(project_id=project_id, code=code, title=title, created_at=datetime.now(UTC)))
            else:
                row.code, row.title = code, title

        await self._run(work)

    async def students(self, project_id: str) -> list[dict[str, str]]:
        """Enrolled students, by name."""

        async def work(session: AsyncSession) -> list[dict[str, str]]:
            rows = (
                await session.execute(
                    select(StudentRow).where(StudentRow.project_id == project_id).order_by(StudentRow.name)
                )
            ).scalars()
            return [{"user_id": r.user_id, "name": r.name} for r in rows]

        result: list[dict[str, str]] = await self._run(work)
        return result

    async def enrol(self, project_id: str, user_id: str, name: str) -> None:
        """Enrol a student (or rename the enrolled one)."""

        async def work(session: AsyncSession) -> None:
            row = await session.get(StudentRow, (project_id, user_id))
            if row is None:
                session.add(
                    StudentRow(project_id=project_id, user_id=user_id, name=name, enrolled_at=datetime.now(UTC))
                )
            else:
                row.name = name

        await self._run(work)

    # --- assignments and submissions ----------------------------------------------

    async def assignments(self, project_id: str) -> list[dict[str, Any]]:
        """The project's assignments, soonest due first."""

        async def work(session: AsyncSession) -> list[dict[str, Any]]:
            rows = (
                await session.execute(
                    select(AssignmentRow).where(AssignmentRow.project_id == project_id).order_by(AssignmentRow.due_at)
                )
            ).scalars()
            return [_assignment(r) for r in rows]

        result: list[dict[str, Any]] = await self._run(work)
        return result

    async def assignment(self, project_id: str, assignment_id: str) -> dict[str, Any]:
        """One assignment of the project; raises ``ClassroomRecordNotFoundError``."""

        async def work(session: AsyncSession) -> dict[str, Any]:
            row = await session.get(AssignmentRow, assignment_id)
            if row is None or row.project_id != project_id:
                raise ClassroomRecordNotFoundError(f"Assignment {assignment_id} not found")
            return _assignment(row)

        result: dict[str, Any] = await self._run(work)
        return result

    async def add_assignment(self, project_id: str, fields: dict[str, Any]) -> dict[str, Any]:
        """Insert an assignment (``fields`` are its columns); returns its view."""
        assignment_id = ASSIGNMENT_PREFIX + uuid.uuid4().hex[:10]

        async def work(session: AsyncSession) -> None:
            session.add(
                AssignmentRow(
                    id=assignment_id, project_id=project_id, reminders_sent=0, created_at=datetime.now(UTC), **fields
                )
            )

        await self._run(work)
        return await self.assignment(project_id, assignment_id)

    async def submissions(self, assignment_id: str) -> list[dict[str, Any]]:
        """Every student's submission row of an assignment."""

        async def work(session: AsyncSession) -> list[dict[str, Any]]:
            rows = (
                await session.execute(select(SubmissionRow).where(SubmissionRow.assignment_id == assignment_id))
            ).scalars()
            return [_submission(r) for r in rows]

        result: list[dict[str, Any]] = await self._run(work)
        return result

    async def save_submission(self, assignment_id: str, user_id: str, fields: dict[str, Any]) -> dict[str, Any]:
        """Create or replace a student's submission; returns it."""

        async def work(session: AsyncSession) -> dict[str, Any]:
            row = await session.get(SubmissionRow, (assignment_id, user_id))
            if row is None:
                row = SubmissionRow(
                    assignment_id=assignment_id, user_id=user_id, **fields, updated_at=datetime.now(UTC)
                )
                session.add(row)
            else:
                for key, value in fields.items():
                    setattr(row, key, value)
                row.updated_at = datetime.now(UTC)
            return _submission(row)

        result: dict[str, Any] = await self._run(work)
        return result

    # --- bundles -------------------------------------------------------------------

    async def bundles(self, project_id: str) -> list[dict[str, Any]]:
        """Bundles published to the course, newest first."""

        async def work(session: AsyncSession) -> list[dict[str, Any]]:
            rows = (
                await session.execute(
                    select(BundleRow).where(BundleRow.project_id == project_id).order_by(BundleRow.published_at.desc())
                )
            ).scalars()
            return [_bundle(r) for r in rows]

        result: list[dict[str, Any]] = await self._run(work)
        return result

    async def bundle(self, project_id: str, bundle_id: str) -> dict[str, Any]:
        """One published bundle of the project; raises ``ClassroomRecordNotFoundError``."""

        async def work(session: AsyncSession) -> dict[str, Any]:
            row = await session.get(BundleRow, bundle_id)
            if row is None or row.project_id != project_id:
                raise ClassroomRecordNotFoundError(f"Bundle {bundle_id} not found")
            return _bundle(row)

        result: dict[str, Any] = await self._run(work)
        return result

    async def publish_bundle(self, project_id: str, title: str, export_id: str, file_name: str) -> dict[str, Any]:
        """Record a bundle as published to the course; returns it."""
        bundle_id = BUNDLE_PREFIX + uuid.uuid4().hex[:10]

        async def work(session: AsyncSession) -> None:
            session.add(
                BundleRow(
                    id=bundle_id,
                    project_id=project_id,
                    title=title,
                    export_id=export_id,
                    file_name=file_name,
                    published_at=datetime.now(UTC),
                )
            )

        await self._run(work)
        return await self.bundle(project_id, bundle_id)


_store: ClassroomStore | None = None


def get_classroom_store() -> ClassroomStore:
    """The process-wide store on the run-store database."""
    global _store
    if _store is None:
        from backend.core.platform.database.base import default_url

        _store = ClassroomStore(default_url())
    return _store


async def reset_classroom_store() -> None:
    """Tests and shutdown: drop the cached store so the next call reads the settings again."""
    global _store
    if _store is not None:
        await _store.close()
    _store = None
