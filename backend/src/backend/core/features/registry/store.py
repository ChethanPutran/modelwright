"""The model registry store: registered models and their numbered versions, per project (d21 Models).

A registered model has a name (unique in its project), a task and a description. Each version points at a model
artifact a run of the project recorded (``model_uri``), keeps the run and step that made it, a stage (staging,
production, archived or none) and its model card. The tables live in the run-store database (Alembic revision 0010).
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Integer, String, Text, UniqueConstraint, case, delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from backend.core.platform.database.base import create_engine

logger = logging.getLogger(__name__)

STAGES = ("staging", "production", "archived")
PRODUCTION = "production"
ARCHIVED = "archived"


class RegistryError(ValueError):
    """A registry request that cannot be done, explained."""


class RegistryNotFoundError(RegistryError):
    """No such model or version in the project."""


class RegistryConflictError(RegistryError):
    """The name is already taken in the project."""


class Base(DeclarativeBase):
    pass


class RegisteredModelRow(Base):
    __tablename__ = "registered_models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    name: Mapped[str] = mapped_column(String(64))
    task: Mapped[str] = mapped_column(String(32))
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    __table_args__ = (UniqueConstraint("project_id", "name", name="uq_registered_models_project_name"),)


class ModelVersionRow(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    model_name: Mapped[str] = mapped_column(String(64))
    version: Mapped[int] = mapped_column(Integer)
    model_uri: Mapped[str] = mapped_column(Text)
    stage: Mapped[str | None] = mapped_column(String(16), nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    execution_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    node_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_by: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    card: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    card_updated_by: Mapped[str | None] = mapped_column(String(255), nullable=True)
    card_updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        UniqueConstraint("project_id", "model_name", "version", name="uq_model_versions_project_name_version"),
    )


def _utc(value: datetime | None) -> datetime | None:
    """Times are stored in UTC; SQLite returns them without a zone."""
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _model_view(row: RegisteredModelRow) -> dict[str, Any]:
    return {
        "name": row.name,
        "task": row.task,
        "description": row.description,
        "created_by": row.created_by,
        "created_at": _utc(row.created_at),
        "updated_at": _utc(row.updated_at),
    }


def _version_view(row: ModelVersionRow) -> dict[str, Any]:
    return {
        "model_name": row.model_name,
        "version": row.version,
        "model_uri": row.model_uri,
        "stage": row.stage,
        "description": row.description,
        "execution_id": row.execution_id,
        "node_id": row.node_id,
        "created_by": row.created_by,
        "created_at": _utc(row.created_at),
        "updated_at": _utc(row.updated_at),
        "card": row.card,
        "card_updated_by": row.card_updated_by,
        "card_updated_at": _utc(row.card_updated_at),
    }


class RegistryStore:
    """Async store of registered models and versions; every call is limited to one project."""

    def __init__(self, url: str) -> None:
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

    async def list_models(self, project_id: str) -> list[dict[str, Any]]:
        """The project's models, most recently changed first, each with its ``versions`` (newest first)."""
        await self.ready()
        async with self._session() as session:
            models = (
                await session.execute(
                    select(RegisteredModelRow)
                    .where(RegisteredModelRow.project_id == project_id)
                    .order_by(RegisteredModelRow.updated_at.desc())
                )
            ).scalars()
            versions = (
                await session.execute(
                    select(ModelVersionRow)
                    .where(ModelVersionRow.project_id == project_id)
                    .order_by(ModelVersionRow.version.desc())
                )
            ).scalars()
            by_model: dict[str, list[dict[str, Any]]] = {}
            for version in versions:
                by_model.setdefault(version.model_name, []).append(_version_view(version))
            return [{**_model_view(m), "versions": by_model.get(m.name, [])} for m in models]

    async def get_model(self, project_id: str, name: str) -> dict[str, Any]:
        """One model with its ``versions`` (newest first); raises ``RegistryNotFoundError``."""
        await self.ready()
        async with self._session() as session:
            row = await self._model(session, project_id, name)
            versions = (
                await session.execute(
                    select(ModelVersionRow)
                    .where(ModelVersionRow.project_id == project_id, ModelVersionRow.model_name == name)
                    .order_by(ModelVersionRow.version.desc())
                )
            ).scalars()
            return {**_model_view(row), "versions": [_version_view(v) for v in versions]}

    async def create_model(
        self, project_id: str, name: str, task: str, description: str | None, created_by: str | None
    ) -> dict[str, Any]:
        """Register a model; raises ``RegistryConflictError`` when the name is taken in the project."""
        await self.ready()
        now = datetime.now(UTC)
        try:
            async with self._session() as session, session.begin():
                session.add(
                    RegisteredModelRow(
                        project_id=project_id,
                        name=name,
                        task=task,
                        description=description,
                        created_by=created_by,
                        created_at=now,
                        updated_at=now,
                    )
                )
        except IntegrityError as exc:
            raise RegistryConflictError(f"A model named '{name}' is already registered in this project") from exc
        logger.info("Registered model %s in project %s", name, project_id)
        return await self.get_model(project_id, name)

    async def add_version(
        self,
        project_id: str,
        name: str,
        model_uri: str,
        *,
        stage: str | None = None,
        description: str | None = None,
        execution_id: str | None = None,
        node_id: str | None = None,
        created_by: str | None = None,
    ) -> dict[str, Any]:
        """Add the next version of a model; promoting it to production archives the current production version."""
        await self.ready()
        now = datetime.now(UTC)
        try:
            async with self._session() as session, session.begin():
                model = await self._model(session, project_id, name)
                latest = (
                    await session.execute(
                        select(func.max(ModelVersionRow.version)).where(
                            ModelVersionRow.project_id == project_id, ModelVersionRow.model_name == name
                        )
                    )
                ).scalar_one_or_none()
                if stage == PRODUCTION:
                    await self._archive_production(session, project_id, name, now)
                row = ModelVersionRow(
                    project_id=project_id,
                    model_name=name,
                    version=int(latest or 0) + 1,
                    model_uri=model_uri,
                    stage=stage,
                    description=description,
                    execution_id=execution_id,
                    node_id=node_id,
                    created_by=created_by,
                    created_at=now,
                    updated_at=now,
                )
                session.add(row)
                model.updated_at = now
        except IntegrityError as exc:  # two registrations at once took the same number
            raise RegistryConflictError(f"Another version of '{name}' was registered at the same time; retry") from exc
        logger.info("Registered %s v%d (%s) in project %s", name, row.version, model_uri, project_id)
        return _version_view(row)

    async def get_version(self, project_id: str, name: str, version: int) -> dict[str, Any]:
        await self.ready()
        async with self._session() as session:
            return _version_view(await self._version(session, project_id, name, version))

    async def update_version(
        self, project_id: str, name: str, version: int, *, stage: str | None = None, description: str | None = None
    ) -> dict[str, Any]:
        """Change a version's stage and/or description (None leaves a field as it is)."""
        await self.ready()
        now = datetime.now(UTC)
        async with self._session() as session, session.begin():
            row = await self._version(session, project_id, name, version)
            if stage is not None and stage != row.stage:
                if stage == PRODUCTION:
                    await self._archive_production(session, project_id, name, now)
                row.stage = stage
            if description is not None:
                row.description = description
            row.updated_at = now
            model = await self._model(session, project_id, name)
            model.updated_at = now
        return _version_view(row)

    async def set_card(
        self, project_id: str, name: str, version: int, card: dict[str, Any], updated_by: str | None
    ) -> dict[str, Any]:
        await self.ready()
        now = datetime.now(UTC)
        async with self._session() as session, session.begin():
            row = await self._version(session, project_id, name, version)
            row.card = card
            row.card_updated_by = updated_by
            row.card_updated_at = now
        return _version_view(row)

    async def delete_version(self, project_id: str, name: str, version: int) -> dict[str, Any]:
        """Remove one version from the registry (its model files stay with the run). Returns the deleted version."""
        await self.ready()
        async with self._session() as session, session.begin():
            row = await self._version(session, project_id, name, version)
            await session.delete(row)
            model = await self._model(session, project_id, name)
            model.updated_at = datetime.now(UTC)
        return _version_view(row)

    async def delete_model(self, project_id: str, name: str) -> dict[str, Any]:
        """Remove a model and all its versions from the registry (model files stay with their runs)."""
        await self.ready()
        async with self._session() as session, session.begin():
            row = await self._model(session, project_id, name)
            await session.execute(
                delete(ModelVersionRow).where(
                    ModelVersionRow.project_id == project_id, ModelVersionRow.model_name == name
                )
            )
            await session.delete(row)
        return _model_view(row)

    async def versions_by_uri(self, project_id: str, model_uri: str) -> list[dict[str, Any]]:
        """Versions registered from ``model_uri``: which model and version a path is. When an artifact is registered
        more than once (under several models, or twice), the first entry names it: a production version, else the
        earliest registration, so a screen's title does not change when someone registers it again (ISS-0268)."""
        await self.ready()
        async with self._session() as session:
            rows = (
                await session.execute(
                    select(ModelVersionRow)
                    .where(ModelVersionRow.project_id == project_id, ModelVersionRow.model_uri == model_uri)
                    .order_by(
                        case((ModelVersionRow.stage == "production", 0), else_=1),
                        ModelVersionRow.created_at,
                        ModelVersionRow.model_name,
                        ModelVersionRow.version,
                    )
                )
            ).scalars()
            return [_version_view(r) for r in rows]

    @staticmethod
    async def _model(session: AsyncSession, project_id: str, name: str) -> RegisteredModelRow:
        row = (
            await session.execute(
                select(RegisteredModelRow).where(
                    RegisteredModelRow.project_id == project_id, RegisteredModelRow.name == name
                )
            )
        ).scalar_one_or_none()
        if row is None:
            raise RegistryNotFoundError(f"Model '{name}' not found")
        return row

    @staticmethod
    async def _version(session: AsyncSession, project_id: str, name: str, version: int) -> ModelVersionRow:
        row = (
            await session.execute(
                select(ModelVersionRow).where(
                    ModelVersionRow.project_id == project_id,
                    ModelVersionRow.model_name == name,
                    ModelVersionRow.version == version,
                )
            )
        ).scalar_one_or_none()
        if row is None:
            raise RegistryNotFoundError(f"Model '{name}' has no version {version}")
        return row

    @staticmethod
    async def _archive_production(session: AsyncSession, project_id: str, name: str, now: datetime) -> None:
        """One production version per model: the current one is archived when another is promoted."""
        current = (
            await session.execute(
                select(ModelVersionRow).where(
                    ModelVersionRow.project_id == project_id,
                    ModelVersionRow.model_name == name,
                    ModelVersionRow.stage == PRODUCTION,
                )
            )
        ).scalars()
        for row in current:
            row.stage = ARCHIVED
            row.updated_at = now


_store: RegistryStore | None = None


def get_registry_store() -> RegistryStore:
    global _store
    if _store is None:
        from backend.core.platform.database.base import default_url

        _store = RegistryStore(default_url())
    return _store


async def reset_registry_store() -> None:
    """Tests and shutdown: drop the cached store so the next call reads the settings again."""
    global _store
    if _store is not None:
        await _store.close()
    _store = None
