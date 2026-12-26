"""Experiments and their runs (tables ``experiments`` and ``experiment_runs``, migration 0036).

An experiment row holds its checked definition and state; all its runs are stored when it is created, in the order they
start (seed by seed, so the arms can be compared early). Means, intervals and the time left are derived (``views.py``).
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, BigInteger, DateTime, Float, ForeignKey, Integer, String, Text, select
from sqlalchemy.orm import Mapped, mapped_column

from backend.core.features.experiments.models import ExperimentNotFoundError, ExperimentStatus, RunStatus
from backend.core.platform.database.base import Base
from backend.core.platform.db import MigratedStore, utc

ID_PREFIX = "exp_"
RUN_FIELDS = ("status", "execution_id", "metrics", "wall_seconds", "error", "started_at", "ended_at")


class ExperimentRow(Base):
    __tablename__ = "experiments"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    name: Mapped[str] = mapped_column(String(255))
    status: Mapped[str] = mapped_column(String(16))
    dataset: Mapped[str] = mapped_column(Text)
    dataset_path: Mapped[str] = mapped_column(Text)
    data_seed: Mapped[int] = mapped_column(BigInteger)
    seeds: Mapped[list[int]] = mapped_column(JSON)
    base_settings: Mapped[dict[str, Any]] = mapped_column(JSON)
    metric: Mapped[str] = mapped_column(String(64))
    direction: Mapped[str] = mapped_column(String(16))
    baseline: Mapped[str] = mapped_column(String(80))
    arms: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    parallel_runs: Mapped[int] = mapped_column(Integer)
    created_by_id: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ExperimentRunRow(Base):
    __tablename__ = "experiment_runs"

    experiment_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("experiments.id", ondelete="CASCADE"), primary_key=True
    )
    number: Mapped[int] = mapped_column(Integer, primary_key=True)
    arm: Mapped[str] = mapped_column(String(80))
    seed: Mapped[int] = mapped_column(BigInteger)
    status: Mapped[str] = mapped_column(String(16))
    execution_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    metrics: Mapped[dict[str, float]] = mapped_column(JSON)
    wall_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


def _dict(row: ExperimentRow | ExperimentRunRow) -> dict[str, Any]:
    values = {c.name: getattr(row, c.name) for c in row.__table__.columns}
    return {k: utc(v) if isinstance(v, datetime) else v for k, v in values.items()}


class ExperimentStore(MigratedStore):
    """Experiments of all projects; reads by id take the caller's project (None only for the runner)."""

    async def create(self, project_id: str, definition: dict[str, Any], user_id: str) -> dict[str, Any]:
        """Store a running experiment and its queued runs, one per seed and arm."""
        await self.ready()
        row = ExperimentRow(
            id=f"{ID_PREFIX}{uuid.uuid4().hex[:12]}",
            project_id=project_id,
            status=ExperimentStatus.RUNNING,
            created_by_id=user_id,
            created_at=datetime.now(UTC),
            ended_at=None,
            **definition,
        )
        pairs = [(arm["label"], seed) for seed in definition["seeds"] for arm in definition["arms"]]
        async with self._session() as session, session.begin():
            session.add(row)
            await session.flush()  # the runs refer to it
            session.add_all(
                ExperimentRunRow(
                    experiment_id=row.id, number=n, arm=arm, seed=seed, status=RunStatus.QUEUED, metrics={}
                )
                for n, (arm, seed) in enumerate(pairs, start=1)
            )
        return _dict(row)

    async def get(self, experiment_id: str, project_id: str | None) -> dict[str, Any]:
        """One experiment; raises ``ExperimentNotFoundError`` when unknown or in another project."""
        await self.ready()
        async with self._session() as session:
            row = await session.get(ExperimentRow, experiment_id)
        if row is None or (project_id is not None and row.project_id != project_id):
            raise ExperimentNotFoundError(experiment_id)
        return _dict(row)

    async def for_project(self, project_id: str, limit: int, offset: int) -> list[dict[str, Any]]:
        """A page of the project's experiments, newest first."""
        await self.ready()
        query = (
            select(ExperimentRow)
            .where(ExperimentRow.project_id == project_id)
            .order_by(ExperimentRow.created_at.desc(), ExperimentRow.id)
        )
        async with self._session() as session:
            return [_dict(r) for r in (await session.execute(query.offset(offset).limit(limit))).scalars()]

    async def unfinished(self) -> list[dict[str, Any]]:
        """Experiments of every project that are running or paused (resumed when the server starts)."""
        await self.ready()
        live = [ExperimentStatus.RUNNING, ExperimentStatus.PAUSED]
        async with self._session() as session:
            rows = (await session.execute(select(ExperimentRow).where(ExperimentRow.status.in_(live)))).scalars()
            return [_dict(r) for r in rows]

    async def set_status(self, experiment_id: str, status: ExperimentStatus, ended: bool = False) -> None:
        await self.ready()
        async with self._session() as session, session.begin():
            row = await session.get(ExperimentRow, experiment_id)
            if row is None:
                raise ExperimentNotFoundError(experiment_id)
            row.status = status
            if ended:
                row.ended_at = datetime.now(UTC)

    async def runs(self, experiment_id: str) -> list[dict[str, Any]]:
        """The experiment's runs in the order they start."""
        await self.ready()
        query = (
            select(ExperimentRunRow)
            .where(ExperimentRunRow.experiment_id == experiment_id)
            .order_by(ExperimentRunRow.number)
        )
        async with self._session() as session:
            return [_dict(r) for r in (await session.execute(query)).scalars()]

    async def update_run(self, experiment_id: str, number: int, **changes: Any) -> None:
        """Set some of a run's ``RUN_FIELDS``."""
        if unknown := set(changes) - set(RUN_FIELDS):
            raise ValueError(f"Unknown run fields: {sorted(unknown)}")
        await self.ready()
        async with self._session() as session, session.begin():
            row = await session.get(ExperimentRunRow, (experiment_id, number))
            if row is None:
                raise ExperimentNotFoundError(f"{experiment_id} run {number}")
            for name, value in changes.items():
                setattr(row, name, value)


_store: ExperimentStore | None = None


def get_experiment_store() -> ExperimentStore:
    """The process's store on the current run-store database."""
    global _store
    from backend.core.platform.database.base import default_url

    url = default_url()
    if _store is None or _store.url != url:  # RUN_STORE_URL changed (tests point it at a temporary database)
        _store = ExperimentStore(url)
    return _store


async def reset_experiment_store() -> None:
    """Tests and shutdown: drop the cached store."""
    global _store
    if _store is not None:
        await _store.close()
    _store = None
