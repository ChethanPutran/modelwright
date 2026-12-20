"""Sweeps and their trials (tables ``sweeps`` and ``sweep_trials``, migration 0013).

A sweep row holds its definition (recipe and revision, strategy, objective, search space, pruner, limits) and state;
a trial row its parameters, progress, objective value, per-epoch values (for the pruner) and the execution that runs
it. Counts, best trial, compute hours and ETA are derived from the trials (``views.py``).
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, delete, select
from sqlalchemy.orm import Mapped, mapped_column

from backend.core.features.sweeps.models import SweepNotFoundError, SweepStatus, TrialStatus
from backend.core.platform.database.base import Base
from backend.core.platform.db import MigratedStore, utc

SWEEP_ID_PREFIX = "sw_"
TRIAL_FIELDS = (
    "status",
    "params",
    "epochs_completed",
    "epochs_total",
    "objective_value",
    "intermediate_values",
    "execution_id",
    "started_at",
    "ended_at",
)


class SweepRow(Base):
    __tablename__ = "sweeps"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    name: Mapped[str] = mapped_column(String(255))
    recipe_id: Mapped[str] = mapped_column(String(32), index=True)
    recipe_revision: Mapped[int] = mapped_column(Integer)
    pipeline_id: Mapped[str | None] = mapped_column(String(32), nullable=True)  # a saved pipeline to run (D22 §4.5)
    pipeline_revision: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(16))
    strategy: Mapped[str] = mapped_column(String(16))
    objective: Mapped[dict[str, Any]] = mapped_column(JSON)
    search_space: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    pruner: Mapped[dict[str, Any]] = mapped_column(JSON)
    max_trials: Mapped[int] = mapped_column(Integer)
    parallel_trials: Mapped[int] = mapped_column(Integer)
    created_by_id: Mapped[str] = mapped_column(String(255))
    created_by_name: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class SweepTrialRow(Base):
    __tablename__ = "sweep_trials"

    sweep_id: Mapped[str] = mapped_column(String(32), ForeignKey("sweeps.id", ondelete="CASCADE"), primary_key=True)
    number: Mapped[int] = mapped_column(Integer, primary_key=True)
    status: Mapped[str] = mapped_column(String(16))
    params: Mapped[dict[str, Any]] = mapped_column(JSON)
    epochs_completed: Mapped[int] = mapped_column(Integer)
    epochs_total: Mapped[int] = mapped_column(Integer)
    objective_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    intermediate_values: Mapped[dict[str, float]] = mapped_column(JSON)
    execution_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


SWEEP_COLUMNS = tuple(c.name for c in SweepRow.__table__.columns)


def _sweep(row: SweepRow) -> dict[str, Any]:
    out = {name: getattr(row, name) for name in SWEEP_COLUMNS}
    out["created_at"], out["ended_at"] = utc(row.created_at), utc(row.ended_at)
    return out


def _trial(row: SweepTrialRow) -> dict[str, Any]:
    out: dict[str, Any] = {"sweep_id": row.sweep_id, "number": row.number}
    out.update({name: getattr(row, name) for name in TRIAL_FIELDS})
    out["started_at"], out["ended_at"] = utc(row.started_at), utc(row.ended_at)
    out["intermediate_values"] = {int(k): float(v) for k, v in (row.intermediate_values or {}).items()}
    return out


class SweepStore(MigratedStore):
    """Sweeps of all projects; reads by id take the caller's project (None only for the runner and recovery)."""

    async def create(self, project_id: str, definition: dict[str, Any]) -> dict[str, Any]:
        """Store a new running sweep; ``definition`` holds the row's other columns."""
        await self.ready()
        row = SweepRow(
            id=f"{SWEEP_ID_PREFIX}{uuid.uuid4().hex[:12]}",
            project_id=project_id,
            status=SweepStatus.RUNNING,
            created_at=datetime.now(UTC),
            ended_at=None,
            **definition,
        )
        async with self._session() as session, session.begin():
            session.add(row)
        return _sweep(row)

    async def get(self, sweep_id: str, project_id: str | None) -> dict[str, Any]:
        """One sweep; raises ``SweepNotFoundError`` when unknown or in another project."""
        await self.ready()
        async with self._session() as session:
            row = await session.get(SweepRow, sweep_id)
        if row is None or (project_id is not None and row.project_id != project_id):
            raise SweepNotFoundError(sweep_id)
        return _sweep(row)

    async def for_project(self, project_id: str) -> list[dict[str, Any]]:
        """The project's sweeps, newest first."""
        await self.ready()
        async with self._session() as session:
            rows = (
                await session.execute(
                    select(SweepRow).where(SweepRow.project_id == project_id).order_by(SweepRow.created_at.desc())
                )
            ).scalars()
            return [_sweep(r) for r in rows]

    async def unfinished(self) -> list[dict[str, Any]]:
        """Sweeps of every project that are running or paused (resumed when the server starts)."""
        await self.ready()
        async with self._session() as session:
            rows = (
                await session.execute(
                    select(SweepRow).where(SweepRow.status.in_([SweepStatus.RUNNING, SweepStatus.PAUSED]))
                )
            ).scalars()
            return [_sweep(r) for r in rows]

    async def set_status(self, sweep_id: str, status: SweepStatus, ended: bool = False) -> None:
        await self.ready()
        async with self._session() as session, session.begin():
            row = await session.get(SweepRow, sweep_id)
            if row is None:
                raise SweepNotFoundError(sweep_id)
            row.status = status
            if ended:
                row.ended_at = datetime.now(UTC)

    async def rename(self, sweep_id: str, name: str) -> None:
        await self.ready()
        async with self._session() as session, session.begin():
            row = await session.get(SweepRow, sweep_id)
            if row is None:
                raise SweepNotFoundError(sweep_id)
            row.name = name

    async def delete(self, sweep_id: str) -> None:
        """Delete a sweep and its trials (trials explicitly: SQLite does not enforce the cascade by default)."""
        await self.ready()
        async with self._session() as session, session.begin():
            await session.execute(delete(SweepTrialRow).where(SweepTrialRow.sweep_id == sweep_id))
            await session.execute(delete(SweepRow).where(SweepRow.id == sweep_id))

    async def trials(self, sweep_id: str) -> list[dict[str, Any]]:
        """The sweep's trials by number."""
        await self.ready()
        async with self._session() as session:
            rows = (
                await session.execute(
                    select(SweepTrialRow).where(SweepTrialRow.sweep_id == sweep_id).order_by(SweepTrialRow.number)
                )
            ).scalars()
            return [_trial(r) for r in rows]

    async def add_trial(self, sweep_id: str, number: int, params: dict[str, Any], epochs_total: int) -> dict[str, Any]:
        """A queued trial."""
        await self.ready()
        row = SweepTrialRow(
            sweep_id=sweep_id,
            number=number,
            status=TrialStatus.QUEUED,
            params=params,
            epochs_completed=0,
            epochs_total=epochs_total,
            objective_value=None,
            intermediate_values={},
            execution_id=None,
            started_at=None,
            ended_at=None,
        )
        async with self._session() as session, session.begin():
            session.add(row)
        return _trial(row)

    async def update_trial(self, sweep_id: str, number: int, **changes: Any) -> None:
        """Set some of a trial's ``TRIAL_FIELDS``."""
        unknown = set(changes) - set(TRIAL_FIELDS)
        if unknown:
            raise ValueError(f"Unknown trial fields: {sorted(unknown)}")
        if "intermediate_values" in changes:
            changes["intermediate_values"] = {str(k): v for k, v in changes["intermediate_values"].items()}
        await self.ready()
        async with self._session() as session, session.begin():
            row = await session.get(SweepTrialRow, (sweep_id, number))
            if row is None:
                raise SweepNotFoundError(f"{sweep_id} trial {number}")
            for name, value in changes.items():
                setattr(row, name, value)


_store: SweepStore | None = None


def get_sweep_store() -> SweepStore:
    """The process's store on the current run-store database."""
    global _store
    from backend.core.platform.database.base import default_url

    url = default_url()
    if _store is None or _store.url != url:  # RUN_STORE_URL changed (tests point it at a temporary database)
        _store = SweepStore(url)
    return _store


async def reset_sweep_store() -> None:
    """Tests and shutdown: drop the cached store."""
    global _store
    if _store is not None:
        await _store.close()
    _store = None
