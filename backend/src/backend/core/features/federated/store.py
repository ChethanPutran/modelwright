"""Federated tables (Alembic revision 0032): jobs, their rounds and each site's contribution to a round."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text, select, update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import Mapped, mapped_column

from backend.core.platform.database.base import Base, create_engine

JOB_PREFIX = "fj_"
LIVE_STATUSES = ("pending", "running", "paused")


class FederatedJobNotFoundError(LookupError):
    """No federated job with that id in the project."""


class FederatedJobRow(Base):
    __tablename__ = "federated_jobs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    name: Mapped[str] = mapped_column(String(120))
    status: Mapped[str] = mapped_column(String(16))
    round: Mapped[int] = mapped_column(Integer)
    settings: Mapped[dict[str, Any]] = mapped_column(JSON)
    sites: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    seed: Mapped[int] = mapped_column(Integer)
    backend: Mapped[str] = mapped_column(String(16))
    epsilon_spent: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class FederatedRoundRow(Base):
    __tablename__ = "federated_rounds"

    job_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("federated_jobs.id", ondelete="CASCADE"), primary_key=True
    )
    round: Mapped[int] = mapped_column(Integer, primary_key=True)
    global_accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)
    global_loss: Mapped[float | None] = mapped_column(Float, nullable=True)
    finished_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class FederatedContributionRow(Base):
    __tablename__ = "federated_contributions"

    job_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("federated_jobs.id", ondelete="CASCADE"), primary_key=True
    )
    round: Mapped[int] = mapped_column(Integer, primary_key=True)
    site_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    samples_used: Mapped[int] = mapped_column(Integer)
    weight: Mapped[float] = mapped_column(Float)
    local_loss: Mapped[float] = mapped_column(Float)
    update_norm: Mapped[float] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(16))


def _utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _job(row: FederatedJobRow) -> dict[str, Any]:
    return {
        "id": row.id,
        "project_id": row.project_id,
        "name": row.name,
        "status": row.status,
        "round": row.round,
        "settings": dict(row.settings),
        "sites": [dict(s) for s in row.sites],
        "seed": row.seed,
        "backend": row.backend,
        "epsilon_spent": row.epsilon_spent,
        "model_path": row.model_path,
        "error": row.error,
        "created_by": row.created_by,
        "created_at": _utc(row.created_at),
        "ended_at": _utc(row.ended_at),
    }


class FederatedStore:
    """Async store of federated jobs; reads by project."""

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

    async def create(self, fields: dict[str, Any]) -> dict[str, Any]:
        """Insert a job (``fields`` are its columns); returns its view."""
        job_id = JOB_PREFIX + uuid.uuid4().hex[:10]

        async def work(session: AsyncSession) -> None:
            session.add(
                FederatedJobRow(
                    id=job_id, round=0, epsilon_spent=None, model_path=None, error=None, ended_at=None, **fields
                )
            )

        await self._run(work)
        return await self.get(job_id)

    async def get(self, job_id: str, project_id: str | None = None) -> dict[str, Any]:
        """One job (limited to ``project_id`` when given)."""

        async def work(session: AsyncSession) -> dict[str, Any]:
            row = await session.get(FederatedJobRow, job_id)
            if row is None or (project_id is not None and row.project_id != project_id):
                raise FederatedJobNotFoundError(f"Federated job {job_id} not found")
            return _job(row)

        result: dict[str, Any] = await self._run(work)
        return result

    async def list_jobs(self, project_id: str) -> list[dict[str, Any]]:
        """The project's jobs, newest first."""

        async def work(session: AsyncSession) -> list[dict[str, Any]]:
            rows = (
                await session.execute(
                    select(FederatedJobRow)
                    .where(FederatedJobRow.project_id == project_id)
                    .order_by(FederatedJobRow.created_at.desc())
                )
            ).scalars()
            return [_job(r) for r in rows]

        result: list[dict[str, Any]] = await self._run(work)
        return result

    async def update(self, job_id: str, fields: dict[str, Any]) -> dict[str, Any]:
        """Change job columns; returns the new view."""

        async def work(session: AsyncSession) -> None:
            row = await session.get(FederatedJobRow, job_id)
            if row is None:
                raise FederatedJobNotFoundError(f"Federated job {job_id} not found")
            for key, value in fields.items():
                setattr(row, key, value)

        await self._run(work)
        return await self.get(job_id)

    async def record_round(
        self,
        job_id: str,
        round_number: int,
        accuracy: float | None,
        loss: float | None,
        contributions: list[dict[str, Any]],
        fields: dict[str, Any],
    ) -> None:
        """Save a finished round, its contributions and the job's new columns (round, sites, epsilon) together."""

        async def work(session: AsyncSession) -> None:
            session.add(
                FederatedRoundRow(
                    job_id=job_id,
                    round=round_number,
                    global_accuracy=accuracy,
                    global_loss=loss,
                    finished_at=datetime.now(UTC),
                )
            )
            for c in contributions:
                session.add(FederatedContributionRow(job_id=job_id, round=round_number, **c))
            row = await session.get(FederatedJobRow, job_id)
            if row is not None:
                for key, value in fields.items():
                    setattr(row, key, value)

        await self._run(work)

    async def rounds(self, job_id: str) -> list[dict[str, Any]]:
        """A job's rounds in order."""

        async def work(session: AsyncSession) -> list[dict[str, Any]]:
            rows = (
                await session.execute(
                    select(FederatedRoundRow)
                    .where(FederatedRoundRow.job_id == job_id)
                    .order_by(FederatedRoundRow.round)
                )
            ).scalars()
            return [
                {
                    "round": r.round,
                    "global_accuracy": r.global_accuracy,
                    "global_loss": r.global_loss,
                    "finished_at": _utc(r.finished_at),
                }
                for r in rows
            ]

        result: list[dict[str, Any]] = await self._run(work)
        return result

    async def contributions(self, job_id: str, round_number: int) -> list[dict[str, Any]]:
        """Each site's part in one round."""

        async def work(session: AsyncSession) -> list[dict[str, Any]]:
            rows = (
                await session.execute(
                    select(FederatedContributionRow)
                    .where(FederatedContributionRow.job_id == job_id, FederatedContributionRow.round == round_number)
                    .order_by(FederatedContributionRow.site_id)
                )
            ).scalars()
            return [
                {
                    "site_id": r.site_id,
                    "samples_used": r.samples_used,
                    "weight": r.weight,
                    "local_loss": r.local_loss,
                    "update_norm": r.update_norm,
                    "status": r.status,
                }
                for r in rows
            ]

        result: list[dict[str, Any]] = await self._run(work)
        return result

    async def fail_unfinished(self) -> int:
        """Mark jobs whose process died (pending, running or paused at startup) as failed; returns how many."""

        async def work(session: AsyncSession) -> int:
            result = await session.execute(
                update(FederatedJobRow)
                .where(FederatedJobRow.status.in_(LIVE_STATUSES))
                .values(status="failed", error="Interrupted by a server restart", ended_at=datetime.now(UTC))
            )
            return int(getattr(result, "rowcount", 0) or 0)

        count: int = await self._run(work)
        return count


_store: FederatedStore | None = None


def get_federated_store() -> FederatedStore:
    """The process-wide store on the run-store database."""
    global _store
    if _store is None:
        from backend.core.platform.database.base import default_url

        _store = FederatedStore(default_url())
    return _store


async def reset_federated_store() -> None:
    """Tests and shutdown: drop the cached store so the next call reads the settings again."""
    global _store
    if _store is not None:
        await _store.close()
    _store = None
