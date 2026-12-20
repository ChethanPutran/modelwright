"""Rollout tables (D22 §3.4, Alembic revision 0016): ``rollouts`` and their ordered ``rollout_stages``."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, ForeignKey, Integer, String, Text, case, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import Mapped, mapped_column

from backend.core.platform.database.base import Base, create_engine

ROLLOUT_PREFIX = "ro_"
ACTIVE = ("running", "paused")


class RolloutNotFoundError(LookupError):
    """No rollout with that id in the project."""


class RolloutRow(Base):
    __tablename__ = "rollouts"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    deployment_id: Mapped[str] = mapped_column(String(64), index=True)
    model_name: Mapped[str] = mapped_column(String(64))
    baseline_version: Mapped[int] = mapped_column(Integer)
    candidate_version: Mapped[int] = mapped_column(Integer)
    strategy: Mapped[str] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(16))
    candidate_percent: Mapped[int] = mapped_column(Integer)
    guardrails: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    rollback_after_minutes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    rollback_notifies_team: Mapped[bool] = mapped_column(Boolean)
    keep_baseline_days: Mapped[int | None] = mapped_column(Integer, nullable=True)
    started_by: Mapped[str | None] = mapped_column(String(255), nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class RolloutStageRow(Base):
    __tablename__ = "rollout_stages"

    rollout_id: Mapped[str] = mapped_column(String(32), ForeignKey("rollouts.id", ondelete="CASCADE"), primary_key=True)
    position: Mapped[int] = mapped_column(Integer, primary_key=True)
    percent: Mapped[int] = mapped_column(Integer)
    soak_minutes: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(16))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)


def _utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


_ROLLOUT_FIELDS = (
    "project_id",
    "deployment_id",
    "model_name",
    "baseline_version",
    "candidate_version",
    "strategy",
    "status",
    "candidate_percent",
    "guardrails",
    "rollback_after_minutes",
    "rollback_notifies_team",
    "keep_baseline_days",
    "started_by",
)


def _view(row: RolloutRow, stages: list[RolloutStageRow]) -> dict[str, Any]:
    return {
        "rollout_id": row.id,
        **{f: getattr(row, f) for f in _ROLLOUT_FIELDS},
        "guardrails": list(row.guardrails or []),
        "started_at": _utc(row.started_at),
        "ended_at": _utc(row.ended_at),
        "stages": [
            {
                "position": s.position,
                "percent": s.percent,
                "soak_minutes": s.soak_minutes,
                "status": s.status,
                "started_at": _utc(s.started_at),
                "note": s.note,
            }
            for s in sorted(stages, key=lambda s: s.position)
        ],
    }


class RolloutStore:
    """Async store of rollouts; reads by project, the controller reads across projects."""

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

    @staticmethod
    async def _stages(session: AsyncSession, rollout_ids: list[str]) -> dict[str, list[RolloutStageRow]]:
        rows = (
            await session.execute(select(RolloutStageRow).where(RolloutStageRow.rollout_id.in_(rollout_ids)))
        ).scalars()
        out: dict[str, list[RolloutStageRow]] = {}
        for row in rows:
            out.setdefault(row.rollout_id, []).append(row)
        return out

    async def create(
        self, fields: dict[str, Any], stages: list[dict[str, Any]], started_at: datetime
    ) -> dict[str, Any]:
        """Insert a rollout and its stages; returns its view."""
        rollout_id = ROLLOUT_PREFIX + uuid.uuid4().hex[:12]

        async def work(session: AsyncSession) -> None:
            session.add(RolloutRow(id=rollout_id, started_at=started_at, ended_at=None, **fields))
            for position, stage in enumerate(stages):
                session.add(
                    RolloutStageRow(
                        rollout_id=rollout_id,
                        position=position,
                        percent=stage["percent"],
                        soak_minutes=stage["soak_minutes"],
                        status="pending",
                        started_at=None,
                        note=stage.get("note"),
                    )
                )

        await self._run(work)
        return await self.get(rollout_id)

    async def get(self, rollout_id: str, project_id: str | None = None) -> dict[str, Any]:
        """One rollout with its stages (limited to ``project_id`` when given)."""

        async def work(session: AsyncSession) -> dict[str, Any]:
            row = await session.get(RolloutRow, rollout_id)
            if row is None or (project_id is not None and row.project_id != project_id):
                raise RolloutNotFoundError(f"Rollout {rollout_id} not found")
            return _view(row, (await self._stages(session, [row.id])).get(row.id, []))

        result: dict[str, Any] = await self._run(work)
        return result

    async def page(
        self, project_id: str, deployment_id: str, offset: int, limit: int
    ) -> tuple[list[dict[str, Any]], bool]:
        """A page of a deployment's rollouts, the active one first, then newest; returns (items, more)."""

        async def work(session: AsyncSession) -> tuple[list[dict[str, Any]], bool]:
            active_first = case((RolloutRow.status.in_(ACTIVE), 0), else_=1)
            rows = list(
                (
                    await session.execute(
                        select(RolloutRow)
                        .where(RolloutRow.project_id == project_id, RolloutRow.deployment_id == deployment_id)
                        .order_by(active_first, RolloutRow.started_at.desc())
                        .offset(offset)
                        .limit(limit + 1)
                    )
                ).scalars()
            )
            stages = await self._stages(session, [r.id for r in rows[:limit]])
            return [_view(r, stages.get(r.id, [])) for r in rows[:limit]], len(rows) > limit

        result: tuple[list[dict[str, Any]], bool] = await self._run(work)
        return result

    async def ended(self, project_id: str, limit: int) -> list[dict[str, Any]]:
        """The project's newest finished rollouts across deployments (for notifications), without stages."""

        async def work(session: AsyncSession) -> list[dict[str, Any]]:
            rows = (
                await session.execute(
                    select(RolloutRow)
                    .where(RolloutRow.project_id == project_id, RolloutRow.ended_at.is_not(None))
                    .order_by(RolloutRow.ended_at.desc())
                    .limit(limit)
                )
            ).scalars()
            return [_view(r, []) for r in rows]

        result: list[dict[str, Any]] = await self._run(work)
        return result

    async def active(self, deployment_id: str | None = None) -> list[dict[str, Any]]:
        """Running or paused rollouts (of one deployment, or all)."""

        async def work(session: AsyncSession) -> list[dict[str, Any]]:
            query = select(RolloutRow).where(RolloutRow.status.in_(ACTIVE))
            if deployment_id is not None:
                query = query.where(RolloutRow.deployment_id == deployment_id)
            rows = list((await session.execute(query.order_by(RolloutRow.started_at))).scalars())
            stages = await self._stages(session, [r.id for r in rows])
            return [_view(r, stages.get(r.id, [])) for r in rows]

        result: list[dict[str, Any]] = await self._run(work)
        return result

    async def latest_completed(self, deployment_id: str) -> dict[str, Any] | None:
        """The deployment's newest completed rollout, or None (the version it serves now, ISS-0263)."""

        async def work(session: AsyncSession) -> dict[str, Any] | None:
            row = (
                await session.execute(
                    select(RolloutRow)
                    .where(RolloutRow.deployment_id == deployment_id, RolloutRow.status == "completed")
                    .order_by(RolloutRow.ended_at.desc(), RolloutRow.started_at.desc())
                    .limit(1)
                )
            ).scalars().first()
            if row is None:
                return None
            return _view(row, (await self._stages(session, [row.id])).get(row.id, []))

        result: dict[str, Any] | None = await self._run(work)
        return result

    async def update(
        self, rollout_id: str, fields: dict[str, Any], stages: dict[int, dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        """Change rollout columns and, by position, stage columns in one transaction; returns the new view."""

        async def work(session: AsyncSession) -> None:
            row = await session.get(RolloutRow, rollout_id)
            if row is None:
                raise RolloutNotFoundError(f"Rollout {rollout_id} not found")
            for key, value in fields.items():
                setattr(row, key, value)
            for position, changes in (stages or {}).items():
                stage = await session.get(RolloutStageRow, (rollout_id, position))
                if stage is None:
                    continue
                for key, value in changes.items():
                    setattr(stage, key, value)

        await self._run(work)
        return await self.get(rollout_id)


_store: RolloutStore | None = None


def get_rollout_store() -> RolloutStore:
    """The process-wide store on the run-store database."""
    global _store
    if _store is None:
        from backend.core.platform.database.base import default_url

        _store = RolloutStore(default_url())
    return _store


async def reset_rollout_store() -> None:
    """Tests and shutdown: drop the cached store so the next call reads the settings again."""
    global _store
    if _store is not None:
        await _store.close()
    _store = None
