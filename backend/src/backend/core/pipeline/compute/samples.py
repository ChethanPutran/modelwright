"""Utilisation history of the machines (d21 "Compute" chart): one sample per online machine every
``SAMPLE_EVERY_SECONDS``, kept ``RETENTION_DAYS``, in the run-history database (table ``machine_samples``,
migration 0012). The sampler is a background task of the API process (started in ``main.py``'s lifespan)."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from redis.exceptions import RedisError
from sqlalchemy import DateTime, Float, Integer, String, delete, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from backend.core.pipeline.compute.service import machines
from backend.core.platform.database.base import create_engine

logger = logging.getLogger(__name__)

SAMPLE_EVERY_SECONDS = 300
# Two calendar months: the cost report of this month and the last one needs the GPU samples (core/pipeline/compute/costs).
RETENTION_DAYS = 62
Metric = Literal["gpu", "cpu", "memory", "vram"]
_COLUMN = {"gpu": "gpu_percent", "cpu": "cpu_percent", "memory": "memory_percent", "vram": "vram_percent"}


class _Base(DeclarativeBase):
    pass


class MachineSample(_Base):
    __tablename__ = "machine_samples"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    machine_id: Mapped[str] = mapped_column(String(255), index=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    cpu_percent: Mapped[float] = mapped_column(Float)
    memory_percent: Mapped[float] = mapped_column(Float)
    gpu_percent: Mapped[float | None] = mapped_column(Float, nullable=True)
    vram_percent: Mapped[float | None] = mapped_column(Float, nullable=True)


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=UTC)


class SampleStore:
    """Async store of machine utilisation samples; the schema is migrated on first use."""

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

    async def record(self, found: list[dict[str, Any]], at: datetime | None = None) -> int:
        """One sample per online machine with usage; drops samples older than the retention. Returns the count."""
        await self.ready()
        at = at or datetime.now(UTC)
        rows = [
            MachineSample(
                machine_id=m["id"],
                at=at,
                cpu_percent=float(m["usage"]["cpu_percent"]),
                memory_percent=float(m["usage"]["memory_percent"]),
                gpu_percent=m["usage"].get("gpu_percent"),
                vram_percent=m["usage"].get("vram_percent"),
            )
            for m in found
            if m.get("status") == "online" and m.get("usage")
        ]
        async with self._session() as session, session.begin():
            session.add_all(rows)
            await session.execute(delete(MachineSample).where(MachineSample.at < at - timedelta(days=RETENTION_DAYS)))
        return len(rows)

    async def gpu_sample_times(self, start: datetime, end: datetime) -> list[datetime]:
        """Sorted times in [start, end) at which some machine reported a GPU (the cost report's GPU evidence)."""
        await self.ready()
        async with self._session() as session:
            rows = await session.execute(
                select(MachineSample.at)
                .where(MachineSample.at >= start, MachineSample.at < end, MachineSample.gpu_percent.is_not(None))
                .order_by(MachineSample.at)
            )
            return [_aware(at) for at in rows.scalars()]

    async def series(self, metric: Metric, hours: int, machine_id: str | None = None) -> list[dict[str, Any]]:
        """Per machine (or only ``machine_id``), the samples of the last ``hours`` for one metric; machines without
        that metric (no GPU for gpu or vram) are left out."""
        await self.ready()
        column = getattr(MachineSample, _COLUMN[metric])
        since = datetime.now(UTC) - timedelta(hours=hours)
        query = select(MachineSample.machine_id, MachineSample.at, column).where(
            MachineSample.at >= since, column.is_not(None)
        )
        if machine_id is not None:
            query = query.where(MachineSample.machine_id == machine_id)
        async with self._session() as session:
            rows = (await session.execute(query.order_by(MachineSample.machine_id, MachineSample.at))).all()
        grouped: dict[str, list[dict[str, Any]]] = {}
        for machine, at, value in rows:
            grouped.setdefault(machine, []).append({"t": _aware(at), "value": float(value)})
        return [
            {"machine_id": machine, "name": machine, "metric": metric, "points": points}
            for machine, points in grouped.items()
        ]


_store: SampleStore | None = None


def get_sample_store() -> SampleStore:
    global _store
    from backend.core.platform.database.base import default_url

    url = default_url()
    if _store is None or _store.url != url:  # RUN_STORE_URL changed (tests point it at a temporary database)
        _store = SampleStore(url)
    return _store


async def reset_sample_store() -> None:
    global _store
    if _store is not None:
        await _store.close()
    _store = None


async def sample_once(orchestrator: Any) -> int:
    return await get_sample_store().record(await machines(orchestrator))


async def run_sampler(orchestrator: Any) -> None:
    """Background task: sample every SAMPLE_EVERY_SECONDS until cancelled, then check the month's cost against the
    budget (``costs.check_budget``); a failed sample or check is logged and skipped."""
    from backend.core.pipeline.compute.costs import check_budget

    while True:
        try:
            await sample_once(orchestrator)
        except (SQLAlchemyError, RedisError, OSError) as exc:
            logger.error("Could not sample machine utilisation: %s", exc)
        run_store = getattr(orchestrator, "run_store", None)
        if run_store is not None:
            try:
                await check_budget(run_store, get_sample_store())
            except (SQLAlchemyError, OSError) as exc:
                logger.error("Could not check the compute budget: %s", exc)
        await asyncio.sleep(SAMPLE_EVERY_SECONDS)
