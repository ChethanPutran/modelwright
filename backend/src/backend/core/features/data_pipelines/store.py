"""Cached previews of data pipelines: table ``data_previews`` (Alembic revision 0015) in the run-store database.

A row holds one preview's result (the ``DataPreview`` JSON) and the folder of its sample files, until ``expires_at``.
The data pipelines themselves are saved pipelines of kind ``data`` (``core/features/workspace/store.py``).
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Integer, String, Text, delete, select
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from backend.core.platform.database.base import create_engine


class _Base(DeclarativeBase):
    pass


class DataPreviewRow(_Base):
    __tablename__ = "data_previews"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    pipeline_id: Mapped[str] = mapped_column(String(32), index=True)
    pipeline_revision: Mapped[int] = mapped_column(Integer)
    node_id: Mapped[str] = mapped_column(String(128))
    sampled_rows: Mapped[int] = mapped_column(Integer)
    result: Mapped[dict[str, Any]] = mapped_column(JSON)
    files_dir: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


def _aware(value: datetime) -> datetime:
    """SQLite returns naive datetimes; everything here is UTC."""
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _record(row: DataPreviewRow) -> dict[str, Any]:
    return {
        "id": row.id,
        "pipeline_id": row.pipeline_id,
        "pipeline_revision": row.pipeline_revision,
        "node_id": row.node_id,
        "sampled_rows": row.sampled_rows,
        "result": row.result,
        "files_dir": row.files_dir,
        "created_at": _aware(row.created_at),
        "expires_at": _aware(row.expires_at),
    }


class PreviewStore:
    """Async store of cached previews; the schema is migrated on first use."""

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

    async def add(self, record: dict[str, Any]) -> None:
        await self.ready()
        async with self._session() as session, session.begin():
            session.add(DataPreviewRow(**record))

    async def get(self, pipeline_id: str, preview_id: str) -> dict[str, Any] | None:
        await self.ready()
        async with self._session() as session:
            row = await session.get(DataPreviewRow, preview_id)
        return _record(row) if row is not None and row.pipeline_id == pipeline_id else None

    async def live(self, pipeline_id: str, revision: int, now: datetime) -> list[dict[str, Any]]:
        """The unexpired previews of one revision of a pipeline, newest first."""
        await self.ready()
        async with self._session() as session:
            rows = await session.execute(
                select(DataPreviewRow)
                .where(
                    DataPreviewRow.pipeline_id == pipeline_id,
                    DataPreviewRow.pipeline_revision == revision,
                    DataPreviewRow.expires_at > now,
                )
                .order_by(DataPreviewRow.created_at.desc())
            )
            return [_record(row) for row in rows.scalars()]

    async def remove(self, *, pipeline_id: str | None = None, expired_before: datetime | None = None) -> list[str]:
        """Delete the previews of a pipeline, or those expired before a time; returns their file folders."""
        await self.ready()
        query = select(DataPreviewRow)
        if pipeline_id is not None:
            query = query.where(DataPreviewRow.pipeline_id == pipeline_id)
        if expired_before is not None:
            query = query.where(DataPreviewRow.expires_at <= expired_before)
        async with self._session() as session, session.begin():
            rows = list((await session.execute(query)).scalars())
            if rows:
                await session.execute(delete(DataPreviewRow).where(DataPreviewRow.id.in_([r.id for r in rows])))
        return [row.files_dir for row in rows]


_store: PreviewStore | None = None


def get_preview_store() -> PreviewStore:
    global _store
    if _store is None:
        from backend.core.platform.database.base import default_url

        _store = PreviewStore(default_url())
    return _store


async def reset_preview_store() -> None:
    """Tests: drop the cached store so the next call reads the settings again."""
    global _store
    if _store is not None:
        await _store.close()
    _store = None
