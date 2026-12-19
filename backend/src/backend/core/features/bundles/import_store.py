"""Uploaded bundle imports (D22 §3.6, table ``bundle_imports``, migration 0018).

One row per uploaded ``.mwbundle``: the checks' results, the previewed items (``BundleImportItem`` dicts), where the
file is kept and until when, and the state of applying it (``previewed`` → ``applying`` → ``applied`` | ``failed``;
``expired`` once the file is removed).
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any, Literal

from sqlalchemy import JSON, Boolean, DateTime, String, Text, select, update
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.orm import Mapped, mapped_column

from backend.core.platform.database.base import Base

ImportStatus = Literal["previewed", "applying", "applied", "failed", "expired"]
PREVIEWED: ImportStatus = "previewed"
APPLYING: ImportStatus = "applying"
APPLIED: ImportStatus = "applied"
FAILED: ImportStatus = "failed"
EXPIRED: ImportStatus = "expired"


class BundleImportNotFoundError(LookupError):
    """No such import in the project."""


class BundleImportRow(Base):
    __tablename__ = "bundle_imports"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    source_project_name: Mapped[str] = mapped_column(String(255))
    signature_valid: Mapped[bool] = mapped_column(Boolean)
    hashes_valid: Mapped[bool] = mapped_column(Boolean)
    file_path: Mapped[str] = mapped_column(Text)
    items: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(16))
    job_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_by_id: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _view(row: BundleImportRow) -> dict[str, Any]:
    return {
        "import_id": row.id,
        "project_id": row.project_id,
        "source_project_name": row.source_project_name,
        "signature_valid": row.signature_valid,
        "hashes_valid": row.hashes_valid,
        "file_path": row.file_path,
        "items": list(row.items or []),
        "status": row.status,
        "job_id": row.job_id,
        "created_by_id": row.created_by_id,
        "created_at": _aware(row.created_at),
        "expires_at": _aware(row.expires_at),
    }


class ImportStore:
    """Async store of bundle imports; the schema is migrated on first use."""

    def __init__(self, url: str) -> None:
        self.url = url
        self._engine: AsyncEngine = create_async_engine(url, future=True)
        self._session = async_sessionmaker(self._engine, expire_on_commit=False)
        self._ready = False
        self._lock = asyncio.Lock()

    async def ready(self) -> None:
        """Migrate the schema once."""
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
        """Store a previewed import (the keys of ``_view`` without ``status`` and ``job_id``)."""
        await self.ready()
        async with self._session() as session, session.begin():
            session.add(
                BundleImportRow(
                    id=record["import_id"],
                    project_id=record["project_id"],
                    source_project_name=str(record["source_project_name"])[:255],
                    signature_valid=record["signature_valid"],
                    hashes_valid=record["hashes_valid"],
                    file_path=record["file_path"],
                    items=record["items"],
                    status=PREVIEWED,
                    job_id=None,
                    created_by_id=str(record["created_by_id"])[:255],
                    created_at=record["created_at"],
                    expires_at=record["expires_at"],
                )
            )

    async def get(self, import_id: str, project_id: str) -> dict[str, Any]:
        """The import; BundleImportNotFoundError when unknown or in another project."""
        await self.ready()
        async with self._session() as session:
            row = await session.get(BundleImportRow, import_id)
        if row is None or row.project_id != project_id:
            raise BundleImportNotFoundError(f"No bundle import {import_id!r}")
        return _view(row)

    async def claim(self, import_id: str, job_id: str) -> bool:
        """Move a previewed import to applying with ``job_id``; False when it is no longer previewed (a second apply)."""
        await self.ready()
        async with self._session() as session, session.begin():
            result = await session.execute(
                update(BundleImportRow)
                .where(BundleImportRow.id == import_id, BundleImportRow.status == PREVIEWED)
                .values(status=APPLYING, job_id=job_id)
            )
        return bool(result.rowcount)

    async def set_status(self, import_id: str, status: ImportStatus) -> None:
        await self.ready()
        async with self._session() as session, session.begin():
            await session.execute(update(BundleImportRow).where(BundleImportRow.id == import_id).values(status=status))

    async def expire(self, now: datetime | None = None) -> list[dict[str, Any]]:
        """Mark imports past their expiry (and not being applied) expired; returns them, for their files to go."""
        await self.ready()
        now = now or datetime.now(UTC)
        async with self._session() as session, session.begin():
            rows = (
                (
                    await session.execute(
                        select(BundleImportRow).where(
                            BundleImportRow.expires_at < now,
                            BundleImportRow.status.in_((PREVIEWED, APPLIED, FAILED)),
                        )
                    )
                )
                .scalars()
                .all()
            )
            for row in rows:
                row.status = EXPIRED
        return [_view(row) for row in rows]


_store: ImportStore | None = None


def get_import_store() -> ImportStore:
    """The process-wide store on the run-store database (re-created when RUN_STORE_URL changes, as in tests)."""
    global _store
    from backend.core.platform.database.base import default_url

    url = default_url()
    if _store is None or _store.url != url:
        _store = ImportStore(url)
    return _store


async def reset_import_store() -> None:
    global _store
    if _store is not None:
        await _store.close()
    _store = None
