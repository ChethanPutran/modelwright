"""Append-only store of audit events (d17 §13, d21 "AuditLog"), in the run-history database (migration 0012).

There is no update path, and the only delete is retention: events older than ``AUDIT_RETENTION_DAYS`` are removed
when the store starts. Events are workspace-wide; each records the project it happened in (None for workspace
actions such as users and tokens), and listing filters by it.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import JSON, DateTime, Integer, Select, String, Text, delete, func, select
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from backend.core.platform.config import settings
from backend.core.platform.database.base import changed_rows, create_engine

logger = logging.getLogger(__name__)

EVENT_ID_PREFIX = "ae_"
EXPORT_BATCH = 500
_INITIALS_WORDS = 2  # first and last word


class AuditError(ValueError):
    """A request to the audit store that cannot be honoured (bad cursor or event id)."""


class _Base(DeclarativeBase):
    pass


class AuditEventRow(_Base):
    __tablename__ = "audit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    actor_id: Mapped[str] = mapped_column(String(255), index=True)
    actor_name: Mapped[str] = mapped_column(String(255))
    actor_kind: Mapped[str] = mapped_column(String(32))
    action: Mapped[str] = mapped_column(String(64), index=True)
    resource_type: Mapped[str] = mapped_column(String(32), index=True)
    resource_id: Mapped[str] = mapped_column(String(255))
    resource_label: Mapped[str] = mapped_column(String(255))
    summary: Mapped[str] = mapped_column(Text)
    project_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    ip: Mapped[str | None] = mapped_column(String(64), nullable=True)
    client: Mapped[str] = mapped_column(String(64))
    outcome: Mapped[str] = mapped_column(String(16))
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    details: Mapped[dict[str, Any]] = mapped_column(JSON)


class AuditRecord(BaseModel):
    """One event to append. ``changes`` maps a field to {before, after}; ``context`` holds extra facts."""

    actor_id: str
    actor_name: str
    actor_kind: str = "user"
    action: str
    resource_type: str
    resource_id: str = ""
    resource_label: str = ""
    summary: str = ""
    project_id: str | None = None
    ip: str | None = None
    client: str = "api"
    outcome: str = "success"
    request_id: str | None = None
    changes: dict[str, dict[str, str | None]] = Field(default_factory=dict)
    context: dict[str, str] = Field(default_factory=dict)


@dataclass(frozen=True)
class AuditFilter:
    actor_id: str | None = None
    action: str | None = None
    resource_type: str | None = None
    since: datetime | None = None
    until: datetime | None = None
    project_id: str | None = None


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def initials(name: str) -> str:
    """Avatar initials: 'Asha K.' -> 'AK', 'Chethan' -> 'CH'."""
    words = [w for w in name.replace(".", " ").split() if w[:1].isalnum()]
    if len(words) >= _INITIALS_WORDS:
        return (words[0][0] + words[-1][0]).upper()
    return (words[0][:2] if words else "?").upper()


def event_id(row_id: int) -> str:
    return f"{EVENT_ID_PREFIX}{row_id:06d}"


def _row_id(value: str) -> int:
    digits = value.removeprefix(EVENT_ID_PREFIX)
    if not digits.isdigit():
        raise AuditError(f"No audit event {value!r}")
    return int(digits)


def encode_cursor(row_id: int) -> str:
    return base64.urlsafe_b64encode(str(row_id).encode()).decode().rstrip("=")


def decode_cursor(cursor: str) -> int:
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)).decode()
    except (binascii.Error, UnicodeDecodeError) as exc:
        raise AuditError("Invalid cursor") from exc
    if not raw.isdigit():
        raise AuditError("Invalid cursor")
    return int(raw)


def event_view(row: AuditEventRow) -> dict[str, Any]:
    """The AuditEvent shape of the API."""
    return {
        "id": event_id(row.id),
        "at": _aware(row.at),
        "actor": {
            "id": row.actor_id,
            "name": row.actor_name,
            "kind": row.actor_kind,
            "initials": initials(row.actor_name),
        },
        "action": row.action,
        "resource_type": row.resource_type,
        "resource_id": row.resource_id,
        "resource_label": row.resource_label,
        "summary": row.summary,
        "project_id": row.project_id,
        "ip": row.ip,
        "client": row.client,
        "outcome": row.outcome,
    }


def _filtered(query: Select[Any], where: AuditFilter) -> Select[Any]:
    if where.actor_id:
        query = query.where(AuditEventRow.actor_id == where.actor_id)
    if where.action:
        query = query.where(AuditEventRow.action == where.action)
    if where.resource_type:
        query = query.where(AuditEventRow.resource_type == where.resource_type)
    if where.since:
        query = query.where(AuditEventRow.at >= where.since)
    if where.until:
        query = query.where(AuditEventRow.at < where.until)
    if where.project_id:
        query = query.where(AuditEventRow.project_id == where.project_id)
    return query


class AuditStore:
    """Async, append-only store of audit events; the schema is migrated on first use."""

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
            if self._ready:
                return
            from backend.core.platform.database.base import migrate_engine

            await migrate_engine(self._engine)
            cutoff = datetime.now(UTC) - timedelta(days=settings.AUDIT_RETENTION_DAYS)
            async with self._session() as session, session.begin():
                removed = await session.execute(delete(AuditEventRow).where(AuditEventRow.at < cutoff))
            if changed_rows(removed):
                logger.info(
                    "Removed %d audit event(s) older than %d days", changed_rows(removed), settings.AUDIT_RETENTION_DAYS
                )
            self._ready = True

    async def close(self) -> None:
        await self._engine.dispose()

    async def record(self, event: AuditRecord) -> str:
        await self.ready()
        row = AuditEventRow(
            at=datetime.now(UTC),
            actor_id=event.actor_id[:255],
            actor_name=event.actor_name[:255],
            actor_kind=event.actor_kind,
            action=event.action,
            resource_type=event.resource_type,
            resource_id=event.resource_id[:255],
            resource_label=(event.resource_label or event.resource_id)[:255],
            summary=event.summary or event.resource_label or event.resource_id,
            project_id=event.project_id,
            ip=event.ip,
            client=event.client[:64],
            outcome=event.outcome,
            request_id=event.request_id,
            details={"changes": event.changes, "context": event.context},
        )
        async with self._session() as session, session.begin():
            session.add(row)
        return event_id(row.id)

    async def page(
        self, where: AuditFilter, limit: int, cursor: str | None = None
    ) -> tuple[list[dict[str, Any]], str | None, int]:
        """Newest first; returns the events, the cursor of the next page (None on the last) and the matching total."""
        await self.ready()
        query = _filtered(select(AuditEventRow), where).order_by(AuditEventRow.id.desc())
        if cursor:
            query = query.where(AuditEventRow.id < decode_cursor(cursor))
        async with self._session() as session:
            rows = (await session.execute(query.limit(limit + 1))).scalars().all()
            total = (await session.execute(_filtered(select(func.count(AuditEventRow.id)), where))).scalar_one()
        more = len(rows) > limit
        rows = rows[:limit]
        return [event_view(r) for r in rows], encode_cursor(rows[-1].id) if more and rows else None, int(total)

    async def get(self, value: str) -> dict[str, Any]:
        await self.ready()
        async with self._session() as session:
            row = await session.get(AuditEventRow, _row_id(value))
        if row is None:
            raise AuditError(f"No audit event {value!r}")
        details = row.details or {}
        return {
            "event": event_view(row),
            "request_id": row.request_id,
            "changes": details.get("changes") or {},
            "context": details.get("context") or {},
        }

    async def stream(self, where: AuditFilter) -> AsyncIterator[dict[str, Any]]:
        """Every matching event, newest first, read in batches (for the CSV export)."""
        await self.ready()
        before: int | None = None
        while True:
            query = _filtered(select(AuditEventRow), where).order_by(AuditEventRow.id.desc()).limit(EXPORT_BATCH)
            if before is not None:
                query = query.where(AuditEventRow.id < before)
            async with self._session() as session:
                rows = (await session.execute(query)).scalars().all()
            for row in rows:
                yield event_view(row)
            if len(rows) < EXPORT_BATCH:
                return
            before = rows[-1].id


_store: AuditStore | None = None


def get_audit_store() -> AuditStore:
    global _store
    from backend.core.platform.database.base import default_url

    url = default_url()
    if _store is None or _store.url != url:  # RUN_STORE_URL changed (tests point it at a temporary database)
        _store = AuditStore(url)
    return _store


async def reset_audit_store() -> None:
    """Tests and shutdown: drop the cached store so the next call reads the settings again."""
    global _store
    if _store is not None:
        await _store.close()
    _store = None
