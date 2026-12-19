"""Machine registration tokens (D22 §3.6, table ``machine_registrations``, migrations 0018 and 0019).

A token is created by an admin, stored only as its SHA-256 hash with an expiry, and redeemed once: redeeming records
when and by which machine. The plain token is never stored; the machine's signing key derived from it (``join``) is
stored sealed with the platform key (``tenancy.secrets.crypto``), so the API can check what the machine signs. An admin
can revoke a registration: its machine's verdicts and results are refused from then on (ISS-0186).
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any, Literal

from sqlalchemy import JSON, DateTime, String, select, update
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.orm import Mapped, mapped_column

from backend.core.platform.database.base import Base


class MachineRegistrationRow(Base):
    __tablename__ = "machine_registrations"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    token_hash: Mapped[str] = mapped_column(String(80), unique=True)
    created_by_id: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    machine_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    worker_key: Mapped[dict[str, str] | None] = mapped_column(JSON, nullable=True)


RegistrationState = Literal["pending", "expired", "active", "revoked"]


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _state(row: MachineRegistrationRow, now: datetime) -> RegistrationState:
    if row.revoked_at is not None:
        return "revoked"
    if row.used_at is not None:
        return "active"
    return "expired" if _aware(row.expires_at) <= now else "pending"


def _view(row: MachineRegistrationRow, now: datetime) -> dict[str, Any]:
    return {
        "id": row.id,
        "machine_id": row.machine_id,
        "state": _state(row, now),
        "created_by_id": row.created_by_id,
        "created_at": _aware(row.created_at),
        "expires_at": _aware(row.expires_at),
        "used_at": _aware(row.used_at) if row.used_at else None,
        "revoked_at": _aware(row.revoked_at) if row.revoked_at else None,
    }


class RegistrationStore:
    """Async store of registration tokens; the schema is migrated on first use."""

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
                from backend.core.platform.database.base import migrate

                async with self._engine.begin() as conn:
                    await conn.run_sync(migrate)
                self._ready = True

    async def close(self) -> None:
        await self._engine.dispose()

    async def add(
        self,
        registration_id: str,
        token_hash: str,
        created_by_id: str,
        expires_at: datetime,
        worker_key: dict[str, str] | None = None,
    ) -> None:
        """Store a new token hash (and the sealed signing key of the machine that will redeem it)."""
        await self.ready()
        async with self._session() as session, session.begin():
            session.add(
                MachineRegistrationRow(
                    id=registration_id,
                    token_hash=token_hash,
                    created_by_id=created_by_id[:255],
                    created_at=datetime.now(UTC),
                    expires_at=expires_at,
                    worker_key=worker_key,
                )
            )

    async def redeem(self, token_hash: str, machine_id: str, now: datetime | None = None) -> str | None:
        """Mark the token used by ``machine_id``. Returns None on success, else why it was refused (unknown, expired,
        already used by another machine). A machine that redeems its own token again is accepted (worker restart)."""
        await self.ready()
        now = now or datetime.now(UTC)
        async with self._session() as session, session.begin():
            row = (
                await session.execute(
                    select(MachineRegistrationRow).where(MachineRegistrationRow.token_hash == token_hash)
                )
            ).scalar_one_or_none()
            if row is None:
                return "unknown join token"
            if row.revoked_at is not None:
                return "this machine's registration was revoked; register it again"
            if row.used_at is not None:
                return None if row.machine_id == machine_id else "join token was already used by another machine"
            if _aware(row.expires_at) <= now:
                return "join token has expired; register the machine again"
            # The guard on used_at makes the redeem atomic when two workers race for one token.
            result = await session.execute(
                update(MachineRegistrationRow)
                .where(MachineRegistrationRow.id == row.id, MachineRegistrationRow.used_at.is_(None))
                .values(used_at=now, machine_id=machine_id[:255])
            )
            if not result.rowcount:
                return "join token was already used by another machine"
        return None

    async def registered_machines(self) -> set[str]:
        """Machines that joined with a token that is not revoked."""
        await self.ready()
        async with self._session() as session:
            rows = await session.execute(
                select(MachineRegistrationRow.machine_id).where(
                    MachineRegistrationRow.machine_id.is_not(None), MachineRegistrationRow.revoked_at.is_(None)
                )
            )
            return {str(m) for m in rows.scalars()}

    async def active_key(self, token_hash: str, machine_id: str) -> tuple[str, dict[str, str]] | None:
        """(registration id, sealed signing key) when ``machine_id`` redeemed this token and it is not revoked."""
        await self.ready()
        async with self._session() as session:
            row = (
                await session.execute(
                    select(MachineRegistrationRow).where(MachineRegistrationRow.token_hash == token_hash)
                )
            ).scalar_one_or_none()
        if row is None or row.revoked_at is not None or row.machine_id != machine_id or not row.worker_key:
            return None
        return row.id, row.worker_key

    async def sealed_key(self, token_hash: str) -> tuple[str, dict[str, str]] | None:
        """(registration id, sealed signing key) of a token, whatever its state (to sign the verdict on it)."""
        await self.ready()
        async with self._session() as session:
            row = (
                await session.execute(
                    select(MachineRegistrationRow).where(MachineRegistrationRow.token_hash == token_hash)
                )
            ).scalar_one_or_none()
        return (row.id, row.worker_key) if row is not None and row.worker_key else None

    async def registrations(self, now: datetime | None = None) -> list[dict[str, Any]]:
        """Every registration, newest first, with its state (pending, expired, active, revoked)."""
        await self.ready()
        now = now or datetime.now(UTC)
        async with self._session() as session:
            rows = (
                await session.execute(select(MachineRegistrationRow).order_by(MachineRegistrationRow.created_at.desc()))
            ).scalars()
            return [_view(row, now) for row in rows]

    async def revoke(self, registration_id: str, now: datetime | None = None) -> dict[str, Any] | None:
        """Revoke a registration (pending or used); returns it, or None when unknown. Revoking twice keeps the first
        time."""
        await self.ready()
        now = now or datetime.now(UTC)
        async with self._session() as session, session.begin():
            row = await session.get(MachineRegistrationRow, registration_id)
            if row is None:
                return None
            if row.revoked_at is None:
                row.revoked_at = now
            return _view(row, now)


_store: RegistrationStore | None = None


def get_registration_store() -> RegistrationStore:
    """The process-wide store on the run-store database (re-created when RUN_STORE_URL changes, as in tests)."""
    global _store
    from backend.core.platform.database.base import default_url

    url = default_url()
    if _store is None or _store.url != url:
        _store = RegistrationStore(url)
    return _store


async def reset_registration_store() -> None:
    global _store
    if _store is not None:
        await _store.close()
    _store = None
