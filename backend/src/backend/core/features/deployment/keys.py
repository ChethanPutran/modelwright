"""Per-user API keys of deployments (D26 §5.2; table ``deployment_keys``, migration 0034).

A key is ``mw_`` and 32 random bytes; the platform keeps its SHA-256 and its first characters (to recognise it in a
list) and shows the key once, when it is created. The model servers get the hashes only (``policy_keys``), through the
serving policy (``serving/metrics.py``), so a leaked policy or container does not leak a key.
"""

from __future__ import annotations

import asyncio
import hashlib
import secrets
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import DateTime, Integer, String, select, update
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker
from sqlalchemy.orm import Mapped, mapped_column

from backend.core.platform.database.base import Base, create_engine

KEY_PREFIX = "mw_"
PREFIX_LENGTH = 8
MAX_ACTIVE_KEYS = 100  # per deployment, so a policy stays small


class KeyNotFoundError(LookupError):
    """No such key in the deployment (or it is not the caller's)."""


class KeyLimitError(ValueError):
    """The deployment already has the most keys it may have."""


class DeploymentKeyRow(Base):
    __tablename__ = "deployment_keys"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    deployment_id: Mapped[str] = mapped_column(String(64), index=True)
    user_id: Mapped[str] = mapped_column(String(255))
    user_name: Mapped[str] = mapped_column(String(255))
    name: Mapped[str] = mapped_column(String(120))
    prefix: Mapped[str] = mapped_column(String(16))
    key_hash: Mapped[str] = mapped_column(String(64))
    rate_limit_per_minute: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _utc(value: datetime | None) -> datetime | None:
    return value.replace(tzinfo=UTC) if value is not None and value.tzinfo is None else value


def _view(row: DeploymentKeyRow) -> dict[str, Any]:
    """A key as the API shows it: never the hash."""
    expires = _utc(row.expires_at)
    revoked = _utc(row.revoked_at)
    state = "revoked" if revoked else "expired" if expires and expires <= datetime.now(UTC) else "active"
    return {
        "id": row.id,
        "deployment_id": row.deployment_id,
        "name": row.name,
        "prefix": row.prefix,
        "user_id": row.user_id,
        "user_name": row.user_name,
        "rate_limit_per_minute": row.rate_limit_per_minute,
        "created_at": _utc(row.created_at),
        "expires_at": expires,
        "last_used_at": _utc(row.last_used_at),
        "revoked_at": revoked,
        "state": state,
    }


class KeyStore:
    """Async store of deployment keys; the schema is migrated on first use."""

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

    async def create(
        self,
        project_id: str,
        deployment_id: str,
        user_id: str,
        user_name: str,
        name: str,
        expires_in_days: int | None = None,
        rate_limit_per_minute: int | None = None,
    ) -> tuple[dict[str, Any], str]:
        """A new key: its view and the key itself (shown once, never stored)."""
        await self.ready()
        key = KEY_PREFIX + secrets.token_urlsafe(32)
        now = datetime.now(UTC)
        row = DeploymentKeyRow(
            id=secrets.token_hex(8),
            project_id=project_id,
            deployment_id=deployment_id,
            user_id=user_id,
            user_name=user_name,
            name=name,
            prefix=key[:PREFIX_LENGTH],
            key_hash=hash_key(key),
            rate_limit_per_minute=rate_limit_per_minute,
            created_at=now,
            expires_at=now + timedelta(days=expires_in_days) if expires_in_days else None,
        )
        async with self._session() as session, session.begin():
            active = await self._active_rows(session, project_id, deployment_id)
            if len(active) >= MAX_ACTIVE_KEYS:
                raise KeyLimitError(f"A deployment can have {MAX_ACTIVE_KEYS} active keys; revoke one first")
            session.add(row)
        return _view(row), key

    async def for_deployment(
        self, project_id: str, deployment_id: str, user_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Keys of the deployment, newest first; ``user_id`` limits them to one user's."""
        await self.ready()
        query = select(DeploymentKeyRow).where(
            DeploymentKeyRow.project_id == project_id, DeploymentKeyRow.deployment_id == deployment_id
        )
        if user_id is not None:
            query = query.where(DeploymentKeyRow.user_id == user_id)
        async with self._session() as session:
            rows = (await session.scalars(query.order_by(DeploymentKeyRow.created_at.desc()))).all()
        return [_view(row) for row in rows]

    async def revoke(
        self, project_id: str, deployment_id: str, key_id: str, user_id: str | None = None
    ) -> dict[str, Any]:
        """Revoke a key (``user_id`` set: only if it is that user's); revoking twice keeps the first time."""
        await self.ready()
        async with self._session() as session, session.begin():
            row = await session.get(DeploymentKeyRow, key_id)
            if (
                row is None
                or (row.project_id, row.deployment_id) != (project_id, deployment_id)
                or (user_id is not None and row.user_id != user_id)
            ):
                raise KeyNotFoundError(f"Key {key_id} not found")
            if row.revoked_at is None:
                row.revoked_at = datetime.now(UTC)
            return _view(row)

    async def _active_rows(self, session: Any, project_id: str, deployment_id: str) -> list[DeploymentKeyRow]:
        now = datetime.now(UTC)
        rows = (
            await session.scalars(
                select(DeploymentKeyRow).where(
                    DeploymentKeyRow.project_id == project_id,
                    DeploymentKeyRow.deployment_id == deployment_id,
                    DeploymentKeyRow.revoked_at.is_(None),
                )
            )
        ).all()
        return [r for r in rows if not (_utc(r.expires_at) and _utc(r.expires_at) <= now)]  # type: ignore[operator]

    async def policy_keys(self, project_id: str, deployment_id: str) -> list[dict[str, Any]]:
        """The active keys as the serving policy lists them: id, prefix, hash, rate override, expiry (epoch seconds)."""
        await self.ready()
        async with self._session() as session:
            rows = await self._active_rows(session, project_id, deployment_id)
        return [
            {
                "id": r.id,
                "prefix": r.prefix,
                "hash": r.key_hash,
                "rate_limit_per_minute": r.rate_limit_per_minute,
                "expires_at": _utc(r.expires_at).timestamp() if r.expires_at else None,  # type: ignore[union-attr]
            }
            for r in rows
        ]

    async def note_use(self, key_id: str, last_used_at: datetime) -> None:
        """Remember when a key was last seen by a model server (from its ``/metrics``); never moves it back."""
        await self.ready()
        async with self._session() as session, session.begin():
            await session.execute(
                update(DeploymentKeyRow)
                .where(DeploymentKeyRow.id == key_id)
                .where((DeploymentKeyRow.last_used_at.is_(None)) | (DeploymentKeyRow.last_used_at < last_used_at))
                .values(last_used_at=last_used_at)
            )


_store: KeyStore | None = None


def get_key_store() -> KeyStore:
    """The process-wide store on the run-store database (re-created when RUN_STORE_URL changes, as in tests)."""
    global _store
    from backend.core.platform.database.base import default_url

    url = default_url()
    if _store is None or _store.url != url:
        _store = KeyStore(url)
    return _store


async def reset_key_store() -> None:
    global _store
    if _store is not None:
        await _store.close()
        _store = None
