"""Project secrets (d17 §8, d21 "Secrets"): write-only values, encrypted at rest, and a log of their use.

A secret belongs to one project (``project_id``) and is unique by name there. It may be read only by the stages it
lists and, with scope ``run``, only by one run. Values are never returned by the API or logged: the only way out is
``resolve``, which the step runner calls for a step that references the secret (``secret://NAME``) and which records
each read and each denied attempt in ``secret_uses``. Tables ``secrets`` and ``secret_uses``, migration 0012.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import re
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from sqlalchemy import JSON, DateTime, Integer, String, Text, UniqueConstraint, delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from backend.core.platform.config import settings
from backend.core.platform.database.base import create_engine
from backend.core.platform.logging_config import hide_in_logs
from backend.core.tenancy.secrets.crypto import Sealed, SecretKeyError, seal, unseal

logger = logging.getLogger(__name__)

NAME_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]*$")
MAX_NAME_CHARS = 128
MAX_VALUE_CHARS = 65536
DUE_SOON_DAYS = 14
USE_ID_PREFIX = "su_"

Scope = Literal["project", "run"]
Outcome = Literal["read", "denied"]


class SecretError(ValueError):
    """A request about secrets that cannot be honoured (bad name, unknown secret, invalid scope)."""


class SecretNotFoundError(SecretError):
    """No secret of that name in the project."""


class SecretExistsError(SecretError):
    """The project already has a secret of that name."""


class SecretAccessError(PermissionError):
    """A step asked for a secret it may not read (another stage, another run, or no such secret)."""


class _Base(DeclarativeBase):
    pass


class SecretRow(_Base):
    __tablename__ = "secrets"
    __table_args__ = (UniqueConstraint("project_id", "name", name="uq_secrets_project_name"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    name: Mapped[str] = mapped_column(String(128))
    scope: Mapped[str] = mapped_column(String(16))
    execution_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    scope_label: Mapped[str] = mapped_column(String(128))
    stages: Mapped[list[str]] = mapped_column(JSON)
    value: Mapped[str] = mapped_column(Text)
    data_key: Mapped[str] = mapped_column(Text)
    key_id: Mapped[str] = mapped_column(String(32))
    created_by_id: Mapped[str] = mapped_column(String(255))
    created_by_name: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    rotated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    # Days between rotations for this secret; None follows the project default (SECRET_ROTATION_DAYS). Migration 0024.
    rotation_policy_days: Mapped[int | None] = mapped_column(Integer, nullable=True)


class SecretUseRow(_Base):
    __tablename__ = "secret_uses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    name: Mapped[str] = mapped_column(String(128), index=True)
    outcome: Mapped[str] = mapped_column(String(16))
    execution_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    stage: Mapped[str | None] = mapped_column(String(64), nullable=True)
    description: Mapped[str] = mapped_column(Text)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def check_name(name: str) -> None:
    if len(name) > MAX_NAME_CHARS or not NAME_PATTERN.match(name):
        raise SecretError(f"Secret names are upper case, digits and underscores, starting with a letter: {name!r}")


MAX_ROTATION_DAYS = 3650


def check_rotation_days(days: int | None) -> None:
    if days is not None and not 1 <= days <= MAX_ROTATION_DAYS:
        raise SecretError(f"A rotation policy is 1 to {MAX_ROTATION_DAYS} days")


def _rotation(rotated_at: datetime, policy_days: int | None = None) -> dict[str, Any]:
    """Rotation state under the secret's own policy, else the project default; none of either means no policy."""
    days = policy_days or settings.SECRET_ROTATION_DAYS
    if not days:
        return {"rotation_policy_days": None, "rotation_due_at": None, "rotation_state": "no_policy"}
    due = rotated_at + timedelta(days=days)
    now = datetime.now(UTC)
    state = "overdue" if now >= due else "due_soon" if due - now <= timedelta(days=DUE_SOON_DAYS) else "ok"
    return {"rotation_policy_days": days, "rotation_due_at": due, "rotation_state": state}


def secret_view(row: SecretRow) -> dict[str, Any]:
    """The Secret shape of the API: metadata only, never the value."""
    rotated = _aware(row.rotated_at)
    return {
        "name": row.name,
        "scope": row.scope,
        "execution_id": row.execution_id,
        "scope_label": row.scope_label,
        "stages": list(row.stages or []),
        "created_by": {"id": row.created_by_id, "name": row.created_by_name, "kind": "user"},
        "created_at": _aware(row.created_at),
        "rotated_at": rotated,
        **_rotation(rotated, row.rotation_policy_days),
        "own_rotation_policy": row.rotation_policy_days is not None,
    }


def _use_view(row: SecretUseRow) -> dict[str, Any]:
    return {
        "id": f"{USE_ID_PREFIX}{row.id}",
        "name": row.name,
        "outcome": row.outcome,
        "execution_id": row.execution_id,
        "stage": row.stage,
        "description": row.description,
        "at": _aware(row.at),
    }


def _cursor(row_id: int) -> str:
    return base64.urlsafe_b64encode(str(row_id).encode()).decode().rstrip("=")


def _from_cursor(cursor: str) -> int:
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)).decode()
    except (binascii.Error, UnicodeDecodeError) as exc:
        raise SecretError("Invalid cursor") from exc
    if not raw.isdigit():
        raise SecretError("Invalid cursor")
    return int(raw)


class SecretStore:
    """Async store of project secrets and their use; the schema is migrated on first use."""

    def __init__(self, url: str, migrate: bool = True) -> None:
        """``migrate=False``: the schema is known to be current (a worker's own store for one job, ISS-0215)."""
        self.url = url
        self._engine: AsyncEngine = create_engine(url)
        self._session = async_sessionmaker(self._engine, expire_on_commit=False)
        self._ready = not migrate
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

    async def _row(self, session: AsyncSession, project_id: str, name: str) -> SecretRow:
        row = (
            await session.execute(select(SecretRow).where(SecretRow.project_id == project_id, SecretRow.name == name))
        ).scalar_one_or_none()
        if row is None:
            raise SecretNotFoundError(f"No secret {name!r} in this project")
        return row

    async def list_secrets(self, project_id: str) -> list[dict[str, Any]]:
        await self.ready()
        async with self._session() as session:
            rows = (
                (
                    await session.execute(
                        select(SecretRow).where(SecretRow.project_id == project_id).order_by(SecretRow.name)
                    )
                )
                .scalars()
                .all()
            )
        return [secret_view(r) for r in rows]

    async def get(self, project_id: str, name: str) -> dict[str, Any]:
        await self.ready()
        async with self._session() as session:
            return secret_view(await self._row(session, project_id, name))

    async def create(
        self,
        project_id: str,
        name: str,
        value: str,
        scope: Scope,
        execution_id: str | None,
        scope_label: str,
        stages: list[str],
        created_by: tuple[str, str],
        rotation_policy_days: int | None = None,
    ) -> dict[str, Any]:
        """Store a new secret; ``created_by`` is (user id, name). Raises SecretExistsError if the name is taken."""
        check_name(name)
        check_rotation_days(rotation_policy_days)
        await self.ready()
        sealed = seal(project_id, name, value)
        now = datetime.now(UTC)
        row = SecretRow(
            id=str(uuid.uuid4()),
            project_id=project_id,
            name=name,
            scope=scope,
            execution_id=execution_id,
            scope_label=scope_label,
            stages=stages,
            value=sealed.value,
            data_key=sealed.data_key,
            key_id=sealed.key_id,
            created_by_id=created_by[0],
            created_by_name=created_by[1],
            created_at=now,
            rotated_at=now,
            rotation_policy_days=rotation_policy_days,
        )
        try:
            async with self._session() as session, session.begin():
                session.add(row)
        except IntegrityError as exc:
            raise SecretExistsError(f"This project already has a secret named {name}") from exc
        return secret_view(row)

    async def update(
        self,
        project_id: str,
        name: str,
        scope: Scope | None,
        execution_id: str | None,
        scope_label: str | None,
        stages: list[str] | None,
        rotation: tuple[int | None] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Change scope, stages or rotation policy (never the value); returns the secret before and after.
        ``rotation`` is ``(days,)`` to set the policy (``(None,)`` returns to the project default), None to leave it."""
        if rotation is not None:
            check_rotation_days(rotation[0])
        await self.ready()
        async with self._session() as session, session.begin():
            row = await self._row(session, project_id, name)
            before = secret_view(row)
            if scope is not None:
                row.scope, row.execution_id = scope, execution_id if scope == "run" else None
                row.scope_label = scope_label or row.scope_label
            if stages is not None:
                row.stages = stages
            if rotation is not None:
                row.rotation_policy_days = rotation[0]
        return before, secret_view(row)

    async def rotate(self, project_id: str, name: str, value: str) -> dict[str, Any]:
        await self.ready()
        sealed = seal(project_id, name, value)
        async with self._session() as session, session.begin():
            row = await self._row(session, project_id, name)
            row.value, row.data_key, row.key_id = sealed.value, sealed.data_key, sealed.key_id
            row.rotated_at = datetime.now(UTC)
        return secret_view(row)

    async def delete(self, project_id: str, name: str) -> None:
        await self.ready()
        async with self._session() as session, session.begin():
            row = await self._row(session, project_id, name)
            await session.execute(delete(SecretRow).where(SecretRow.id == row.id))

    async def usage(
        self, project_id: str, limit: int, cursor: str | None = None, name: str | None = None
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Reads and denied attempts, newest first, with the cursor of the next page."""
        await self.ready()
        query = select(SecretUseRow).where(SecretUseRow.project_id == project_id)
        if name:
            query = query.where(SecretUseRow.name == name)
        if cursor:
            query = query.where(SecretUseRow.id < _from_cursor(cursor))
        async with self._session() as session:
            rows = (await session.execute(query.order_by(SecretUseRow.id.desc()).limit(limit + 1))).scalars().all()
        more = len(rows) > limit
        rows = rows[:limit]
        return [_use_view(r) for r in rows], _cursor(rows[-1].id) if more and rows else None

    async def resolve(self, project_id: str, name: str, stage: str, execution_id: str | None, reader: str) -> str:
        """The value for a step, recording the read; raises SecretAccessError (recorded as denied) when the stage or
        run may not read it. ``reader`` describes the step for the use log ('run #12 · Fine-tuning')."""
        await self.ready()
        async with self._session() as session:
            row = (
                await session.execute(
                    select(SecretRow).where(SecretRow.project_id == project_id, SecretRow.name == name)
                )
            ).scalar_one_or_none()
        reason = None
        if row is None:
            reason = "no such secret in this project"
        elif stage not in (row.stages or []):
            reason = f"not allowed for the {stage} stage"
        elif row.scope == "run" and row.execution_id != execution_id:
            reason = "limited to another run"
        if reason is not None or row is None:
            await self._record_use(project_id, name, "denied", execution_id, stage, f"Denied to {reader}: {reason}")
            raise SecretAccessError(f"Secret {name} cannot be read by this step: {reason}")
        value = unseal(project_id, name, Sealed(value=row.value, data_key=row.data_key, key_id=row.key_id))
        hide_in_logs([value])  # before any code of the step can log it
        await self._record_use(project_id, name, "read", execution_id, stage, f"Read by {reader}")
        return value

    async def values(self, project_id: str) -> list[str]:
        """Every readable value of the project, for hiding them in logs (``redaction``); not a use of the secrets, so
        nothing is recorded. A value sealed with another platform key is left out: no step can read it either."""
        await self.ready()
        async with self._session() as session:
            rows = (await session.execute(select(SecretRow).where(SecretRow.project_id == project_id))).scalars().all()
        found = []
        for row in rows:
            try:
                found.append(
                    unseal(project_id, row.name, Sealed(value=row.value, data_key=row.data_key, key_id=row.key_id))
                )
            except SecretKeyError:
                logger.warning("Secret %s of project %s cannot be decrypted, so logs are not checked for it",
                               row.name, project_id)
        hide_in_logs(found)
        return found

    async def _record_use(
        self, project_id: str, name: str, outcome: Outcome, execution_id: str | None, stage: str, description: str
    ) -> None:
        async with self._session() as session, session.begin():
            session.add(
                SecretUseRow(
                    project_id=project_id,
                    name=name[:MAX_NAME_CHARS],
                    outcome=outcome,
                    execution_id=execution_id,
                    stage=stage,
                    description=description,
                    at=datetime.now(UTC),
                )
            )


_store: SecretStore | None = None


async def resolve_once(project_id: str, name: str, stage: str, execution_id: str | None, reader: str) -> str:
    """``SecretStore.resolve`` through a store of its own: a shared-memory worker runs each step in a new event loop,
    where the process's cached store (engine bound to another loop) cannot be used (ISS-0215). The worker needs the
    same database (``RUN_STORE_URL`` or the shared ``var/``) and key (``SECRETS_KEY`` or ``var/keys/secrets.key``) as
    the API."""
    from backend.core.platform.database.base import default_url

    store = SecretStore(default_url(), migrate=False)
    try:
        return await store.resolve(project_id, name, stage, execution_id, reader)
    finally:
        await store.close()


def get_secret_store() -> SecretStore:
    global _store
    from backend.core.platform.database.base import default_url

    url = default_url()
    if _store is None or _store.url != url:  # RUN_STORE_URL changed (tests point it at a temporary database)
        _store = SecretStore(url)
    return _store


async def reset_secret_store() -> None:
    """Tests and shutdown: drop the cached store."""
    global _store
    if _store is not None:
        await _store.close()
    _store = None
