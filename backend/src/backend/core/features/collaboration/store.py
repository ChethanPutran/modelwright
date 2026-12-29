"""Comments, notes and stored notifications in the run-store database (Alembic revision 0022).

Every query filters by ``project_id``. Comments are soft-deleted (the text is dropped, the row stays so replies keep
their thread); notes carry a revision for optimistic concurrency.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import JSON, DateTime, Integer, String, Text, select
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from backend.core.platform.database.base import create_engine


class CommentNotFoundError(LookupError):
    """No such comment in the project."""


class NoteConflictError(ValueError):
    """The note was saved from an older revision than the stored one."""


class _Base(DeclarativeBase):
    pass


class CommentRow(_Base):
    __tablename__ = "comments"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64))
    target_kind: Mapped[str] = mapped_column(String(24))
    target_id: Mapped[str] = mapped_column(String(255))
    target_label: Mapped[str | None] = mapped_column(String(255), nullable=True)
    anchor: Mapped[str | None] = mapped_column(String(255), nullable=True)  # a node uid on a model graph (0025)
    parent_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    author_id: Mapped[str] = mapped_column(String(255))
    author_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    text: Mapped[str] = mapped_column(Text)
    mentions: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    edited_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    resolved_by_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    resolved_by_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class NoteRow(_Base):
    __tablename__ = "notes"

    project_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    target_kind: Mapped[str] = mapped_column(String(24), primary_key=True)
    target_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    markdown: Mapped[str] = mapped_column(Text)
    revision: Mapped[int] = mapped_column(Integer)
    updated_by_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    updated_by_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class NotificationRow(_Base):
    __tablename__ = "notifications"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    user_id: Mapped[str] = mapped_column(String(255), index=True)
    kind: Mapped[str] = mapped_column(String(32))
    category: Mapped[str] = mapped_column(String(16))
    severity: Mapped[str] = mapped_column(String(16))
    title: Mapped[str] = mapped_column(String(255))
    text: Mapped[str] = mapped_column(Text)
    actor_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    actor_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    target_kind: Mapped[str] = mapped_column(String(24))
    target_id: Mapped[str] = mapped_column(String(255))
    target_label: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


def _aware(value: datetime | None) -> datetime | None:
    """SQLite returns naive datetimes; everything here is UTC."""
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _comment(row: CommentRow) -> dict[str, Any]:
    return {
        "id": row.id,
        "project_id": row.project_id,
        "target_kind": row.target_kind,
        "target_id": row.target_id,
        "target_label": row.target_label,
        "anchor": row.anchor,
        "parent_id": row.parent_id,
        "author_id": row.author_id,
        "author_name": row.author_name,
        "text": "" if row.deleted_at else row.text,
        "mentions": [] if row.deleted_at else list(row.mentions or []),
        "created_at": _aware(row.created_at),
        "edited_at": _aware(row.edited_at),
        "resolved_by_id": row.resolved_by_id,
        "resolved_by_name": row.resolved_by_name,
        "resolved_at": _aware(row.resolved_at),
        "deleted": row.deleted_at is not None,
    }


def _note(row: NoteRow | None) -> dict[str, Any]:
    if row is None:
        return {"markdown": "", "updated_by_id": None, "updated_by_name": None, "updated_at": None, "revision": 0}
    return {
        "markdown": row.markdown,
        "updated_by_id": row.updated_by_id,
        "updated_by_name": row.updated_by_name,
        "updated_at": _aware(row.updated_at),
        "revision": row.revision,
    }


def _notification(row: NotificationRow) -> dict[str, Any]:
    return {
        "id": f"n_{row.id}",
        "kind": row.kind,
        "category": row.category,
        "severity": row.severity,
        "title": row.title,
        "text": row.text,
        "actor_id": row.actor_id,
        "actor_name": row.actor_name,
        "target": {"kind": row.target_kind, "id": row.target_id, "label": row.target_label or row.target_id},
        "project_id": row.project_id,
        "created_at": _aware(row.created_at),
    }


class CollaborationStore:
    """Async store of comments, notes and notifications; the schema is migrated on first use."""

    def __init__(self, url: str, migrate: bool = True) -> None:
        """``migrate=False`` for a store made inside a job on its own event loop (the schema is already migrated)."""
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

    # --- comments --------------------------------------------------------------------------------------------------

    async def add_comment(
        self,
        project_id: str,
        target: dict[str, str | None],
        author: tuple[str, str | None],
        text: str,
        mentions: list[dict[str, Any]],
        parent_id: str | None,
        anchor: str | None = None,
        comment_id: str | None = None,
    ) -> dict[str, Any]:
        """Store a comment; ``anchor`` pins it inside its target (a node of a model graph)."""
        await self.ready()
        row = CommentRow(
            id=comment_id or uuid.uuid4().hex[:16],
            anchor=anchor,
            project_id=project_id,
            target_kind=str(target["kind"]),
            target_id=str(target["id"]),
            target_label=target.get("label"),
            parent_id=parent_id,
            author_id=author[0],
            author_name=author[1],
            text=text,
            mentions=mentions,
            created_at=datetime.now(UTC),
        )
        async with self._session() as session, session.begin():
            session.add(row)
        return _comment(row)

    async def restore_comment(self, project_id: str, fields: dict[str, Any]) -> None:
        """Insert a comment as it was (a bundle import): its id, author, times, resolved state and soft deletion."""
        await self.ready()
        async with self._session() as session, session.begin():
            session.add(CommentRow(project_id=project_id, **fields))

    async def comment_ids(self) -> set[str]:
        """Every comment id in the database (ids are global; a bundle import needs to know which are taken)."""
        await self.ready()
        async with self._session() as session:
            return set((await session.execute(select(CommentRow.id))).scalars())

    async def get_comment(self, project_id: str, comment_id: str) -> dict[str, Any]:
        await self.ready()
        async with self._session() as session:
            row = await session.get(CommentRow, comment_id)
        if row is None or row.project_id != project_id:
            raise CommentNotFoundError(f"No comment {comment_id!r} in this project")
        return _comment(row)

    async def list_comments(
        self, project_id: str, target_kind: str | None = None, target_id: str | None = None
    ) -> list[dict[str, Any]]:
        """The project's comments (all of one target when given), oldest first, deleted ones included."""
        await self.ready()
        query = select(CommentRow).where(CommentRow.project_id == project_id)
        if target_kind:
            query = query.where(CommentRow.target_kind == target_kind)
        if target_id:
            query = query.where(CommentRow.target_id == target_id)
        async with self._session() as session:
            rows = (await session.execute(query.order_by(CommentRow.created_at, CommentRow.id))).scalars()
            return [_comment(r) for r in rows]

    async def update_comment(
        self,
        project_id: str,
        comment_id: str,
        text: str | None,
        mentions: list[dict[str, Any]] | None,
        resolved: tuple[bool, str, str | None] | None,
    ) -> dict[str, Any]:
        """Change the text (stamps ``edited_at``) and/or resolve; ``resolved`` is (flag, user id, user name)."""
        await self.ready()
        async with self._session() as session, session.begin():
            row = await session.get(CommentRow, comment_id)
            if row is None or row.project_id != project_id or row.deleted_at is not None:
                raise CommentNotFoundError(f"No comment {comment_id!r} in this project")
            now = datetime.now(UTC)
            if text is not None and text != row.text:
                row.text, row.mentions, row.edited_at = text, mentions or [], now
            if resolved is not None:
                flag, user_id, user_name = resolved
                row.resolved_by_id, row.resolved_by_name, row.resolved_at = (
                    (user_id, user_name, now) if flag else (None, None, None)
                )
        return _comment(row)

    async def delete_comment(self, project_id: str, comment_id: str) -> None:
        await self.ready()
        async with self._session() as session, session.begin():
            row = await session.get(CommentRow, comment_id)
            if row is None or row.project_id != project_id or row.deleted_at is not None:
                raise CommentNotFoundError(f"No comment {comment_id!r} in this project")
            row.deleted_at = datetime.now(UTC)

    # --- notes -----------------------------------------------------------------------------------------------------

    async def get_note(self, project_id: str, kind: str, target_id: str) -> dict[str, Any]:
        await self.ready()
        async with self._session() as session:
            return _note(await session.get(NoteRow, (project_id, kind, target_id)))

    async def put_note(
        self,
        project_id: str,
        kind: str,
        target_id: str,
        markdown: str,
        base_revision: int | None,
        author: tuple[str, str | None],
    ) -> dict[str, Any]:
        """Replace the note; ``base_revision`` (when given) must be the stored one, else ``NoteConflictError``."""
        await self.ready()
        async with self._session() as session, session.begin():
            row = await session.get(NoteRow, (project_id, kind, target_id))
            current = row.revision if row else 0
            if base_revision is not None and base_revision != current:
                raise NoteConflictError(f"The note is at revision {current}, not {base_revision}")
            now = datetime.now(UTC)
            if row is None:
                row = NoteRow(project_id=project_id, target_kind=kind, target_id=target_id)
                session.add(row)
            row.markdown, row.revision, row.updated_by_id, row.updated_by_name, row.updated_at = (
                markdown,
                current + 1,
                author[0],
                author[1],
                now,
            )
        return _note(row)

    async def notes_of_project(self, project_id: str) -> list[dict[str, Any]]:
        """Every note of the project with its target (for bundles)."""
        await self.ready()
        async with self._session() as session:
            rows = (await session.execute(select(NoteRow).where(NoteRow.project_id == project_id))).scalars()
            return [{"target_kind": r.target_kind, "target_id": r.target_id, **_note(r)} for r in rows]

    # --- stored notifications --------------------------------------------------------------------------------------

    async def add_notifications(
        self, project_id: str, user_ids: list[str], item: dict[str, Any], not_again_within: timedelta | None = None
    ) -> None:
        """One notification per user; ``item`` has kind, category, severity, title, text, actor and target.

        With ``not_again_within`` a user who already has a notification of the same kind about the same target that
        recent gets none (a condition that stays true must not notify on every check)."""
        if not user_ids:
            return
        await self.ready()
        now = datetime.now(UTC)
        actor = item.get("actor") or (None, None)
        target = item["target"]
        async with self._session() as session, session.begin():
            wanted = list(dict.fromkeys(user_ids))
            if not_again_within is not None:
                seen = await session.execute(
                    select(NotificationRow.user_id).where(
                        NotificationRow.project_id == project_id,
                        NotificationRow.user_id.in_(wanted),
                        NotificationRow.kind == item["kind"],
                        NotificationRow.target_kind == target["kind"],
                        NotificationRow.target_id == target["id"],
                        NotificationRow.created_at >= now - not_again_within,
                    )
                )
                already = set(seen.scalars())
                wanted = [u for u in wanted if u not in already]
            for user_id in wanted:
                session.add(
                    NotificationRow(
                        id=uuid.uuid4().hex[:16],
                        project_id=project_id,
                        user_id=user_id,
                        kind=item["kind"],
                        category=item["category"],
                        severity=item["severity"],
                        title=item["title"][:255],
                        text=item["text"],
                        actor_id=actor[0],
                        actor_name=actor[1],
                        target_kind=target["kind"],
                        target_id=target["id"],
                        target_label=target.get("label"),
                        created_at=now,
                    )
                )

    async def notifications_for(self, project_id: str, user_ids: list[str]) -> list[dict[str, Any]]:
        """Stored notifications of the project addressed to any of ``user_ids`` (the caller's id and subject)."""
        await self.ready()
        async with self._session() as session:
            rows = await session.execute(
                select(NotificationRow).where(
                    NotificationRow.project_id == project_id, NotificationRow.user_id.in_(user_ids)
                )
            )
            return [_notification(r) for r in rows.scalars()]


_store: CollaborationStore | None = None


def get_collaboration_store() -> CollaborationStore:
    """The store for the configured run-store database (rebuilt when that changes, as tests point it elsewhere)."""
    global _store
    from backend.core.platform.database.base import default_url

    url = default_url()
    if _store is None or _store.url != url:
        _store = CollaborationStore(url)
    return _store


async def reset_collaboration_store() -> None:
    """Tests: drop the cached store so the next call reads the settings again."""
    global _store
    if _store is not None:
        await _store.close()
    _store = None
