"""The ``assistant_conversations`` and ``assistant_messages`` tables (Alembic revision 0020)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, Text, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from backend.core.platform.sql_store import SqlStore, aware, default_url

CONVERSATION_PREFIX = "ac_"
MESSAGE_PREFIX = "am_"
PROPOSAL_PREFIX = "ap_"
MAX_TITLE_CHARS = 255


class ConversationNotFoundError(LookupError):
    """No conversation with that id in the project."""


class ProposalNotFoundError(LookupError):
    """No proposal with that id in the conversation."""


class _Base(DeclarativeBase):
    pass


class ConversationRow(_Base):
    __tablename__ = "assistant_conversations"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    title: Mapped[str] = mapped_column(String(255))
    context_kind: Mapped[str] = mapped_column(String(16))
    context: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_by_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class MessageRow(_Base):
    __tablename__ = "assistant_messages"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("assistant_conversations.id", ondelete="CASCADE")
    )
    seq: Mapped[int] = mapped_column(Integer)
    role: Mapped[str] = mapped_column(String(16))
    text: Mapped[str] = mapped_column(Text)
    proposals: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    based_on: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    suggestions: Mapped[list[str]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


def new_id(prefix: str) -> str:
    return f"{prefix}{uuid.uuid4().hex[:12]}"


def _message(row: MessageRow) -> dict[str, Any]:
    return {
        "id": row.id,
        "role": row.role,
        "text": row.text,
        "created_at": aware(row.created_at),
        "proposals": list(row.proposals or []),
        "based_on": list(row.based_on or []),
        "suggestions": list(row.suggestions or []),
    }


def _conversation(row: ConversationRow, messages: list[MessageRow]) -> dict[str, Any]:
    return {
        "id": row.id,
        "title": row.title,
        "context_kind": row.context_kind,
        "created_at": aware(row.created_at),
        "updated_at": aware(row.updated_at),
        "messages": [_message(m) for m in messages],
    }


class AssistantStore(SqlStore):
    """Conversations per project and their messages, oldest message first."""

    async def create(
        self, project_id: str, title: str, context: dict[str, Any], created_by_id: str | None
    ) -> dict[str, Any]:
        await self.ready()
        now = datetime.now(UTC)
        row = ConversationRow(
            id=new_id(CONVERSATION_PREFIX),
            project_id=project_id,
            title=title[:MAX_TITLE_CHARS],
            context_kind=context.get("kind", "pipeline"),
            context=context,
            created_by_id=created_by_id,
            created_at=now,
            updated_at=now,
        )
        async with self._session() as session, session.begin():
            session.add(row)
        return _conversation(row, [])

    async def get(self, project_id: str, conversation_id: str) -> dict[str, Any]:
        """One conversation with its messages; ConversationNotFoundError when unknown or another project's."""
        await self.ready()
        async with self._session() as session:
            row = await session.get(ConversationRow, conversation_id)
            if row is None or row.project_id != project_id:
                raise ConversationNotFoundError(f"No conversation {conversation_id!r} in this project")
            query = select(MessageRow).where(MessageRow.conversation_id == conversation_id).order_by(MessageRow.seq)
            messages = list((await session.execute(query)).scalars())
        return _conversation(row, messages)

    async def add_messages(
        self, project_id: str, conversation_id: str, messages: list[dict[str, Any]], context: dict[str, Any] | None
    ) -> list[dict[str, Any]]:
        """Append messages (``role``, ``text``, ``proposals``, ``based_on``, ``suggestions``) in order; the canvas
        state they were sent with becomes the conversation's context."""
        await self.ready()
        now = datetime.now(UTC)
        async with self._session() as session, session.begin():
            row = await session.get(ConversationRow, conversation_id)
            if row is None or row.project_id != project_id:
                raise ConversationNotFoundError(f"No conversation {conversation_id!r} in this project")
            last = (
                await session.execute(
                    select(func.max(MessageRow.seq)).where(MessageRow.conversation_id == conversation_id)
                )
            ).scalar()
            seq = int(last or 0)
            rows = []
            for message in messages:
                seq += 1
                rows.append(
                    MessageRow(
                        id=message.get("id") or new_id(MESSAGE_PREFIX),
                        conversation_id=conversation_id,
                        seq=seq,
                        role=message["role"],
                        text=message["text"],
                        proposals=message.get("proposals") or [],
                        based_on=message.get("based_on") or [],
                        suggestions=message.get("suggestions") or [],
                        created_at=message.get("created_at") or now,
                    )
                )
            session.add_all(rows)
            row.updated_at = now
            if context is not None:
                row.context = context
        return [_message(r) for r in rows]

    async def update_proposal(
        self, project_id: str, conversation_id: str, proposal_id: str, changes: dict[str, Any]
    ) -> dict[str, Any]:
        """Change a proposal's fields (status, applied_step_ids) inside the message that carries it."""
        await self.ready()
        async with self._session() as session, session.begin():
            row = await session.get(ConversationRow, conversation_id)
            if row is None or row.project_id != project_id:
                raise ConversationNotFoundError(f"No conversation {conversation_id!r} in this project")
            query = select(MessageRow).where(MessageRow.conversation_id == conversation_id)
            for message in (await session.execute(query)).scalars():
                proposals = list(message.proposals or [])
                for i, proposal in enumerate(proposals):
                    if proposal.get("id") == proposal_id:
                        proposals[i] = {**proposal, **changes}
                        message.proposals = proposals  # a new list, so the JSON column is written
                        row.updated_at = datetime.now(UTC)
                        return proposals[i]
        raise ProposalNotFoundError(f"No proposal {proposal_id!r} in conversation {conversation_id!r}")


_store: AssistantStore | None = None


def get_assistant_store() -> AssistantStore:
    """The store for the configured run-store database."""
    global _store
    url = default_url()
    if _store is None or _store.url != url:
        _store = AssistantStore(url)
    return _store


async def reset_assistant_store() -> None:
    """Tests and shutdown: drop the cached store."""
    global _store
    if _store is not None:
        await _store.close()
    _store = None
