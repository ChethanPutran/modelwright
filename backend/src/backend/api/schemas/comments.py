"""Comments and notes on project objects (ISS-0277, ISS-0230; proposal docs/design/test-reports/notifications-comments-notes-proposal.md).

Targets share ``ObjectRef``. Decisions taken from the proposal's open questions: comments on a model version stay on
that version; deleting a comment is soft (replies keep their thread); no per-user notification settings in this slice.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract
from backend.api.schemas.common import ActorRef, UserRef
from backend.api.schemas.notifications import ObjectRef

TargetKind = Literal["run", "model_version", "pipeline", "dataset", "deployment", "model_graph", "project"]
_RUN = {"kind": "run", "id": "6c1e5c1e-0000-4000-8000-000000000012", "label": "#12"}
_ASHA = {"user_id": "u_asha", "name": "Asha K", "initials": "AK"}


class TargetRef(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = _RUN
    kind: TargetKind
    id: str = Field(min_length=1, max_length=255)
    label: str | None = Field(
        None, max_length=255, description="shown in notifications; the server fills it in when null"
    )


class Comment(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "c_7f1a2b",
        "target": _RUN,
        "anchor": None,
        "parent_id": None,
        "author": _ASHA,
        "text": "@ravi val loss climbs after epoch 9, can you check the learning rate?",
        "mentions": [{"id": "u_ravi", "name": "Ravi", "initials": "RA"}],
        "created_at": "2026-12-18T05:12:00Z",
        "edited_at": None,
        "resolved": False,
        "resolved_by": None,
        "resolved_at": None,
        "deleted": False,
        "reply_count": 1,
        "can_edit": True,
    }
    id: str
    target: ObjectRef
    anchor: str | None = Field(None, description="where in the target the comment is pinned: a model graph's node uid")
    parent_id: str | None = Field(None, description="set on a reply")
    author: ActorRef | None
    text: str = Field(description="markdown; empty on a deleted comment kept for its replies")
    mentions: list[UserRef] = Field(description="project members the text mentions with @email-local-part or @name")
    created_at: datetime
    edited_at: datetime | None = None
    resolved: bool = False
    resolved_by: ActorRef | None = None
    resolved_at: datetime | None = None
    deleted: bool = False
    reply_count: int = 0
    can_edit: bool = Field(False, description="the caller is the author or a project admin")


class Mentionable(Contract):
    """A person a comment can mention with ``@handle``: the project's members (everyone enabled in the default project)."""

    user_id: str
    name: str
    email: str | None = None
    role: str
    handle: str = Field(..., description="Inserted after the @; always resolves to this person")


class CommentCreate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"target": _RUN, "text": "@ravi please check the learning rate"}
    target: TargetRef | None = Field(None, description="omit on a reply: it follows the parent")
    text: str = Field(min_length=1, max_length=4000)
    parent_id: str | None = None


class CommentUpdate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"text": "Edited text", "resolved": True}
    text: str | None = Field(None, min_length=1, max_length=4000, description="author or project admin")
    resolved: bool | None = Field(None, description="any writer; top-level comments only")


class Note(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "markdown": "## Retina grading\nGoal: kappa above 0.85.",
        "updated_by": _ASHA,
        "updated_at": "2026-12-18T05:12:00Z",
        "revision": 3,
    }
    markdown: str = Field(description="empty, revision 0, when nobody wrote a note yet")
    updated_by: ActorRef | None = None
    updated_at: datetime | None = None
    revision: int


class NoteWrite(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"markdown": "## Retina grading", "base_revision": 3}
    markdown: str = Field(max_length=20000)
    base_revision: int | None = Field(
        None, description="the revision the editor loaded; 409 when the stored one is newer"
    )
