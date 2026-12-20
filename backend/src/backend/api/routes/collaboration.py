"""Comments and notes on project objects (ISS-0277, ISS-0230). Contracts: ``api/schemas/comments.py``.

Viewers read; writers (developer and above) comment and write notes; only a comment's author or a project admin edits
its text or deletes it. Everything is filtered by the request's project (``X-Project-Id``) and the writes are audited.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from backend.api.schemas.base import Page
from backend.api.schemas.comments import (
    Comment,
    CommentCreate,
    CommentUpdate,
    Mentionable,
    Note,
    NoteWrite,
    TargetKind,
)
from backend.controllers.collaboration_controller import CollaborationController, TargetNotFoundError
from backend.core.features.collaboration import service
from backend.core.features.collaboration.store import CommentNotFoundError, NoteConflictError
from backend.core.features.workspace.overview import page
from backend.core.features.workspace.people import actor_ref
from backend.core.tenancy.audit.events import annotate
from backend.core.tenancy.identity.auth import current_principal, current_project

router = APIRouter(tags=["collaboration"])

_controller = CollaborationController()
PAGE_LIMIT_MAX = 200
AUDIT_EXCERPT = 80


def get_collaboration_controller() -> CollaborationController:
    return _controller


def _http(exc: Exception) -> HTTPException:
    if isinstance(exc, (CommentNotFoundError, TargetNotFoundError)):
        return HTTPException(status.HTTP_404_NOT_FOUND, str(exc))
    if isinstance(exc, service.CommentPermissionError):
        return HTTPException(status.HTTP_403_FORBIDDEN, str(exc))
    if isinstance(exc, NoteConflictError):
        return HTTPException(status.HTTP_409_CONFLICT, str(exc))
    return HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc))


_ERRORS = (
    CommentNotFoundError,
    TargetNotFoundError,
    service.CommentPermissionError,
    service.CommentInvalidError,
    NoteConflictError,
)


@router.get("/comments", response_model=Page[Comment])
async def list_comments(
    request: Request,
    target_kind: TargetKind | None = Query(None),
    target_id: str | None = Query(None, max_length=255),
    status_filter: Literal["open", "resolved", "all"] = Query("all", alias="status"),
    limit: int = Query(100, ge=1, le=PAGE_LIMIT_MAX),
    cursor: str | None = Query(None),
    controller: CollaborationController = Depends(get_collaboration_controller),
) -> Page[Comment]:
    """Comment threads of the project (of one object when ``target_kind`` and ``target_id`` are given), newest thread
    first; each top-level comment is followed by its replies, oldest first."""
    items = await controller.list_comments(
        current_principal(request), current_project(request), target_kind, target_id, status_filter
    )
    return Page[Comment].model_validate(page(items, limit, cursor))


@router.get("/comments/mentionable", response_model=list[Mentionable])
async def mentionable(
    request: Request, controller: CollaborationController = Depends(get_collaboration_controller)
) -> list[Mentionable]:
    """The people a comment of this project can mention with ``@handle`` (for the comment box's autocomplete)."""
    return [Mentionable.model_validate(m) for m in await controller.mentionable(current_project(request))]


@router.post("/comments", response_model=Comment, status_code=status.HTTP_201_CREATED)
async def create_comment(
    body: CommentCreate, request: Request, controller: CollaborationController = Depends(get_collaboration_controller)
) -> Comment:
    """Comment on a run, model version, pipeline, dataset, deployment, model graph or the project, or reply to a
    comment. ``@handle`` mentions of project members notify them."""
    target = body.target.model_dump() if body.target else None
    try:
        created = await controller.create_comment(
            current_principal(request), current_project(request), target, body.text, body.parent_id
        )
    except _ERRORS as exc:
        raise _http(exc) from exc
    annotate(
        request,
        action="comment_added",
        resource_id=created["id"],
        resource_label=created["target"]["label"],
        summary=body.text[:AUDIT_EXCERPT],
    )
    return Comment.model_validate(created)


@router.patch("/comments/{comment_id}", response_model=Comment)
async def update_comment(
    comment_id: str,
    body: CommentUpdate,
    request: Request,
    controller: CollaborationController = Depends(get_collaboration_controller),
) -> Comment:
    """Edit the text (author or project admin) and/or resolve or reopen the thread (any writer)."""
    if body.text is None and body.resolved is None:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Send text and/or resolved")
    try:
        updated = await controller.update_comment(
            current_principal(request), current_project(request), comment_id, body.text, body.resolved
        )
    except _ERRORS as exc:
        raise _http(exc) from exc
    annotate(
        request,
        action="comment_edited" if body.text is not None else "comment_resolved",
        resource_id=comment_id,
        resource_label=updated["target"]["label"],
    )
    return Comment.model_validate(updated)


@router.delete("/comments/{comment_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_comment(
    comment_id: str, request: Request, controller: CollaborationController = Depends(get_collaboration_controller)
) -> None:
    """Delete a comment (author or project admin). Its replies stay under a "deleted" placeholder."""
    try:
        gone = await controller.delete_comment(current_principal(request), current_project(request), comment_id)
    except _ERRORS as exc:
        raise _http(exc) from exc
    annotate(request, action="comment_deleted", resource_id=comment_id, resource_label=gone["target_label"])


def _note(raw: dict[str, Any]) -> Note:
    shown = {k: v for k, v in raw.items() if k not in ("updated_by_id", "updated_by_name")}
    return Note.model_validate({**shown, "updated_by": actor_ref(raw["updated_by_id"], raw["updated_by_name"])})


@router.get("/notes/{target_kind}/{target_id:path}", response_model=Note)
async def get_note(
    target_kind: TargetKind,
    target_id: str,
    request: Request,
    controller: CollaborationController = Depends(get_collaboration_controller),
) -> Note:
    """The note of an object: an empty one at revision 0 when nobody wrote it yet."""
    try:
        return _note(await controller.get_note(current_project(request), target_kind, target_id))
    except _ERRORS as exc:
        raise _http(exc) from exc


@router.put("/notes/{target_kind}/{target_id:path}", response_model=Note)
async def put_note(
    target_kind: TargetKind,
    target_id: str,
    body: NoteWrite,
    request: Request,
    controller: CollaborationController = Depends(get_collaboration_controller),
) -> Note:
    """Replace the note. With ``base_revision`` a stale editor gets 409 instead of overwriting a newer note."""
    try:
        saved = await controller.put_note(
            current_principal(request),
            current_project(request),
            target_kind,
            target_id,
            body.markdown,
            body.base_revision,
        )
    except _ERRORS as exc:
        raise _http(exc) from exc
    annotate(request, action="note_saved", resource_id=target_id, resource_label=f"{target_kind} note")
    return _note(saved)
