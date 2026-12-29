"""The rules of comments and notes: who may change what, mentions, and the notifications a comment causes.

The routes check the role (viewers read, developers write); this module adds ownership: only a comment's author or a
project admin edits its text or deletes it, and anyone who may write can resolve a thread.
"""

from __future__ import annotations

from typing import Any

from backend.core.features.collaboration import mentions
from backend.core.features.collaboration.store import CollaborationStore, CommentNotFoundError
from backend.core.features.workspace.people import actor_ref, initials
from backend.core.tenancy.identity.store import Principal

TEXT_MAX = 4000
NOTE_MAX = 20000
EXCERPT_CHARS = 140


class CommentPermissionError(PermissionError):
    """The caller may not change this comment."""


class CommentInvalidError(ValueError):
    """The request is not valid for the comment (empty text, a reply to a reply, resolving a reply)."""


def author_of(principal: Principal) -> tuple[str, str]:
    """Who is acting, as stored: the user id when there is one, else the subject (authentication off)."""
    return principal.user_id or principal.subject, principal.name


def _mine(principal: Principal, comment: dict[str, Any]) -> bool:
    return comment["author_id"] in (principal.user_id, principal.subject)


def user_ref(member: dict[str, Any]) -> dict[str, Any]:
    name = str(member.get("name") or member["user_id"])
    return {"id": member["user_id"], "name": name, "initials": initials(name)}


def view(comment: dict[str, Any], replies: int, principal: Principal) -> dict[str, Any]:
    """A stored comment as the API returns it."""
    resolved_by = actor_ref(comment["resolved_by_id"], comment["resolved_by_name"])
    return {
        "id": comment["id"],
        "target": {
            "kind": comment["target_kind"],
            "id": comment["target_id"],
            "label": comment["target_label"] or comment["target_id"],
        },
        "anchor": comment["anchor"],
        "parent_id": comment["parent_id"],
        "author": actor_ref(comment["author_id"], comment["author_name"]),
        "text": comment["text"],
        "mentions": comment["mentions"],
        "created_at": comment["created_at"],
        "edited_at": comment["edited_at"],
        "resolved": comment["resolved_at"] is not None,
        "resolved_by": resolved_by,
        "resolved_at": comment["resolved_at"],
        "deleted": comment["deleted"],
        "reply_count": replies,
        "can_edit": not comment["deleted"] and (_mine(principal, comment) or principal.role == "admin"),
    }


def thread_views(comments: list[dict[str, Any]], principal: Principal, status: str) -> list[dict[str, Any]]:
    """Top-level comments (newest first by thread activity is the caller's job) with their replies following each.

    A deleted comment is listed only while a live reply hangs under it. ``status`` filters the top-level comments:
    ``open``, ``resolved`` or ``all``."""
    live_replies: dict[str, list[dict[str, Any]]] = {}
    for c in comments:
        if c["parent_id"] and not c["deleted"]:
            live_replies.setdefault(c["parent_id"], []).append(c)
    out: list[dict[str, Any]] = []
    for c in comments:
        if c["parent_id"]:
            continue
        replies = live_replies.get(c["id"], [])
        if c["deleted"] and not replies:
            continue
        resolved = c["resolved_at"] is not None
        if (status == "open" and resolved) or (status == "resolved" and not resolved):
            continue
        out.append(view(c, len(replies), principal))
        out.extend(view(r, 0, principal) for r in replies)
    return out


def _excerpt(text: str) -> str:
    return text if len(text) <= EXCERPT_CHARS else text[:EXCERPT_CHARS] + "..."


async def _notify_mentioned(
    store: CollaborationStore,
    principal: Principal,
    project_id: str,
    user_ids: list[str],
    text: str,
    target: dict[str, str | None],
) -> None:
    await store.add_notifications(
        project_id,
        user_ids,
        {
            "kind": "mention",
            "category": "mention",
            "severity": "info",
            "title": f"{principal.name} mentioned you",
            "text": _excerpt(text),
            "actor": author_of(principal),
            "target": target,
        },
    )


async def create(
    store: CollaborationStore,
    principal: Principal,
    project_id: str,
    members: list[dict[str, Any]],
    target: dict[str, str | None],
    text: str,
    parent_id: str | None,
    anchor: str | None = None,
) -> dict[str, Any]:
    """Add a comment or a reply; mentioned members (and the parent's author on a reply) are notified."""
    text = text.strip()
    if not text:
        raise CommentInvalidError("A comment needs some text")
    if len(text) > TEXT_MAX:
        raise CommentInvalidError(f"A comment is at most {TEXT_MAX} characters")
    parent: dict[str, Any] | None = None
    if parent_id:
        parent = await store.get_comment(project_id, parent_id)
        if parent["parent_id"] or parent["deleted"]:
            raise CommentInvalidError("Reply to a live top-level comment")
        target = {"kind": parent["target_kind"], "id": parent["target_id"], "label": parent["target_label"]}
        anchor = parent["anchor"]
    mentioned = [user_ref(m) for m in mentions.resolve(text, members)]
    author = author_of(principal)
    created = await store.add_comment(project_id, target, author, text, mentioned, parent_id, anchor)
    me = {principal.user_id, principal.subject}
    where = {"kind": target["kind"], "id": target["id"], "label": target["label"] or target["id"]}
    actor = (author[0], author[1])
    to_mention = [m["id"] for m in mentioned if m["id"] not in me]
    await _notify_mentioned(store, principal, project_id, to_mention, text, where)
    if parent and parent["author_id"] not in me and parent["author_id"] not in to_mention:
        await store.add_notifications(
            project_id,
            [parent["author_id"]],
            {
                "kind": "comment_reply",
                "category": "info",
                "severity": "info",
                "title": f"{principal.name} replied to your comment",
                "text": _excerpt(text),
                "actor": actor,
                "target": where,
            },
        )
    return view(created, 0, principal)


async def update(
    store: CollaborationStore,
    principal: Principal,
    project_id: str,
    members: list[dict[str, Any]],
    comment_id: str,
    text: str | None,
    resolved: bool | None,
) -> dict[str, Any]:
    """Change a comment's text or resolve it; members the new text mentions for the first time are notified."""
    comment = await store.get_comment(project_id, comment_id)
    if comment["deleted"]:
        raise CommentNotFoundError(f"No comment {comment_id!r} in this project")
    new_text: str | None = None
    found: list[dict[str, Any]] | None = None
    if text is not None:
        if not (_mine(principal, comment) or principal.role == "admin"):
            raise CommentPermissionError("Only the author or a project admin can edit a comment")
        new_text = text.strip()
        if not new_text or len(new_text) > TEXT_MAX:
            raise CommentInvalidError(f"A comment has 1 to {TEXT_MAX} characters")
        found = [user_ref(m) for m in mentions.resolve(new_text, members)]
    if resolved is not None and comment["parent_id"]:
        raise CommentInvalidError("Only a top-level comment can be resolved")
    flag = (resolved, *author_of(principal)) if resolved is not None else None
    updated = await store.update_comment(project_id, comment_id, new_text, found, flag)
    if new_text and found:
        told = {principal.user_id, principal.subject, *(m["id"] for m in comment["mentions"])}
        where = {k: comment[f"target_{k}"] for k in ("kind", "id")}
        where["label"] = comment["target_label"] or comment["target_id"]
        newly = [m["id"] for m in found if m["id"] not in told]
        await _notify_mentioned(store, principal, project_id, newly, new_text, where)
    replies = [c for c in await store.list_comments(project_id, comment["target_kind"], comment["target_id"])]
    count = sum(1 for c in replies if c["parent_id"] == comment_id and not c["deleted"])
    return view(updated, count, principal)


async def delete(store: CollaborationStore, principal: Principal, project_id: str, comment_id: str) -> dict[str, Any]:
    comment = await store.get_comment(project_id, comment_id)
    if not (_mine(principal, comment) or principal.role == "admin"):
        raise CommentPermissionError("Only the author or a project admin can delete a comment")
    await store.delete_comment(project_id, comment_id)
    return comment
