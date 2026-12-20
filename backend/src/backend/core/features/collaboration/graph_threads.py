"""Model graph node comments as the Model Studio shows them (ISS-0292): numbered threads pinned to nodes.

They are ordinary comments of the generic store (``target_kind = model_graph``, ``anchor`` = the node uid), so
``GET /comments`` lists them and ``PATCH``/``DELETE /comments/{id}`` edit and delete them like any other. This module
only shapes the stored rows for the graph screen: a thread is a top-level comment with an anchor, its replies follow,
the number is the thread's position among the graph's threads (deleted ones keep their number), and each person has
the presence colour of their first appearance in the graph.
"""

from __future__ import annotations

from typing import Any

from backend.core.features.workspace.people import initials
from backend.core.tenancy.identity.store import Principal

STATUS_FILTERS = ("open", "resolved", "all")


def _threads(comments: list[dict[str, Any]]) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    """(top-level comment, replies) in creation order, for the node-pinned top-level comments only."""
    replies: dict[str, list[dict[str, Any]]] = {}
    for c in comments:
        if c["parent_id"]:
            replies.setdefault(c["parent_id"], []).append(c)
    return [(c, replies.get(c["id"], [])) for c in comments if not c["parent_id"] and c["anchor"]]


def colours(comments: list[dict[str, Any]]) -> dict[str, int]:
    """Presence colour slot per person id: the order in which people first appear in the graph's threads."""
    slots: dict[str, int] = {}
    for thread, replies in _threads(comments):
        for c in [thread, *replies]:
            slots.setdefault(c["author_id"], len(slots))
    return slots


def person(user_id: str, name: str | None, slots: dict[str, int]) -> dict[str, Any]:
    shown = name or user_id
    return {"id": user_id, "name": shown, "kind": "user", "initials": initials(shown), "color": slots.get(user_id)}


def _can_edit(comment: dict[str, Any], principal: Principal) -> bool:
    mine = comment["author_id"] in (principal.user_id, principal.subject)
    return not comment["deleted"] and (mine or principal.role == "admin")


def reply_view(c: dict[str, Any], slots: dict[str, int], principal: Principal) -> dict[str, Any]:
    return {
        "id": c["id"],
        "author": person(c["author_id"], c["author_name"], slots),
        "text": c["text"],
        "mentions": [m["id"] for m in c["mentions"]],
        "created_at": c["created_at"],
        "edited_at": c["edited_at"],
        "can_edit": _can_edit(c, principal),
    }


def thread_view(
    comments: list[dict[str, Any]], comment_id: str, labels: dict[str, str], principal: Principal
) -> dict[str, Any]:
    """One thread by its top-level comment id; KeyError when it is not a node thread of these comments."""
    slots = colours(comments)
    for number, (c, replies) in enumerate(_threads(comments), start=1):
        if c["id"] == comment_id:
            return _view(number, c, replies, labels, slots, principal)
    raise KeyError(comment_id)


def _view(
    number: int,
    c: dict[str, Any],
    replies: list[dict[str, Any]],
    labels: dict[str, str],
    slots: dict[str, int],
    principal: Principal,
) -> dict[str, Any]:
    resolved_by = (
        {"id": c["resolved_by_id"], "name": c["resolved_by_name"] or c["resolved_by_id"], "kind": "user"}
        if c["resolved_by_id"]
        else None
    )
    return {
        "id": c["id"],
        "number": number,
        "pin_color": slots.get(c["author_id"]),
        "node_uid": c["anchor"],
        "node_label": labels.get(c["anchor"], c["anchor"]),
        "author": person(c["author_id"], c["author_name"], slots),
        "text": c["text"] if not c["deleted"] else "(deleted)",
        "mentions": [m["id"] for m in c["mentions"]],
        "created_at": c["created_at"],
        "edited_at": c["edited_at"],
        "can_edit": _can_edit(c, principal),
        "resolved": c["resolved_at"] is not None,
        "resolved_by": resolved_by,
        "resolved_at": c["resolved_at"],
        "replies": [reply_view(r, slots, principal) for r in replies if not r["deleted"]],
    }


def threads(
    comments: list[dict[str, Any]], labels: dict[str, str], principal: Principal, status: str
) -> dict[str, Any]:
    """Threads matching ``status``, latest activity first, with both counts. A deleted comment is shown only while a
    live reply hangs under it."""
    slots = colours(comments)
    shown = []
    for number, (c, replies) in enumerate(_threads(comments), start=1):
        live = [r for r in replies if not r["deleted"]]
        if c["deleted"] and not live:
            continue
        shown.append(
            (_view(number, c, live, labels, slots, principal), max([c["created_at"], *(r["created_at"] for r in live)]))
        )
    resolved = sum(1 for t, _ in shown if t["resolved"])
    wanted = [(t, at) for t, at in shown if status == "all" or t["resolved"] == (status == "resolved")]
    wanted.sort(key=lambda pair: pair[1], reverse=True)
    return {"threads": [t for t, _ in wanted], "open_count": len(shown) - resolved, "resolved_count": resolved}
