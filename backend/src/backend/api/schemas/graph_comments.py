"""Request and response models of model graph comments and the live room."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar

from pydantic import Field

from backend.api.schemas.base import Contract
from backend.api.schemas.common import UserRef

_RAVI = {"id": "u_ravi", "name": "Ravi", "initials": "RV", "color": 2}


_CHETHAN = {"id": "u_chethan", "name": "Chethan", "initials": "CH", "color": 0}


_ASHA = {"id": "u_asha", "name": "Asha", "initials": "AK", "color": 1}


class GraphParticipant(UserRef):
    EXAMPLE: ClassVar[dict[str, Any]] = _RAVI
    initials: str | None = Field(None, description="NEW, avatar text, e.g. 'RV'")
    color: int | None = Field(None, description="NEW, presence colour slot of the person in this graph (0-based)")


class GraphComment(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "gc_7f1",
        "number": 2,
        "pin_color": 0,
        "node_uid": "head_7c2e",
        "node_label": "Classifier head",
        "author": _RAVI,
        "text": "Val loss climbs after epoch 9. Should we add dropout 0.1 before the head?",
        "mentions": [],
        "created_at": "2026-12-18T05:12:00Z",
        "resolved": False,
        "resolved_by": None,
        "resolved_at": None,
        "replies": [
            {
                "id": "cr_02",
                "author": _CHETHAN,
                "text": "@Ravi agreed. Sweep 12 had dropout and it scored +0.8 points.",
                "mentions": ["u_ravi"],
                "created_at": "2026-12-18T05:18:00Z",
            },
            {
                "id": "cr_03",
                "author": _ASHA,
                "text": "Adding it now. I will leave this open until the next run finishes.",
                "mentions": [],
                "created_at": "2026-12-18T05:21:00Z",
            },
        ],
    }
    id: str
    number: int | None = Field(None, description="NEW, 1-based thread number in the graph, shown on the node's pin")
    pin_color: int | None = Field(None, description="NEW, colour slot of the pin (presence palette, 0-based)")
    node_uid: str
    node_label: str = Field(description="label at the time of reading, e.g. 'Classifier head'")
    author: GraphParticipant
    text: str
    mentions: list[str]
    created_at: datetime
    edited_at: datetime | None = Field(None, description="set when the text was edited (PATCH /comments/{id})")
    can_edit: bool = Field(False, description="the caller may edit and delete it: its author or a project admin")
    resolved: bool
    resolved_by: UserRef | None = Field(None)
    resolved_at: datetime | None = Field(None)
    replies: list[GraphCommentReply]


class LiveCursor(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"x": 640, "y": 150}
    x: float = Field(description="canvas x of the pointer in the edited definition's layout coordinates")
    y: float = Field(description="canvas y of the pointer")


class LiveParticipant(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "user": _ASHA,
        "you": False,
        "node_uid": "block_e410",
        "editing": True,
        "cursor": LiveCursor.EXAMPLE,
    }
    connection_id: str | None = Field(
        None, description="NEW, the live connection (one person may have several tabs open); null for a GET caller"
    )
    user: GraphParticipant
    you: bool = Field(description="this connection's own entry (no cursor or tag is drawn for it)")
    node_uid: str | None = Field(None, description="uid of the node the person has selected, if any")
    editing: bool = Field(False, description="the person is changing a setting of that node right now")
    cursor: LiveCursor | None = Field(None, description="last pointer position on the canvas; null when off the canvas")


class LiveChange(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "author": _ASHA,
        "node_uid": "block_e410",
        "node_label": "Encoder block",
        "setting": "heads",
        "before": "8",
        "after": "12",
        "at": "2026-12-18T05:22:00Z",
    }
    author: GraphParticipant
    node_uid: str
    node_label: str = Field(description="node label at the time of the change")
    setting: str | None = Field(None, description="param name; null for an added, removed or rewired node")
    before: str | None = Field(None, description="display text")
    after: str | None = Field(None, description="display text")
    at: datetime


class LiveRoom(Contract):
    """The live editing room's state: the snapshot the socket sends first, then keeps current with presence and
    change events. The studio draws the avatars, the "Live · N editing" status, co-editors' cursors and node tags, and
    a toast for the latest change by someone else."""

    EXAMPLE: ClassVar[dict[str, Any]] = {
        "graph_id": "mg_2c44c63c91e7",
        "revision_number": 42,
        "version": 317,
        "synced": True,
        "validated_by_server": True,
        "participants": [
            {"user": _CHETHAN, "you": True, "node_uid": None, "editing": False, "cursor": None},
            LiveParticipant.EXAMPLE,
            {
                "user": _RAVI,
                "you": False,
                "node_uid": "head_7c2e",
                "editing": False,
                "cursor": {"x": 790, "y": 300},
            },
        ],
        "recent_changes": [LiveChange.EXAMPLE],
    }
    graph_id: str
    revision_number: int = Field(description="revision the room's working copy is based on")
    version: int = Field(0, description="NEW, the room's operation counter: send it as base_version with an edit")
    synced: bool = Field(description="every local change has been accepted by the server")
    validated_by_server: bool = Field(description="the working copy was validated by the server after the last change")
    participants: list[LiveParticipant] = Field(description="everyone in the room, this connection included")
    recent_changes: list[LiveChange] = Field(description="the latest changes by others, newest first")


class LiveOpsFrame(Contract):
    """Client -> server on ``WS /model-graphs/{id}/live`` (token as the ``llm-platform.bearer`` subprotocol, project
    as the ``project`` query parameter). Other client frames: ``{"type": "cursor", "cursor": {x, y} | null}``,
    ``{"type": "select", "node_uid", "editing"}``, ``{"type": "ping"}`` and ``{"type": "sync"}`` (send the room again).
    Operations are defined in ``core/engines/model_studio/live_ops.py``."""

    EXAMPLE: ClassVar[dict[str, Any]] = {
        "type": "ops",
        "base_version": 317,
        "client_op_id": "c_18",
        "ops": [{"op": "set_param", "node": "block_e410", "param": "heads", "value": 12}],
    }
    type: str = Field(description="'ops'")
    base_version: int = Field(description="room version the edit was made on")
    client_op_id: str | None = Field(None, description="echoed in the ops (acknowledgement) or rejected frame")
    ops: list[dict[str, Any]] = Field(description="GraphOps: set_param, set_node, remove_node, add_edge, ...")


class LiveServerFrame(Contract):
    """Server -> client frames: ``room`` first (snapshot, package and version), then ``ops`` (an accepted batch, to
    everyone including its author), ``presence``, ``comment`` (a thread written over REST), ``rejected`` (to the
    author: ``stale``, ``invalid`` or ``structure``), ``conflict`` (to both authors when a later batch overwrote a
    field), ``pong`` and ``error``."""

    EXAMPLE: ClassVar[dict[str, Any]] = {
        "type": "ops",
        "version": 318,
        "connection_id": "lc_5b1d0e2a9f3c",
        "client_op_id": "c_18",
        "author": _ASHA,
        "ops": [{"op": "set_param", "node": "block_e410", "param": "heads", "value": 12}],
        "changes": [LiveChange.EXAMPLE],
    }
    type: str = Field(description="room, ops, presence, comment, rejected, conflict, pong or error")
    version: int | None = Field(None, description="room version after the frame")
    connection_id: str | None = Field(None, description="the connection the frame is about")
    client_op_id: str | None = Field(None)
    author: GraphParticipant | None = Field(None)
    ops: list[dict[str, Any]] | None = Field(None)
    changes: list[LiveChange] | None = Field(None)


class GraphCommentList(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "threads": [
            GraphComment.EXAMPLE,
            {
                **GraphComment.EXAMPLE,
                "id": "gc_3a9",
                "number": 1,
                "pin_color": 1,
                "node_uid": "patch_91b0",
                "node_label": "Patch embed",
                "author": _ASHA,
                "text": "Try 14×14 patches for small lesions?",
                "created_at": "2026-12-17T09:30:00Z",
                "replies": [
                    {
                        "id": "cr_04",
                        "author": _CHETHAN,
                        "text": "Worth a sweep.",
                        "mentions": [],
                        "created_at": "2026-12-17T10:02:00Z",
                    },
                    {
                        "id": "cr_05",
                        "author": _RAVI,
                        "text": "Agreed.",
                        "mentions": [],
                        "created_at": "2026-12-17T10:40:00Z",
                    },
                ],
            },
            {
                **GraphComment.EXAMPLE,
                "id": "gc_c41",
                "number": 3,
                "pin_color": 2,
                "node_uid": "loss_5d17",
                "node_label": "Cross-entropy",
                "author": _CHETHAN,
                "text": "Weight classes by frequency, Proliferative is rare.",
                "created_at": "2026-12-16T11:05:00Z",
                "replies": [],
            },
        ],
        "open_count": 3,
        "resolved_count": 4,
    }
    threads: list[GraphComment] = Field(description="matching the status filter, latest activity first")
    open_count: int = Field(description="NEW, open threads in the graph")
    resolved_count: int = Field(description="NEW, resolved threads in the graph ('Show resolved (4)')")


class GraphCommentInput(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "node_uid": "head_7c2e",
        "text": "Val loss climbs after epoch 9. Should we add dropout 0.1 before the head?",
    }
    node_uid: str
    text: str = Field(description="1..4000 chars")


class GraphCommentPatch(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"resolved": True}
    resolved: bool


class GraphCommentReply(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "cr_02",
        "author": _CHETHAN,
        "text": "@Ravi agreed. Sweep 12 had dropout and it scored +0.8 points.",
        "mentions": ["u_ravi"],
        "created_at": "2026-12-18T05:18:00Z",
    }
    id: str
    author: GraphParticipant
    text: str
    mentions: list[str] = Field(description="user ids")
    created_at: datetime
    edited_at: datetime | None = Field(None)
    can_edit: bool = Field(False)


class GraphReplyInput(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"text": "@Ravi agreed. Sweep 12 had dropout and it scored +0.8 points."}
    text: str = Field(description="1..4000 chars")
