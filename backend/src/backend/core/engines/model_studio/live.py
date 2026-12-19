"""Live co-editing room per model graph (d21 CoEditing, ISS-0121).

Everyone who opens a stored graph joins its room over a WebSocket (``/model-graphs/{id}/live``). The server is the
authority: a client sends a batch of operations (``live_ops``) with the room ``version`` it was based on; the server
checks the batch against its copy (schema and no new breaking structure error), gives it the next version, applies it
and sends it to everyone in the room. The author's echo is the acknowledgement.

Versions and conflicts:

- a batch based on the latest version applies as is;
- a stale batch of field operations is rebased onto the latest copy: last writer wins per (node, field). When an
  operation overwrites a field someone else changed after the batch's base, both authors get a ``conflict`` frame;
- a stale ``replace_package`` batch, a batch older than the room's log (``live_log_size``) or one that no longer
  applies (its node was removed) is refused with a ``rejected`` frame; the client then resyncs from the ``room`` frame.

Accepted batches are written to the working copy at once and saved as a revision after ``live_save_seconds`` of quiet
(``ModelGraphStore.save``), and when the last person leaves.

Rooms live in the API process. With ``ORCHESTRATION_BACKEND=shared_memory`` several API processes share them through a
Redis pub/sub channel: versions are assigned and published in one atomic step (a Lua script), so every process applies
batches in the same order; presence travels on the same channel. Limits: a process that opens a room loads the stored
working copy and the current version, so a batch published in the same instant may be missed until the next ``room``
frame; co-editors on a process that died disappear after ``live_presence_ttl_seconds``.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import logging
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from backend.core.engines.model_studio import live_ops
from backend.core.engines.model_studio.config import MODEL_STUDIO, ModelStudioConfig
from backend.core.engines.model_studio.store import ModelGraphStore

logger = logging.getLogger(__name__)

Send = Callable[[dict[str, Any]], Awaitable[None]]
ColourSlots = Callable[[str, str], Awaitable[dict[str, int]]]  # (graph id, project id) -> user id -> presence slot
Handler = Callable[[dict[str, Any]], Awaitable[None]]
CHANNEL = "model-studio:live"
VERSION_KEY = "model-studio:live:version:"
# INCR the graph's version and publish the message with it, atomically: subscribers receive batches in version order.
_PUBLISH_SCRIPT = """
local version = redis.call('INCR', KEYS[1])
redis.call('PUBLISH', ARGV[1], version .. '|' .. ARGV[2])
return version
"""


class LiveBus(Protocol):
    """Carries room messages between the API processes that hold a room of the same graph."""

    async def start(self, handler: Handler) -> None: ...

    async def publish(self, message: dict[str, Any], sequenced: bool = False) -> None: ...

    async def version(self, graph_id: str) -> int: ...

    async def close(self) -> None: ...


class LocalBus:
    """One API process: messages go straight back to the hub; versions are counted in memory."""

    def __init__(self) -> None:
        self._handler: Handler | None = None
        self._versions: dict[str, int] = {}

    async def start(self, handler: Handler) -> None:
        self._handler = handler

    async def publish(self, message: dict[str, Any], sequenced: bool = False) -> None:
        if sequenced:
            graph_id = message["graph_id"]
            self._versions[graph_id] = self._versions.get(graph_id, 0) + 1
            message = {**message, "version": self._versions[graph_id]}
        if self._handler is not None:
            await self._handler(message)

    async def version(self, graph_id: str) -> int:
        return self._versions.get(graph_id, 0)

    async def close(self) -> None:
        self._handler = None


class RedisBus:
    """Several API processes (``shared_memory``): one pub/sub channel; versions in ``model-studio:live:version:<id>``."""

    def __init__(self, url: str) -> None:
        from redis.asyncio import Redis

        self.redis = Redis.from_url(url, decode_responses=True)
        self._task: asyncio.Task[None] | None = None

    async def start(self, handler: Handler) -> None:
        pubsub = self.redis.pubsub()
        await pubsub.subscribe(CHANNEL)
        self._task = asyncio.create_task(self._listen(pubsub, handler))

    async def _listen(self, pubsub: Any, handler: Handler) -> None:
        try:
            async for raw in pubsub.listen():
                if raw.get("type") != "message":
                    continue
                version, _, body = str(raw["data"]).partition("|")
                try:
                    message = json.loads(body)
                    if version:
                        message["version"] = int(version)
                    await handler(message)
                except (ValueError, KeyError):
                    logger.exception("Bad live room message: %.200r", raw.get("data"))
        finally:
            with contextlib.suppress(Exception):  # the connection may already be gone at shutdown
                await pubsub.aclose()

    async def publish(self, message: dict[str, Any], sequenced: bool = False) -> None:
        body = json.dumps(message)
        if sequenced:
            await self.redis.eval(_PUBLISH_SCRIPT, 1, VERSION_KEY + message["graph_id"], CHANNEL, body)  # type: ignore[misc]
        else:
            await self.redis.publish(CHANNEL, "|" + body)

    async def version(self, graph_id: str) -> int:
        value = await self.redis.get(VERSION_KEY + graph_id)
        return int(value or 0)

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        await self.redis.aclose()


@dataclass
class Participant:
    connection_id: str
    user: dict[str, Any]
    node_uid: str | None = None
    editing: bool = False
    cursor: dict[str, float] | None = None
    seen: float = field(default_factory=time.monotonic)

    def to_dict(self) -> dict[str, Any]:
        return {
            "connection_id": self.connection_id,
            "user": self.user,
            "node_uid": self.node_uid,
            "editing": self.editing,
            "cursor": self.cursor,
        }


@dataclass
class Room:
    graph_id: str
    project_id: str
    package: dict[str, Any]
    version: int
    revision_number: int
    participants: dict[str, Participant] = field(default_factory=dict)
    sockets: dict[str, Send] = field(default_factory=dict)  # this process's connections
    recent: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=MODEL_STUDIO.live_recent_changes))
    log: deque[tuple[int, str, list[tuple[str, str, str]]]] = field(default_factory=deque)
    validated: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    save_task: asyncio.Task[None] | None = None
    last_author: dict[str, str] | None = None
    slots: dict[str, int] = field(default_factory=dict)  # presence slot of everyone who commented on the graph


class LiveHub:
    """The rooms of this API process."""

    def __init__(
        self,
        store: ModelGraphStore,
        colour_slots: ColourSlots,
        initials: Callable[[str], str],
        bus: LiveBus | None = None,
        config: ModelStudioConfig = MODEL_STUDIO,
    ) -> None:
        """``colour_slots`` and ``initials`` come from the layer above (the comment threads and the people helpers
        live in ``core/features``): the hub colours a person like their comments and shows their initials."""
        self.store = store
        self.colour_slots = colour_slots
        self.initials = initials
        self.bus: LiveBus = bus or LocalBus()
        self.config = config
        self.process_id = uuid.uuid4().hex[:12]
        self.rooms: dict[str, Room] = {}
        self._started = False
        self._owner: dict[str, str] = {}  # connection id -> graph id
        self._join_lock: asyncio.Lock | None = None

    async def _start(self) -> None:
        if not self._started:
            self._started = True
            await self.bus.start(self._on_message)

    async def close(self) -> None:
        for room in self.rooms.values():
            await self._flush(room)
        await self.bus.close()

    # ---- joining and leaving ---------------------------------------------------------------------------------------

    async def _room(self, graph_id: str, project_id: str) -> Room:
        room = self.rooms.get(graph_id)
        if room is not None and (room.sockets or room.participants):
            return room
        graph = await asyncio.to_thread(self.store.get, graph_id)
        version = await self.bus.version(graph_id)
        if room is None:
            room = Room(graph_id, project_id, graph["package"], version, graph.get("revision_count") or 0)
            self.rooms[graph_id] = room
            await self.bus.publish({"graph_id": graph_id, "kind": "hello", "origin": self.process_id})
        else:  # an idle room: the working copy may have been saved with PUT since
            room.package, room.version = graph["package"], max(version, room.version)
            room.revision_number = graph.get("revision_count") or room.revision_number
        return room

    def _person(self, room: Room, user: dict[str, str]) -> dict[str, Any]:
        """Name, initials and presence colour: the slot of the person's comments, else the first one nobody uses."""
        slots = room.slots
        colour = slots.get(user["id"])
        if colour is None:
            taken = set(slots.values()) | {
                p.user.get("color") for p in room.participants.values() if p.user["id"] != user["id"]
            }
            same = next((p.user["color"] for p in room.participants.values() if p.user["id"] == user["id"]), None)
            colour = same if same is not None else next(i for i in range(len(taken) + 1) if i not in taken)
        return {
            "id": user["id"],
            "name": user["name"],
            "kind": "user",
            "initials": self.initials(user["name"]),
            "color": colour,
        }

    async def refresh_slots(self, graph_id: str) -> None:
        """Re-read the presence colours of the graph's commenters (a no-op without an open room)."""
        room = self.rooms.get(graph_id)
        if room is not None:
            room.slots = await self.colour_slots(room.graph_id, room.project_id)

    async def join(self, graph_id: str, project_id: str, user: dict[str, str], send: Send) -> str:
        """Add a connection to the graph's room; it receives the ``room`` frame first."""
        await self._start()
        if self._join_lock is None:
            self._join_lock = asyncio.Lock()
        async with self._join_lock:  # two first joins must not both load the room
            room = await self._room(graph_id, project_id)
            await self.refresh_slots(graph_id)
            connection_id = f"lc_{uuid.uuid4().hex[:12]}"
            participant = Participant(connection_id, self._person(room, user))
            room.sockets[connection_id] = send
            room.participants[connection_id] = participant
            self._owner[connection_id] = graph_id
        await self._safe_send(room, connection_id, self._room_frame(room, connection_id))
        await self._publish_presence(room, participant)
        return connection_id

    async def leave(self, connection_id: str) -> None:
        graph_id = self._owner.pop(connection_id, None)
        room = self.rooms.get(graph_id or "")
        if room is None:
            return
        room.sockets.pop(connection_id, None)
        room.participants.pop(connection_id, None)
        await self.bus.publish({"graph_id": room.graph_id, "kind": "leave", "connection_id": connection_id})
        if not room.sockets:
            await self._flush(room)

    # ---- frames from a client --------------------------------------------------------------------------------------

    async def handle(self, connection_id: str, frame: Any) -> None:
        room = self.rooms.get(self._owner.get(connection_id, ""))
        if room is None:
            return
        participant = room.participants.get(connection_id)
        if participant is None or not isinstance(frame, dict):
            await self._safe_send(room, connection_id, {"type": "error", "message": "Send a JSON object"})
            return
        participant.seen = time.monotonic()
        kind = frame.get("type")
        if kind == "ops":
            await self._ops(room, participant, frame)
        elif kind == "cursor":
            participant.cursor = _cursor(frame.get("cursor"))
            await self._publish_presence(room, participant)
        elif kind == "select":
            node = frame.get("node_uid")
            participant.node_uid = node if isinstance(node, str) and node else None
            participant.editing = bool(frame.get("editing")) and participant.node_uid is not None
            await self._publish_presence(room, participant)
        elif kind == "ping":
            await self._safe_send(room, connection_id, {"type": "pong"})
            await self._publish_presence(room, participant)
        elif kind == "sync":
            await self._safe_send(room, connection_id, self._room_frame(room, connection_id))
        else:
            await self._safe_send(room, connection_id, {"type": "error", "message": f"Unknown frame type {kind!r}"})

    async def _ops(self, room: Room, participant: Participant, frame: dict[str, Any]) -> None:
        client_op_id = frame.get("client_op_id")

        async def reject(code: str, reason: str) -> None:
            await self._safe_send(
                room,
                participant.connection_id,
                {
                    "type": "rejected",
                    "client_op_id": client_op_id,
                    "code": code,
                    "reason": reason,
                    "version": room.version,
                },
            )

        base = frame.get("base_version")
        if not isinstance(base, int) or isinstance(base, bool):
            await reject("invalid", "base_version must be the room version the batch was made on")
            return
        async with room.lock:
            try:
                ops = live_ops.parse_ops(frame.get("ops"), self.config.live_max_ops)
            except live_ops.LiveOpError as exc:
                await reject(exc.code, str(exc))
                return
            if base > room.version:
                await reject("stale", f"Version {base} is ahead of the room ({room.version}); resync")
                return
            if base < room.version:
                if any(op.op == "replace_package" for op in ops):
                    await reject("stale", "The graph changed since this edit was made; reload it and try again")
                    return
                oldest = room.log[0][0] if room.log else room.version + 1
                if base + 1 < oldest:
                    await reject("stale", "This edit is based on a version the room no longer remembers; resync")
                    return
            keys = [k for k in (live_ops.touched(op) for op in ops) if k is not None]
            conflicts = [
                {"connection_id": author, "key": list(key)}
                for version, author, written in room.log
                if version > base and author != participant.connection_id
                for key in keys
                if any(live_ops.overlaps(key, other) for other in written)
            ]
            before = room.package
            try:
                after = live_ops.apply_ops(before, ops, strict=True)
                await asyncio.to_thread(live_ops.check_batch, before, after)
            except live_ops.LiveOpError as exc:
                await reject(exc.code, str(exc))
                return
            message = {
                "graph_id": room.graph_id,
                "kind": "ops",
                "origin": self.process_id,
                "connection_id": participant.connection_id,
                "author": participant.user,
                "client_op_id": client_op_id,
                "ops": [op.model_dump(mode="json", exclude_none=True) for op in ops],
                "conflicts": conflicts,
            }
            await self.bus.publish(message, sequenced=True)

    # ---- messages from the bus (this process's own included) ------------------------------------------------------

    async def _on_message(self, message: dict[str, Any]) -> None:
        room = self.rooms.get(message.get("graph_id", ""))
        if room is None:
            return
        kind = message.get("kind")
        if kind == "ops":
            await self._apply(room, message)
        elif kind == "presence":
            data = message["participant"]
            known = room.participants.get(data["connection_id"])
            if known is None or data["connection_id"] not in room.sockets:
                room.participants[data["connection_id"]] = Participant(**data)
            await self._broadcast_presence(room)
        elif kind == "leave":
            if message["connection_id"] not in room.sockets:
                room.participants.pop(message["connection_id"], None)
            await self._broadcast_presence(room)
        elif kind == "hello" and message.get("origin") != self.process_id:
            for connection_id in room.sockets:
                await self._publish_presence(room, room.participants[connection_id])
        elif kind == "comment":
            await self.refresh_slots(room.graph_id)
            for connection_id in list(room.sockets):
                await self._safe_send(room, connection_id, {"type": "comment", **message["payload"]})

    async def _apply(self, room: Room, message: dict[str, Any]) -> None:
        version = int(message["version"])
        if version <= room.version:
            return  # already in the copy this room loaded
        ops = [live_ops.GraphOp.model_validate(op) for op in message["ops"]]
        before = room.package
        room.package = live_ops.apply_ops(before, ops, strict=False)
        room.version = version
        room.validated = True
        author: dict[str, Any] = message["author"]
        found = live_ops.changes(before, room.package, author)
        room.recent.extendleft(found)
        keys = [k for k in (live_ops.touched(op) for op in ops) if k is not None]
        room.log.append((version, message["connection_id"], keys))
        while len(room.log) > self.config.live_log_size:
            room.log.popleft()
        frame = {
            "type": "ops",
            "version": version,
            "ops": message["ops"],
            "author": author,
            "connection_id": message["connection_id"],
            "client_op_id": message.get("client_op_id"),
            "changes": found,
        }
        for connection_id in list(room.sockets):
            await self._safe_send(room, connection_id, frame)
        conflicts = message.get("conflicts") or []
        for conflict in conflicts:
            other = room.participants.get(conflict["connection_id"])
            notice = {
                "type": "conflict",
                "version": version,
                "node_uid": conflict["key"][1],
                "setting": None if conflict["key"][2] in (live_ops.WHOLE_NODE, "inputs") else conflict["key"][2],
                "winner": author,
                "overwritten": other.user if other else None,
            }
            for connection_id in {message["connection_id"], conflict["connection_id"]} & set(room.sockets):
                await self._safe_send(room, connection_id, notice)
        if message.get("origin") == self.process_id:
            room.last_author = {"id": author["id"], "name": author["name"]}
            await asyncio.to_thread(self.store.save_working, room.graph_id, room.package)
            self._schedule_save(room)

    # ---- saving ----------------------------------------------------------------------------------------------------

    def _schedule_save(self, room: Room) -> None:
        if room.save_task is not None and not room.save_task.done():
            room.save_task.cancel()
        room.save_task = asyncio.create_task(self._save_later(room))

    async def _save_later(self, room: Room) -> None:
        await asyncio.sleep(self.config.live_save_seconds)
        await self._save(room)

    async def _save(self, room: Room) -> None:
        from backend.core.engines.model_studio.mgir import ModelPackage

        package = ModelPackage.model_validate(room.package)
        try:
            result = await asyncio.to_thread(self.store.save, room.graph_id, package, room.last_author)
        except LookupError:
            logger.warning("Live room of %s could not save: the graph was deleted", room.graph_id)
            return
        room.revision_number = result.get("revision_count") or room.revision_number
        room.last_author = None

    async def _flush(self, room: Room) -> None:
        """Save a pending revision now (the last person left, or the server stops)."""
        task, room.save_task = room.save_task, None
        if task is not None and not task.done():
            task.cancel()
            await self._save(room)

    # ---- events from REST routes -----------------------------------------------------------------------------------

    async def push_comment(self, graph_id: str, event: str, comment: dict[str, Any]) -> None:
        """A comment, reply or resolution written over REST: shown in every open studio of the graph."""
        await self.refresh_slots(graph_id)
        await self.bus.publish(
            {"graph_id": graph_id, "kind": "comment", "payload": {"event": event, "comment": comment}}
        )

    async def saved(self, graph_id: str, package: dict[str, Any], author: dict[str, str]) -> None:
        """The working copy was replaced with PUT while a room is open: send it to the room as a whole package."""
        room = self.rooms.get(graph_id)
        if room is None or not room.participants:
            return
        await self.refresh_slots(graph_id)
        await self.bus.publish(
            {
                "graph_id": graph_id,
                "kind": "ops",
                "origin": "rest",
                "connection_id": "rest",
                "author": self._person(room, author),
                "client_op_id": None,
                "ops": [{"op": "replace_package", "value": package}],
                "conflicts": [],
            },
            sequenced=True,
        )

    # ---- views -----------------------------------------------------------------------------------------------------

    def _prune(self, room: Room) -> None:
        limit = time.monotonic() - self.config.live_presence_ttl_seconds
        for connection_id in [c for c, p in room.participants.items() if c not in room.sockets and p.seen < limit]:
            room.participants.pop(connection_id, None)

    def snapshot(
        self, graph_id: str, you: dict[str, str] | None, connection_id: str | None = None
    ) -> dict[str, Any] | None:
        """The LiveRoom view for one person (``you``) or one connection; None when this process has no room."""
        room = self.rooms.get(graph_id)
        if room is None:
            return None
        self._prune(room)
        mine = room.participants.get(connection_id or "")
        you_id = mine.user["id"] if mine else (you or {}).get("id")
        participants = [
            {**p.to_dict(), "you": p.connection_id == connection_id if connection_id else p.user["id"] == you_id}
            for p in room.participants.values()
        ]
        if you and not any(p["user"]["id"] == you["id"] for p in participants):
            participants.insert(
                0,
                {
                    "connection_id": None,
                    "user": self._person(room, you),
                    "you": True,
                    "node_uid": None,
                    "editing": False,
                    "cursor": None,
                },
            )
        return {
            "graph_id": graph_id,
            "revision_number": room.revision_number,
            "version": room.version,
            "synced": True,
            "validated_by_server": room.validated,
            "participants": participants,
            "recent_changes": [c for c in room.recent if c["author"]["id"] != you_id],
        }

    def _room_frame(self, room: Room, connection_id: str) -> dict[str, Any]:
        return {
            "type": "room",
            "room": self.snapshot(room.graph_id, None, connection_id),
            "version": room.version,
            "package": copy.deepcopy(room.package),
            "connection_id": connection_id,
        }

    # ---- sending ---------------------------------------------------------------------------------------------------

    async def _publish_presence(self, room: Room, participant: Participant) -> None:
        await self.bus.publish({"graph_id": room.graph_id, "kind": "presence", "participant": participant.to_dict()})

    async def _broadcast_presence(self, room: Room) -> None:
        self._prune(room)
        for connection_id in list(room.sockets):
            view = self.snapshot(room.graph_id, None, connection_id)
            if view is not None:
                await self._safe_send(room, connection_id, {"type": "presence", "participants": view["participants"]})

    async def _safe_send(self, room: Room, connection_id: str, frame: dict[str, Any]) -> None:
        send = room.sockets.get(connection_id)
        if send is None:
            return
        try:
            await send(frame)
        except (RuntimeError, OSError) as exc:  # the socket closed under us; leave() follows
            logger.debug("Live room %s: could not send to %s: %s", room.graph_id, connection_id, exc)


def _cursor(value: Any) -> dict[str, float] | None:
    if not isinstance(value, dict):
        return None
    try:
        return {"x": float(value["x"]), "y": float(value["y"])}
    except (KeyError, TypeError, ValueError):
        return None
