"""Delivering a node's worker plan to its agent (D23 §5.2), through Redis like the run controls.

The API (the only writer of plans, kept in ``node_store``) publishes each node's plan to ``compute:plan:{node_id}`` with
a version. The node agent pulls it, applies it, and writes back the version it applied
(``compute:plan-applied:{node_id}``) and a heartbeat with the state of each unit (``compute:agent:{node_id}``, expiring
when the agent stops). Pull, not push: after the first attach no inbound connection to the node is needed.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol

from pydantic import BaseModel, Field, ValidationError

from backend.core.pipeline.compute.nodes import ComputeUnit, Node
from backend.core.pipeline.compute.reachability import ReachabilityCheck

if TYPE_CHECKING:
    from backend.core.pipeline.compute.node_store import NodeStore

logger = logging.getLogger(__name__)

PLAN_KEY = "compute:plan:{node_id}"
APPLIED_KEY = "compute:plan-applied:{node_id}"
AGENT_KEY = "compute:agent:{node_id}"
ACTIONS_KEY = "compute:actions:{node_id}"  # hash unit id -> action, taken (read and cleared) by the agent
UNIT_ACTIONS = ("restart", "stop_now")
# Worker log tails (D28 phase 3): requests by unit id, taken by the agent; each answer under its request id, briefly.
LOG_REQUESTS_KEY = "compute:log-requests:{node_id}"
LOG_REPLY_KEY = "compute:log-reply:{request_id}"
LOG_REPLY_TTL_SECONDS = 60
# An agent heartbeat older than this is gone (the key expires): the node shows "agent lost".
AGENT_HEARTBEAT_TTL_SECONDS = 60


class PlanFormatError(ValueError):
    """The plan in Redis cannot be read (not JSON, or not a plan)."""


class AsyncKeyValue(Protocol):
    """What the channel needs of ``redis.asyncio.Redis`` (decode_responses=True)."""

    async def get(self, name: str) -> Any: ...

    async def set(self, name: str, value: str, ex: int | None = None) -> Any: ...

    async def delete(self, *names: str) -> Any: ...

    async def hset(self, name: str, key: str, value: str) -> Any: ...

    async def hgetall(self, name: str) -> Any: ...

    async def hdel(self, name: str, *keys: str) -> Any: ...

    def scan_iter(self, match: str) -> Any: ...


class NodePlan(BaseModel):
    """What the agent runs: the node and its units, at a version that grows with every change."""

    version: int = Field(ge=1)
    node: Node
    units: list[ComputeUnit]
    published_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class UnitReport(BaseModel):
    """One unit's state as the agent sees it."""

    unit_id: str
    state: str
    pid: int | None = None
    restarts: int = 0
    last_exit_code: int | None = None
    message: str = ""


class LogRequest(BaseModel):
    """The API asks a node's agent for the end of one unit's log."""

    request_id: str
    lines: int = Field(ge=1)


class WorkerLog(BaseModel):
    """The agent's answer: the last lines of the unit's log (redacted on the node), or why there are none."""

    request_id: str
    unit_id: str
    available: bool
    text: str = ""
    truncated: bool = False
    size_bytes: int | None = None
    detail: str = ""
    read_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class AgentHeartbeat(BaseModel):
    node_id: str
    applied_version: int | None = None
    runtime: str = "process"
    gpus: list[dict[str, Any]] = Field(default_factory=list)
    units: list[UnitReport] = Field(default_factory=list)
    checks: list[ReachabilityCheck] = Field(default_factory=list)  # what the node reaches (D23 §6.5)
    checked_at: datetime | None = None  # when the agent ran those checks (at its start)
    last_seen: datetime = Field(default_factory=lambda: datetime.now(UTC))


class PlanChannel:
    """Both ends of the plan delivery: ``publish`` / ``applied`` / ``agent`` for the API, ``read`` / ``ack`` /
    ``beat`` for the agent."""

    def __init__(self, redis: AsyncKeyValue) -> None:
        self.redis = redis

    async def publish(self, node: Node, units: list[ComputeUnit], version: int) -> NodePlan:
        plan = NodePlan(version=version, node=node, units=units)
        await self.redis.set(PLAN_KEY.format(node_id=node.id), plan.model_dump_json())
        return plan

    async def withdraw(self, node_id: str) -> None:
        """Remove the node's plan (the node was removed); its agent then drains every unit."""
        await self.redis.delete(PLAN_KEY.format(node_id=node_id))

    async def read(self, node_id: str) -> NodePlan | None:
        raw = await self.redis.get(PLAN_KEY.format(node_id=node_id))
        if raw is None:
            return None
        try:
            return NodePlan.model_validate_json(raw)
        except ValidationError as exc:
            raise PlanFormatError(f"The plan of {node_id} cannot be read: {exc}") from exc

    async def request_action(self, node_id: str, unit_id: str, action: str) -> None:
        """Ask the node's agent to ``restart`` a unit or ``stop_now`` its worker (at its next pass, within seconds)."""
        if action not in UNIT_ACTIONS:
            raise ValueError(f"unknown unit action {action!r}")
        await self.redis.hset(ACTIONS_KEY.format(node_id=node_id), unit_id, action)

    async def take_actions(self, node_id: str) -> dict[str, str]:
        key = ACTIONS_KEY.format(node_id=node_id)
        actions = dict(await self.redis.hgetall(key) or {})
        if actions:
            await self.redis.hdel(key, *actions)
        return {str(unit): str(action) for unit, action in actions.items()}

    async def request_log(self, node_id: str, unit_id: str, request: LogRequest) -> None:
        """Ask the node's agent for the end of ``unit_id``'s log; it answers at its next pass (``log_reply``)."""
        await self.redis.hset(LOG_REQUESTS_KEY.format(node_id=node_id), unit_id, request.model_dump_json())

    async def take_log_requests(self, node_id: str) -> dict[str, LogRequest]:
        key = LOG_REQUESTS_KEY.format(node_id=node_id)
        raw = dict(await self.redis.hgetall(key) or {})
        if raw:
            await self.redis.hdel(key, *raw)
        requests = {}
        for unit_id, body in raw.items():
            try:
                requests[str(unit_id)] = LogRequest.model_validate_json(body)
            except ValidationError as exc:
                logger.warning("Ignoring an unreadable log request for %s: %s", unit_id, exc)
        return requests

    async def answer_log(self, reply: WorkerLog) -> None:
        await self.redis.set(
            LOG_REPLY_KEY.format(request_id=reply.request_id), reply.model_dump_json(), ex=LOG_REPLY_TTL_SECONDS
        )

    async def log_reply(self, request_id: str) -> WorkerLog | None:
        raw = await self.redis.get(LOG_REPLY_KEY.format(request_id=request_id))
        if raw is None:
            return None
        await self.redis.delete(LOG_REPLY_KEY.format(request_id=request_id))
        return WorkerLog.model_validate_json(raw)

    async def ack(self, node_id: str, version: int) -> None:
        await self.redis.set(APPLIED_KEY.format(node_id=node_id), str(version))

    async def applied(self, node_id: str) -> int | None:
        raw = await self.redis.get(APPLIED_KEY.format(node_id=node_id))
        return int(raw) if raw is not None else None

    async def beat(self, heartbeat: AgentHeartbeat) -> None:
        await self.redis.set(
            AGENT_KEY.format(node_id=heartbeat.node_id), heartbeat.model_dump_json(), ex=AGENT_HEARTBEAT_TTL_SECONDS
        )

    async def agents(self) -> list[AgentHeartbeat]:
        """Every agent heard from in the last minute (also of machines not added as nodes yet)."""
        prefix = AGENT_KEY.format(node_id="")
        found = []
        async for key in self.redis.scan_iter(match=f"{prefix}*"):
            beat = await self.agent(str(key)[len(prefix) :])
            if beat is not None:
                found.append(beat)
        return sorted(found, key=lambda beat: beat.node_id)

    async def agent(self, node_id: str) -> AgentHeartbeat | None:
        raw = await self.redis.get(AGENT_KEY.format(node_id=node_id))
        if raw is None:
            return None
        try:
            return AgentHeartbeat.model_validate(json.loads(raw))
        except (ValueError, ValidationError) as exc:
            logger.warning("Ignoring an unreadable agent heartbeat of %s: %s", node_id, exc)
            return None


class PlanPublisher:
    """Every plan change goes through here: stored (validated, version bumped) in ``node_store``, then mirrored to
    Redis for the agent. If Redis is down the change is kept and ``republish`` sends it later."""

    def __init__(self, store: NodeStore, channel: PlanChannel) -> None:
        self.store = store
        self.channel = channel

    async def save_node(self, node: Node, units: list[ComputeUnit] | None = None) -> NodePlan:
        saved, plan_units, version = await self.store.save_node(node, units)
        return await self.channel.publish(saved, plan_units, max(version, 1))

    async def set_units(self, node_id: str, units: list[ComputeUnit]) -> NodePlan:
        node, plan_units, version = await self.store.set_units(node_id, units)
        return await self.channel.publish(node, plan_units, version)

    async def republish(self, node_id: str) -> NodePlan | None:
        found = await self.store.get(node_id)
        if found is None:
            return None
        node, units, version = found
        return await self.channel.publish(node, units, max(version, 1))

    async def remove(self, node_id: str) -> bool:
        removed = await self.store.delete(node_id)
        await self.channel.withdraw(node_id)
        return removed
