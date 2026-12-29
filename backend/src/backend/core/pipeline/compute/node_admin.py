"""What the Compute API does with nodes and their plans (D23 §12.1): views that join each stored plan with what its
agent and workers report, plan changes through the ``PlanPublisher``, unit actions, the runtimes, and starting the
agent of this machine (§6.1).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, cast

from backend.core.pipeline.compute.agent.launchers import KIND, LAUNCHERS, resolve_runtime
from backend.core.pipeline.compute.node_store import NodeNotFoundError, NodeStore, get_node_store
from backend.core.pipeline.compute.nodes import ComputeUnit, GpuInfo, Node, NodeStatus, Runtime
from backend.core.pipeline.compute.plan import AgentHeartbeat, AsyncKeyValue, PlanChannel, PlanPublisher
from backend.core.platform.config import settings
from backend.core.platform.first_party import install_hint, provider
from backend.core.platform.logging_config import mask_url_credentials

logger = logging.getLogger(__name__)

RUNNER_MODULE = "backend.core.pipeline.engine.orchestration.runner"
RUNTIME_LABELS = {
    Runtime.AUTO: "Automatic",
    Runtime.PROCESS: "Processes on the machine",
    Runtime.DOCKER: "Docker containers",
    Runtime.KUBERNETES: "Kubernetes pods",
}


# What a built runtime needs on the node itself (the agent reports a unit it cannot start as failed, with the reason).
RUNTIME_NEEDS = {
    Runtime.AUTO: "kubernetes on a node of a Kubernetes cluster; docker when the plan sets hard limits and Docker is "
    "set up on the node; else process",
    Runtime.DOCKER: "Docker, COMPUTE_WORKER_IMAGE and, for GPUs, the NVIDIA container toolkit on the node",
    Runtime.KUBERNETES: "a cluster the agent can reach (COMPUTE_KUBERNETES_CONTEXT), the Distributed plugin on its machine, "
    "COMPUTE_WORKER_IMAGE, ARTIFACT_STORE=s3 and, for GPUs, the NVIDIA device plugin",
}


class NodesUnavailableError(RuntimeError):
    """Compute nodes need shared workers (ORCHESTRATION_BACKEND=shared_memory) and Redis."""


_channel: PlanChannel | None = None


def get_plan_channel() -> PlanChannel:
    """The API's end of the plan delivery, on the platform's Redis."""
    global _channel
    if _channel is None:
        from redis.asyncio import Redis

        _channel = PlanChannel(cast("AsyncKeyValue", Redis.from_url(settings.REDIS_URL, decode_responses=True)))
    return _channel


def reset_plan_channel() -> None:
    global _channel
    _channel = None


def require_shared_workers() -> None:
    if settings.ORCHESTRATION_BACKEND != "shared_memory":
        raise NodesUnavailableError(
            "Compute nodes run shared workers, but steps run in the API process (set ORCHESTRATION_BACKEND to "
            "shared workers on the Settings screen and restart)"
        )


def runtimes() -> list[dict[str, Any]]:
    out = []
    for runtime in Runtime:
        here = runtime == Runtime.AUTO or runtime.value in LAUNCHERS
        plugin = None if here else provider(KIND, runtime.value)
        reason = install_hint(plugin) if plugin is not None else RUNTIME_NEEDS.get(runtime, "")
        out.append({"id": runtime.value, "label": RUNTIME_LABELS[runtime], "available": here, "reason": reason})
    return out


def public_checks(agent: AgentHeartbeat | None) -> list[dict[str, Any]]:
    """The agent's reachability checks, with any credentials in their messages hidden (D28 §5): the agent writes
    them as it found them, and a Redis error can quote the URL with its password."""
    if agent is None:
        return []
    return [{**check.model_dump(), "detail": mask_url_credentials(check.detail)} for check in agent.checks]


def _status(node: Node, agent: AgentHeartbeat | None, applied: int | None) -> str:
    if node.status == NodeStatus.DRAINING:
        return "draining"
    if agent is not None:
        return "online"
    return "agent_lost" if applied is not None else "waiting_for_agent"


def node_view(
    node: Node,
    units: list[ComputeUnit],
    version: int,
    agent: AgentHeartbeat | None,
    applied: int | None,
    active: dict[str, int] | None = None,
) -> dict[str, Any]:
    reports = {report.unit_id: report for report in (agent.units if agent else [])}
    gpus = node.gpus or [GpuInfo.model_validate(gpu) for gpu in (agent.gpus if agent else [])]
    views = []
    for unit in units:
        report = reports.get(unit.id)
        views.append(
            {
                **unit.model_dump(mode="json", exclude={"node_id"}),
                "state": report.state if report else ("stopped" if unit.desired == "stopped" else "unknown"),
                "pid": report.pid if report else None,
                "restarts": report.restarts if report else 0,
                "last_exit_code": report.last_exit_code if report else None,
                "message": report.message if report else "",
                "active_steps": (active or {}).get(unit.id, 0),
            }
        )
    return {
        **node.model_dump(mode="json", include={"id", "name", "kind", "host", "user", "runtime", "allow_gpu_sharing"}),
        "name": node.name or node.id,
        "runtime_resolved": agent.runtime if agent else resolve_runtime(node.runtime).value,
        "status": _status(node, agent, applied),
        "gpus": [gpu.model_dump() for gpu in gpus],
        "plan_version": version,
        "applied_version": applied,
        "agent_seen_at": agent.last_seen if agent else None,
        "checks": public_checks(agent),
        "checks_at": agent.checked_at if agent else None,
        "units": views,
    }


async def _active_steps(store: Any) -> dict[str, int]:
    """Steps each unit's worker runs now, from the worker heartbeats (empty without a dispatcher store)."""
    if store is None:
        return {}
    active: dict[str, int] = {}
    for beat in await store.list_worker_heartbeats():
        unit = (beat.metadata or {}).get("unit_id")
        if unit:
            active[str(unit)] = beat.active_tasks
    return active


async def node_views(
    nodes: NodeStore | None = None, channel: PlanChannel | None = None, worker_store: Any = None
) -> list[dict[str, Any]]:
    nodes = nodes or get_node_store()
    channel = channel or get_plan_channel()
    active = await _active_steps(worker_store)
    views = []
    for node in await nodes.nodes():
        found = await nodes.get(node.id)
        if found is None:
            continue
        views.append(node_view(*found, await channel.agent(node.id), await channel.applied(node.id), active))
    return views


async def discovered(nodes: NodeStore, channel: PlanChannel) -> list[dict[str, Any]]:
    """Machines whose node agent reports but that are not nodes yet (they joined with the registration command or
    over SSH): the admin adds them to choose their workers; until then each runs one worker with every GPU."""
    known = {node.id for node in await nodes.nodes()}
    return [
        {
            "id": beat.node_id,
            "gpus": beat.gpus,
            "last_seen": beat.last_seen,
            "workers": len(beat.units),
            "checks": public_checks(beat),
            "checks_at": beat.checked_at,
        }
        for beat in await channel.agents()
        if beat.node_id not in known
    ]


async def one_view(node_id: str, publisher: PlanPublisher, worker_store: Any = None) -> dict[str, Any]:
    found = await publisher.store.get(node_id)
    if found is None:
        raise NodeNotFoundError(f"No compute node {node_id!r}")
    channel = publisher.channel
    active = await _active_steps(worker_store)
    return node_view(*found, await channel.agent(node_id), await channel.applied(node_id), active)


def publisher(nodes: NodeStore | None = None, channel: PlanChannel | None = None) -> PlanPublisher:
    return PlanPublisher(nodes or get_node_store(), channel or get_plan_channel())


async def update_node(publisher: PlanPublisher, node_id: str, changes: dict[str, Any]) -> None:
    found = await publisher.store.get(node_id)
    if found is None:
        raise NodeNotFoundError(f"No compute node {node_id!r}")
    node = found[0].model_copy(update={k: v for k, v in changes.items() if v is not None})
    node = Node.model_validate(node.model_dump())
    await publisher.save_node(node)


async def unit_action(publisher: PlanPublisher, node_id: str, name: str, action: str) -> None:
    """``drain`` and ``start`` change the unit's desired state in the plan; ``restart`` and ``stop_now`` go to the
    agent. Raises NodeNotFoundError for an unknown node or unit."""
    found = await publisher.store.get(node_id)
    if found is None:
        raise NodeNotFoundError(f"No compute node {node_id!r}")
    _, units, _ = found
    unit = next((u for u in units if u.name == name), None)
    if unit is None:
        raise NodeNotFoundError(f"Node {node_id!r} has no unit {name!r}")
    if action in ("drain", "start"):
        desired = "stopped" if action == "drain" else "running"
        await publisher.set_units(
            node_id, [u.model_copy(update={"desired": desired}) if u.name == name else u for u in units]
        )
        return
    await publisher.channel.request_action(node_id, unit.id, action)


def start_local_agent(node_id: str, log_dir: Path | None = None) -> int:
    """Start this machine's node agent in its own session (§6.1), detached from the API, so restarting the API does
    not stop it. Returns its pid; an agent already running for the node is reused (``runner --detach`` refuses a
    second copy and the error is turned into the running pid)."""
    from backend.core.pipeline.engine.orchestration.runner import DetachError, _running_pid, detach

    log_dir = log_dir or Path(settings.LOG_PATH)
    name = f"node-agent-{node_id}"
    running = _running_pid(log_dir / f"{name}.pid")
    if running is not None:
        return running
    command = [sys.executable, "-m", RUNNER_MODULE, "node-agent", "--node-id", node_id]
    try:
        pid, _ = detach(command, name, log_dir)
    except DetachError as exc:
        raise NodesUnavailableError(f"The node agent of this machine did not start: {exc}") from exc
    return pid
