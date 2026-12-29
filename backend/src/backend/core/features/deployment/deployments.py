"""Deployments as the Deployments screen sees them: deployment steps of the project joined with their containers.

A deployment is a completed (or running, or failed) deployment step; its id is the step's job id, which is also the
label on its containers (``core/engines/ml/serving/deploy.py``). Status and replica readiness come from the containers Docker
reports (a rollout's candidate containers are not replicas); the endpoint, model and options from the step. Traffic
comes from the monitoring buckets and the active rollout from the rollout store, through the callables the service is
given (``core/features/monitoring``, ``core/features/rollouts``; they depend on this module, not the other way round).
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import threading
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from backend.core.engines.ml.serving.cloud.base import CloudConfigError, EndpointStatus
from backend.core.engines.ml.serving.cloud.registry import is_cloud_target, target_labels
from backend.core.engines.ml.serving.config import EDITABLE_POLICY_FIELDS, DeploymentConfig
from backend.core.engines.ml.serving.deploy import DeploymentError, usage
from backend.core.engines.ml.serving.logs import DEFAULT_TAIL, HEARTBEAT_SECONDS, CloudLogFollower
from backend.core.features.deployment.cloud_endpoints import CloudEndpoints
from backend.core.features.deployment.deployer import deployment_root, get_deployer, legacy_deployment_root
from backend.core.features.deployment.model_http import ModelAnswer, ModelServerUnreachableError, request_url
from backend.core.features.registry.model_files import DEPLOYMENT_STEP, describe_model, model_uri_of
from backend.core.features.registry.store import RegistryNotFoundError, RegistryStore
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.tenancy.projects import project_of

logger = logging.getLogger(__name__)

LATEST = "latest"
HEALTH_PATH = "/health"
HTTP_OK = 200
HEALTH_TIMEOUT_SECONDS = 3.0
PREDICT_TIMEOUT_SECONDS = 60.0
MAX_TRY_BODY_BYTES = 16 * 1024 * 1024
# Routes 'Try it' may call on a model server (core/engines/ml/serving/deploy.py); anything else is refused.
TRY_ROUTES = ("/predict", "/generate", "/fill-mask", "/caption", "/v1/completions", "/v1/chat/completions", "/info", "/health")
GET_ROUTES = ("/info", "/health")
DEPLOYMENT_SCAN_LIMIT = 500
LOG_PAGE = 500  # startup log lines read per query
STARTUP_POLL_SECONDS = 1.0  # how often the startup log is read again while the deployment step runs
CLOUD_LOG_POLL_SECONDS = 10.0  # how often a cloud endpoint's log is read again (each read is a provider API call)
STARTING_STATUSES = frozenset({"pending", "queued", "running", "retrying"})
_END = object()
CANDIDATE_ROLE = "candidate"  # containers of a rollout's candidate (core/engines/ml/serving/candidates.py)
ROUTING_TOKEN_SUFFIX = "routing_token"
API_KEY_SUFFIX = "api_key"
TARGET_LABELS = {
    "docker": ("Docker", "Docker on this machine"),
    "kubernetes": ("Kubernetes manifest", "Kubernetes"),
}
# What a cloud endpoint's state means on the Deployments screen.
CLOUD_STATUS = {
    EndpointStatus.READY: "healthy",
    EndpointStatus.CREATING: "starting",
    EndpointStatus.UPDATING: "starting",
    EndpointStatus.FAILED: "failed",
    EndpointStatus.DELETING: "stopped",
    EndpointStatus.MISSING: "stopped",
    EndpointStatus.UNKNOWN: "unknown",
}


# The last 'Try it' answer per deployment, so the pane is not empty when the screen is opened again (this process).
_LAST_TRY: dict[str, dict[str, Any]] = {}


class DeploymentNotFoundError(LookupError):
    """No deployment with that id in the project."""


class DeploymentRequestError(ValueError):
    """A request the deployment cannot serve, explained."""


def _target(step: dict[str, Any]) -> str:
    value = str((step.get("settings") or {}).get("deployment_target") or "").lower()
    if value == "kubernetes" or is_cloud_target(value):
        return value
    return "docker"


def _labels(target: str) -> tuple[str, str]:
    """(short label, label) of a deployment's target."""
    return TARGET_LABELS.get(target) or target_labels(target)


def _policy_settings(settings: dict[str, Any]) -> dict[str, Any]:
    return {name: settings[name] for name in EDITABLE_POLICY_FIELDS if name in settings}


def policy_view(config: DeploymentConfig) -> dict[str, Any]:
    """The serving settings a running deployment can change (``EDITABLE_POLICY_FIELDS``), as they are now."""
    return {name: getattr(config, name) for name in EDITABLE_POLICY_FIELDS}


def is_kubernetes(step: dict[str, Any]) -> bool:
    """Whether the deployment step targets Kubernetes (otherwise Docker)."""
    return _target(step) == "kubernetes"


def is_applied(step: dict[str, Any]) -> bool:
    """Whether a completed Kubernetes deployment step applied its manifests (rather than only writing them)."""
    return step.get("status") == "completed" and "applied to" in str(step.get("summary") or "")


def _parse(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _status(step: dict[str, Any], containers: list[dict[str, Any]] | None, desired: int) -> tuple[str, int]:
    """(status, replicas ready) from the step state and its containers (None: Docker could not be asked)."""
    state = step.get("status")
    if state in ("pending", "running", "retrying"):
        return "starting", 0
    if state != "completed":
        return "failed", 0
    if _target(step) == "kubernetes":
        # The API does not query the cluster: an applied manifest's readiness is unknown, an unapplied one never ran.
        applied = "applied to" in str(step.get("summary") or "")
        return ("unknown" if applied else "stopped"), 0
    if is_cloud_target(_target(step)):
        return "unknown", 0  # the list does not call the provider for every row; the detail does
    if containers is None:
        return "unknown", 0
    ready = sum(1 for c in containers if c.get("status") == "running" and c.get("role") != CANDIDATE_ROLE)
    if ready == 0:
        return "stopped", 0
    return ("healthy" if ready >= desired else "degraded"), ready


TrafficLookup = Callable[[str], Awaitable[dict[str, Any] | None]]
RolloutLookup = Callable[[str], Awaitable[str | None]]
CompletedRolloutLookup = Callable[[str], Awaitable[dict[str, Any] | None]]
EndRollout = Callable[[str], Awaitable[None]]


class Deployments:
    """The project's deployments, their health, restart and the 'Try it' proxy.

    ``traffic`` (deployment id -> last 24 hours' traffic or None), ``active_rollout`` (deployment id -> rollout id
    or None), ``completed_rollout`` (deployment id -> its newest completed rollout or None) and ``end_rollout``
    (deployment id -> ends its active rollout) are given by the dependency layer, so this module does not import the
    subsystems built on it."""

    def __init__(
        self,
        run_store: RunStore,
        registry: RegistryStore,
        traffic: TrafficLookup | None = None,
        active_rollout: RolloutLookup | None = None,
        cloud: CloudEndpoints | None = None,
        completed_rollout: CompletedRolloutLookup | None = None,
        end_rollout: EndRollout | None = None,
    ) -> None:
        self.run_store = run_store
        self.registry = registry
        self.traffic = traffic
        self.active_rollout = active_rollout
        self.cloud = cloud or CloudEndpoints()
        self.completed_rollout = completed_rollout
        self.end_rollout = end_rollout

    async def _steps(self, project_id: str | None) -> list[dict[str, Any]]:
        steps = await self.run_store.steps(
            [DEPLOYMENT_STEP], project_id, limit=DEPLOYMENT_SCAN_LIMIT, include_removed=False
        )
        steps = [s for s in steps if s.get("job_id")]
        changed = await self.run_store.deployment_policies([str(s["job_id"]) for s in steps])
        for step in steps:  # serving settings changed since the deployment was made (ISS-0552)
            policy = changed.get(str(step["job_id"]))
            if policy:
                step["settings"] = {**(step.get("settings") or {}), **policy}
                step["policy_changed"] = True
        return steps

    async def update_policy(self, project_id: str, deployment_id: str, changes: dict[str, Any], user: str) -> dict[str, Any]:
        """Keep ``changes`` (limits, CORS, stored inputs) as the deployment's serving settings; returns its policy now.
        The replicas get it from ``push_policy``. DeploymentRequestError for a cloud endpoint or a value out of range."""
        step = await self._step(project_id, deployment_id)
        if is_cloud_target(_target(step)):
            raise DeploymentRequestError("A cloud endpoint's limits are set by the provider; change them there")
        unknown = sorted(set(changes) - set(EDITABLE_POLICY_FIELDS))
        if unknown:
            raise DeploymentRequestError(f"Not a serving setting that can change: {', '.join(unknown)}")
        settings = {**(step.get("settings") or {}), **changes}
        try:
            config = DeploymentConfig.model_validate({k: settings[k] for k in EDITABLE_POLICY_FIELDS if k in settings})
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            raise DeploymentRequestError(f"Invalid serving settings: {problems}") from exc
        job_id = str(step["job_id"])
        kept = (await self.run_store.deployment_policies([job_id])).get(job_id, {})
        kept.update({name: getattr(config, name) for name in changes})
        await self.run_store.set_deployment_policy(job_id, project_id, kept, user)
        return policy_view(config)

    async def steps(self, project_id: str | None = None) -> list[dict[str, Any]]:
        """Deployment steps with a job id, newest first; ``None`` = of every project (the metrics collector)."""
        return await self._steps(project_id)

    async def step(self, project_id: str, deployment_id: str) -> dict[str, Any]:
        """The deployment step of ``deployment_id`` ('latest' = the newest) in the project, or DeploymentNotFoundError."""
        return await self._step(project_id, deployment_id)

    async def served_version(self, project_id: str, step: dict[str, Any]) -> tuple[str | None, int | None]:
        """(registered model name, version) of the model the deployment step serves, or (None, None)."""
        model_uri = model_uri_of(step)
        versions = await self.registry.versions_by_uri(project_id, model_uri) if model_uri else []
        return (versions[0]["model_name"], versions[0]["version"]) if versions else (None, None)

    async def current_version(self, project_id: str, step: dict[str, Any]) -> tuple[str | None, int | None, str | None]:
        """(model name, version, model uri) the deployment serves now: the candidate of its newest completed rollout
        (the step's own model is what its replicas were built from), else what ``served_version`` finds (ISS-0263)."""
        done = await self.completed_rollout(str(step["job_id"])) if self.completed_rollout else None
        if done is not None:
            try:
                row = await self.registry.get_version(project_id, done["model_name"], done["candidate_version"])
                return done["model_name"], int(done["candidate_version"]), row["model_uri"]
            except RegistryNotFoundError as exc:  # the version was deleted from the registry since
                logger.info("Completed rollout of %s names a missing version: %s", step["job_id"], exc)
        name, version = await self.served_version(project_id, step)
        return name, version, model_uri_of(step)

    async def containers(self) -> dict[str, list[dict[str, Any]]] | None:
        """Model containers by deployment id (replicas and candidates); None when Docker cannot be asked."""
        return await self._containers()

    async def _containers(self) -> dict[str, list[dict[str, Any]]] | None:
        try:
            listed = await asyncio.to_thread(get_deployer().list_deployments)
        except DeploymentError as exc:
            logger.warning("Could not list model containers: %s", exc)
            return None
        by_id: dict[str, list[dict[str, Any]]] = {}
        for container in listed:
            by_id.setdefault(str(container.get("deployment_id")), []).append(container)
        return by_id

    async def _summary(
        self, project_id: str, step: dict[str, Any], containers: dict[str, list[dict[str, Any]]] | None
    ) -> dict[str, Any]:
        deployment_id = str(step["job_id"])
        desired = int((step.get("settings") or {}).get("replicas") or 1)
        mine = containers.get(deployment_id, []) if containers is not None else None
        status, ready = _status(step, mine, desired)
        model_name, model_version, model_uri = await self.current_version(project_id, step)
        started = [_parse(c.get("started_at")) for c in mine or [] if c.get("status") == "running"]
        started_at = min((s for s in started if s), default=None) or _parse(step.get("ended_at"))
        running = status in ("healthy", "degraded")
        target = _target(step)
        return {
            "deployment_id": deployment_id,
            "model_name": model_name,
            "model_version": model_version,
            "model_uri": model_uri,
            "error": step.get("error") if status == "failed" else None,
            "target": target,
            "target_short_label": _labels(target)[0],
            "status": status,
            "replicas_ready": ready,
            "replicas_desired": desired,
            "endpoint": (step.get("outputs") or {}).get("endpoint"),
            "started_at": started_at if running else None,
            "uptime_seconds": int((datetime.now(UTC) - started_at).total_seconds()) if running and started_at else None,
            "active_rollout_id": await self.active_rollout(deployment_id) if self.active_rollout else None,
            "execution_id": step.get("execution_id"),
            "node_id": step.get("node_id"),
        }

    async def list_deployments(self, project_id: str) -> list[dict[str, Any]]:
        """The project's deployments, newest first (one per deployment step)."""
        containers = await self._containers()
        return [await self._summary(project_id, step, containers) for step in await self._steps(project_id)]

    async def _step(self, project_id: str, deployment_id: str) -> dict[str, Any]:
        steps = await self._steps(project_id)
        if deployment_id == LATEST:
            if steps:
                return steps[0]
        else:
            for step in steps:
                if str(step["job_id"]) == deployment_id:
                    return step
        raise DeploymentNotFoundError(f"Deployment {deployment_id} not found")

    async def summary(self, project_id: str, deployment_id: str) -> dict[str, Any]:
        step = await self._step(project_id, deployment_id)
        return await self._summary(project_id, step, await self._containers())

    async def detail(self, project_id: str, deployment_id: str) -> dict[str, Any]:
        step = await self._step(project_id, deployment_id)
        containers = await self._containers()
        summary = await self.detail_summary(project_id, step, containers)
        settings = step.get("settings") or {}
        model_uri = summary["model_uri"]
        facts = await asyncio.to_thread(describe_model, model_uri) if model_uri else {}
        endpoint = summary["endpoint"]
        with_key = bool(settings.get("require_api_key"))
        snippets = (
            await asyncio.to_thread(usage, endpoint, model_uri, with_key) if endpoint and facts.get("exists") else {}
        )
        routes = [r.strip() for r in str((step.get("outputs") or {}).get("routes") or "").split(",") if r.strip()]
        if is_cloud_target(summary["target"]) and summary["status"] != "starting":
            health = await self._cloud_health(project_id, step, summary)
        else:
            health = await self._health(step, containers, summary) if summary["status"] != "starting" else None
        target = summary["target"]
        return {
            "summary": summary,
            "target_label": _labels(target)[1],
            "runtime_label": facts.get("optimization"),
            "routes": routes,
            "api_key_required": with_key,
            "policy": None if is_cloud_target(target) else policy_view(DeploymentConfig.model_validate(_policy_settings(settings))),
            "health": health
            or {"status": "unknown", "checked_at": datetime.now(UTC), "response_ms": None, "path": HEALTH_PATH},
            "traffic_24h": await self.traffic(summary["deployment_id"]) if self.traffic else None,
            "usage": snippets,
            "input_kind": facts.get("input_kind") if facts.get("input_kind") in ("image_folder", "tabular", "image_text") else "text",
            "candidate_version": await self._candidate(project_id, summary),
            "last_try": _LAST_TRY.get(summary["deployment_id"]),
        }

    async def _candidate(self, project_id: str, summary: dict[str, Any]) -> int | None:
        name, version = summary["model_name"], summary["model_version"]
        if name is None or version is None:
            return None
        model = await self.registry.get_model(project_id, name)
        newer = [v["version"] for v in model["versions"] if v["version"] > version and v["stage"] != "archived"]
        return max(newer) if newer else None

    async def log_events(
        self,
        project_id: str,
        deployment_id: str,
        replica: str | None = None,
        tail: int = DEFAULT_TAIL,
        follow: bool = True,
        stop: threading.Event | None = None,
    ) -> AsyncGenerator[tuple[str, dict[str, Any]] | None, None]:
        """What the deployment's Live logs panel shows (D26 §4), as ``(event, data)``; ``None`` is a heartbeat.

        First ``phase`` ``startup`` and the deployment step's run log (``line`` events, ``source`` ``startup``),
        followed while the step still runs; then ``phase`` ``live`` and the model servers' output (``source``
        ``container``), followed until ``stop`` is set. A target whose servers' output cannot be read here (a cloud
        endpoint, Kubernetes manifests not applied) ends with a ``notice``."""
        stop = stop or threading.Event()
        step = await self._step(project_id, deployment_id)
        yield "phase", {"phase": "startup", "status": step.get("status")}
        last: int | None = None
        quiet = 0.0
        finished = False  # the step left the starting statuses: one more read takes the lines it wrote last
        while not stop.is_set():
            page = await self.run_store.log_entries(
                str(step["execution_id"]), str(step["node_id"]), after=last, limit=LOG_PAGE
            )
            for entry in page["items"]:
                last = entry["line"]
                yield "line", {
                    "source": "startup", "replica": None, "at": entry["timestamp"], "level": entry["level"],
                    "text": entry["message"],
                }
            if page["has_more_after"]:
                continue
            if finished or not follow:
                break
            step = await self._step(project_id, deployment_id)
            if step.get("status") not in STARTING_STATUSES:
                finished = True
                continue
            await asyncio.sleep(STARTUP_POLL_SECONDS)
            quiet += STARTUP_POLL_SECONDS
            if quiet >= HEARTBEAT_SECONDS:
                quiet = 0.0
                yield None
        if stop.is_set():
            return
        target = _target(step)
        settings = step.get("settings") or {}
        if is_cloud_target(target):
            async for event in self._cloud_log_events(project_id, step, replica, tail, follow, stop):
                yield event
            return
        if target == "kubernetes" and not settings.get("k8s_apply"):
            yield "notice", {"text": "The Kubernetes manifests were written, not applied: there are no pods to read"}
            return
        kubernetes = (
            {"namespace": str(settings.get("k8s_namespace") or "default"),
             "kube_context": str(settings.get("kube_context") or "")}
            if target == "kubernetes" else None
        )
        yield "phase", {"phase": "live", "status": step.get("status")}
        try:
            lines = await asyncio.to_thread(
                get_deployer().logs, str(step["job_id"]), kubernetes, replica, tail, follow, stop
            )
            while not stop.is_set():
                entry = await asyncio.to_thread(next, lines, _END)
                if entry is _END:
                    break
                yield ("line", {"source": "container", "level": None, **entry}) if entry else None
        except DeploymentError as exc:
            yield "notice", {"text": f"The model server's output could not be read: {exc}"}
        finally:
            stop.set()

    async def _cloud_log_events(
        self,
        project_id: str,
        step: dict[str, Any],
        replica: str | None,
        tail: int,
        follow: bool,
        stop: threading.Event,
    ) -> AsyncGenerator[tuple[str, dict[str, Any]] | None, None]:
        """A cloud endpoint's server output, polled from the provider every ``CLOUD_LOG_POLL_SECONDS`` (ISS-0547)."""
        label = _labels(_target(step))[1]
        try:
            read = await self.cloud.log_reader(project_id, step)
        except (DeploymentError, CloudConfigError) as exc:
            yield "notice", {"text": f"The model server's output could not be read: {exc}"}
            return
        if read is None:
            yield "notice", {"text": f"The model server's output is not available here for {label}: "
                             "see the provider's console"}
            return
        yield "phase", {"phase": "live", "status": step.get("status")}
        follower = CloudLogFollower()
        quiet = 0.0
        while not stop.is_set():
            try:
                lines = follower.take(await read(follower.since, tail))
            except (DeploymentError, CloudConfigError) as exc:
                yield "notice", {"text": f"The model server's output could not be read: {exc}"}
                return
            for entry in lines:
                if replica is None or entry.get("replica") == replica:
                    yield "line", {"source": "container", "level": None, **entry}
            if not follow:
                return
            deadline = time.monotonic() + CLOUD_LOG_POLL_SECONDS
            while not stop.is_set() and time.monotonic() < deadline:  # wakes each second to notice a stop
                await asyncio.sleep(min(1.0, CLOUD_LOG_POLL_SECONDS))
            quiet = 0.0 if lines else quiet + CLOUD_LOG_POLL_SECONDS
            if quiet >= HEARTBEAT_SECONDS:
                quiet = 0.0
                yield None

    async def kubernetes_pods(self, step: dict[str, Any]) -> list[dict[str, Any]] | None:
        """The pods of an applied Kubernetes deployment (``kubernetes.list_pods``); None when they cannot be listed."""
        settings = step.get("settings") or {}
        try:
            return await asyncio.to_thread(
                get_deployer().kubernetes_pods,
                str(step["job_id"]),
                str(settings.get("k8s_namespace") or "default"),
                str(settings.get("kube_context") or ""),
            )
        except DeploymentError as exc:
            logger.warning("Could not list the pods of deployment %s: %s", step.get("job_id"), exc)
            return None

    async def replicas(
        self, step: dict[str, Any], containers: dict[str, list[dict[str, Any]]] | None = None
    ) -> list[dict[str, Any]] | None:
        """The running replicas (not rollout candidates) of a deployment: its Docker containers or Kubernetes pods.

        ``containers`` is a listing already made (Docker); None when they cannot be listed."""
        if _target(step) == "kubernetes":
            mine = await self.kubernetes_pods(step)
        else:
            listed = containers if containers is not None else await self._containers()
            mine = listed.get(str(step["job_id"]), []) if listed is not None else None
        if mine is None:
            return None
        return [c for c in mine if c.get("status") == "running" and c.get("role") != CANDIDATE_ROLE]

    async def _call_first_replica(
        self,
        step: dict[str, Any],
        containers: dict[str, list[dict[str, Any]]] | None,
        method: str,
        path: str,
        body: bytes | None,
        headers: dict[str, str],
        timeout: float,
    ) -> ModelAnswer:
        """Call the first running Docker replica through the deployer (directly or via the deploy runner); without
        one, the step's endpoint directly (a Kubernetes Service, or Docker that cannot be listed)."""
        mine = await self.replicas(step, containers) if _target(step) == "docker" and containers is not None else None
        if mine:
            return await asyncio.to_thread(get_deployer().call_model, mine[0], method, path, body, headers, timeout)
        endpoint = (step.get("outputs") or {}).get("endpoint")
        if not endpoint:
            raise ModelServerUnreachableError("The deployment has no endpoint to call")
        return await asyncio.to_thread(request_url, str(endpoint), method, path, body, headers, timeout)

    async def _health(
        self, step: dict[str, Any], containers: dict[str, list[dict[str, Any]]] | None, summary: dict[str, Any]
    ) -> dict[str, Any] | None:
        if summary["target"] != "docker" or summary["status"] in ("stopped", "failed", "unknown"):
            return None
        if not (step.get("outputs") or {}).get("endpoint") and not await self.replicas(step, containers):
            return None  # nothing to probe: the health stays unknown
        checked = datetime.now(UTC)
        try:
            answer = await self._call_first_replica(step, containers, "GET", HEALTH_PATH, None, {}, HEALTH_TIMEOUT_SECONDS)
            ok, elapsed = answer.status_code == HTTP_OK, answer.elapsed_ms
        except ModelServerUnreachableError as exc:
            logger.info("Health check of deployment %s failed: %s", step.get("job_id"), exc)
            ok, elapsed = False, round((datetime.now(UTC) - checked).total_seconds() * 1000, 1)
        return {
            "status": "ok" if ok else "failing",
            "checked_at": checked,
            "age_ms": 0,
            "response_ms": elapsed,
            "path": HEALTH_PATH,
        }

    async def _cloud_health(
        self, project_id: str, step: dict[str, Any], summary: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Ask the provider about the endpoint; sets the summary's status (None when it cannot be asked)."""
        if step.get("status") != "completed":
            return None
        started = time.perf_counter()
        checked = datetime.now(UTC)
        try:
            state = await self.cloud.status(project_id, step)
        except (DeploymentError, CloudConfigError) as exc:
            logger.warning("Could not read cloud endpoint of deployment %s: %s", step["job_id"], exc)
            return None
        summary["status"] = CLOUD_STATUS[state.status]
        summary["replicas_ready"] = summary["replicas_desired"] if state.status == EndpointStatus.READY else 0
        return {
            "status": "ok" if state.status == EndpointStatus.READY else "failing",
            "checked_at": checked,
            "age_ms": 0,
            "response_ms": round((time.perf_counter() - started) * 1000, 1),
            "path": f"{summary['target']} endpoint status",
        }

    async def delete(self, project_id: str, deployment_id: str, remove_image: bool = False) -> dict[str, Any]:
        """Remove a deployment (ISS-0262): end its active rollout, delete its cloud endpoint or stop and remove its
        Docker containers (and, when asked, its model images), then drop it from the list. A failed deployment is
        dismissed the same way; one still starting is refused. Removing a removed deployment answers the same."""
        try:
            step = await self._step(project_id, deployment_id)
        except DeploymentNotFoundError:
            gone = await self._removed_step(project_id, deployment_id)
            if gone is None:
                raise
            return self._removal(gone, [])
        target = _target(step)
        if step.get("status") in ("pending", "running", "retrying"):
            raise DeploymentRequestError("The deployment is still starting; stop its run first, then remove it")
        job_id = str(step["job_id"])
        if self.end_rollout is not None:
            await self.end_rollout(job_id)
        removed: list[str] = []
        cloud_answer: dict[str, Any] = {}
        failed = step.get("status") != "completed"
        if is_cloud_target(target):
            if not failed:
                cloud_answer = await self.cloud.delete(project_id, step)
        elif target == "kubernetes":
            if not failed:
                raise DeploymentRequestError("Delete a Kubernetes deployment with kubectl delete -f <its manifest>")
        else:
            try:
                result: dict[str, Any] = await asyncio.to_thread(get_deployer().remove, job_id, remove_image)
                removed = result.get("removed_containers") or []
            except DeploymentError as exc:
                if not failed:
                    raise
                logger.warning("Dismissing failed deployment %s without Docker: %s", job_id, exc)
        await self.run_store.mark_job_removed(job_id, project_id, DEPLOYMENT_STEP)
        _LAST_TRY.pop(job_id, None)
        return cloud_answer or self._removal(step, removed)

    async def _removed_step(self, project_id: str, deployment_id: str) -> dict[str, Any] | None:
        """The step of an already removed deployment of the project, or None."""
        steps = await self.run_store.steps([DEPLOYMENT_STEP], project_id, job_id=deployment_id)
        return steps[0] if steps and await self.run_store.is_job_removed(deployment_id) else None

    @staticmethod
    def _removal(step: dict[str, Any], removed: list[str]) -> dict[str, Any]:
        return {
            "deployment_id": str(step["job_id"]),
            "target": _target(step),
            "deleted": True,
            "removed_containers": removed,
        }

    async def restart(self, project_id: str, deployment_id: str) -> dict[str, Any]:
        """Restart every container of a Docker deployment; returns the summary after the restart."""
        step = await self._step(project_id, deployment_id)
        if _target(step) != "docker" or step.get("status") != "completed":
            raise DeploymentRequestError("Only a running Docker deployment can be restarted")
        restarted = await asyncio.to_thread(get_deployer().restart, str(step["job_id"]))
        if not restarted.get("restarted_containers"):
            raise DeploymentRequestError("The deployment has no containers to restart; deploy it again")
        logger.info("Restarted deployment %s: %s", step["job_id"], restarted["restarted_containers"])
        return await self._summary(project_id, step, await self._containers())

    async def stop(self, project_id: str, deployment_id: str) -> dict[str, Any]:
        """Stop the containers of a Docker deployment and keep them, their image and the keys (D26 §5.6); a Kubernetes
        deployment is scaled to 0 replicas (ISS-0551)."""
        step = await self._step(project_id, deployment_id)
        self._check_stoppable(step)
        if self.active_rollout and await self.active_rollout(str(step["job_id"])):
            raise DeploymentRequestError("End the rollout before stopping the deployment")
        if is_kubernetes(step):
            await self._scale(step, 0)
            logger.info("Scaled Kubernetes deployment %s to 0 replicas", step["job_id"])
            return await self.detail_summary(project_id, step)
        stopped = await asyncio.to_thread(get_deployer().stop, str(step["job_id"]))
        if not stopped.get("stopped_containers"):
            raise DeploymentRequestError("The deployment has no containers to stop")
        logger.info("Stopped deployment %s: %s", step["job_id"], stopped["stopped_containers"])
        return await self._summary(project_id, step, await self._containers())

    async def start(self, project_id: str, deployment_id: str) -> dict[str, Any]:
        """Start a stopped Docker deployment again and wait until it is healthy; a Kubernetes deployment is scaled back
        to its replicas and waited for until its rollout is ready."""
        step = await self._step(project_id, deployment_id)
        self._check_stoppable(step)
        if is_kubernetes(step):
            desired = int((step.get("settings") or {}).get("replicas") or 1)
            await self._scale(step, desired, wait=True)
            logger.info("Scaled Kubernetes deployment %s to %d replicas", step["job_id"], desired)
            return await self.detail_summary(project_id, step)
        started = await asyncio.to_thread(get_deployer().start, str(step["job_id"]))
        if not started.get("started_containers"):
            raise DeploymentRequestError("The deployment has no containers to start; deploy it again")
        logger.info("Started deployment %s: %s", step["job_id"], started["started_containers"])
        return await self._summary(project_id, step, await self._containers())

    @staticmethod
    def _check_stoppable(step: dict[str, Any]) -> None:
        if step.get("status") != "completed" or not (_target(step) == "docker" or is_applied(step)):
            raise DeploymentRequestError(
                "Stop and Start are offered for deployments running in Docker or applied to a Kubernetes cluster"
            )

    async def _scale(self, step: dict[str, Any], replicas: int, wait: bool = False) -> None:
        settings = step.get("settings") or {}
        await asyncio.to_thread(
            get_deployer().kubernetes_scale,
            str(step["job_id"]),
            str(settings.get("k8s_namespace") or "default"),
            replicas,
            str(settings.get("kube_context") or ""),
            wait,
        )

    async def detail_summary(
        self, project_id: str, step: dict[str, Any], containers: dict[str, list[dict[str, Any]]] | None = None
    ) -> dict[str, Any]:
        """The summary with a Kubernetes deployment's status read from its pods (the list does not ask the cluster);
        ``containers``: a Docker listing already made."""
        summary = await self._summary(project_id, step, containers if containers is not None else await self._containers())
        if is_kubernetes(step) and is_applied(step):
            pods = await self.kubernetes_pods(step)
            if pods is not None:
                ready = sum(1 for p in pods if p.get("status") == "running" and p.get("role") != CANDIDATE_ROLE)
                desired = summary["replicas_desired"]
                summary["replicas_ready"] = ready
                summary["status"] = "stopped" if ready == 0 else "healthy" if ready >= desired else "degraded"
        return summary

    async def try_request(
        self, project_id: str, deployment_id: str, route: str | None, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Send one request to the model server with the deployment's API key (the browser never holds it)."""
        step = await self._step(project_id, deployment_id)
        if is_cloud_target(_target(step)):
            if step.get("status") != "completed":
                raise DeploymentRequestError("The deployment has no endpoint to call")
            try:
                answer = await self.cloud.invoke(project_id, step, route, body)
            except CloudConfigError as exc:
                raise DeploymentRequestError(str(exc)) from exc
            _LAST_TRY[str(step["job_id"])] = answer
            return answer
        containers = await self._containers()
        if step.get("status") != "completed":
            raise DeploymentRequestError("The deployment has no endpoint to call")
        facts = await asyncio.to_thread(describe_model, model_uri_of(step))
        path = route or {"graph": "/predict", "vlm": "/caption"}.get(str(facts.get("kind")), "/generate")
        if path not in TRY_ROUTES:
            raise DeploymentRequestError(f"Route {path} is not a model server route ({', '.join(TRY_ROUTES)})")
        payload = json.dumps(body).encode()
        if len(payload) > MAX_TRY_BODY_BYTES:
            raise DeploymentRequestError(f"The request body is over {MAX_TRY_BODY_BYTES // 2**20} MB")
        key = _api_key(step) if (step.get("settings") or {}).get("require_api_key") else ""
        headers = {"Content-Type": "application/json", **({"X-API-Key": key} if key else {})}
        get = path in GET_ROUTES
        try:
            reply = await self._call_first_replica(
                step, containers, "GET" if get else "POST", path, None if get else payload, headers,
                PREDICT_TIMEOUT_SECONDS,
            )
        except ModelServerUnreachableError as exc:
            raise DeploymentRequestError(f"The model server did not answer: {exc}") from exc
        answer = _try_answer(reply)
        _LAST_TRY[str(step["job_id"])] = answer
        return answer

    async def reissue_routing_token(self, project_id: str, deployment_id: str) -> dict[str, Any]:
        """Upgrade an older Docker deployment for rollouts in place (ISS-0165): write a new routing token, rebuild its
        image with the current model server and recreate its replicas on the same ports with the token. Also rotates
        the token of a newer deployment. Returns the summary afterwards."""
        step = await self._step(project_id, deployment_id)
        if _target(step) != "docker" or step.get("status") != "completed":
            raise DeploymentRequestError(
                "Only a running Docker deployment can be upgraded in place; run a Kubernetes deployment's step again"
            )
        model_uri = model_uri_of(step)
        if not model_uri:
            raise DeploymentRequestError("The deployment step does not name its model; deploy it again")
        dep_id = str(step["job_id"])
        context_root = deployment_root(project_of(step))
        api_key = api_key_for(step)
        token, _ = new_secret_file(context_root, dep_id, ROUTING_TOKEN_SUFFIX)
        result = await asyncio.to_thread(
            get_deployer().upgrade,
            model_uri,
            dep_id,
            context_root,
            lambda p, m: logger.info("Upgrading deployment %s: %s", dep_id, m),
            lambda: False,
            routing_token=token,
            api_key=api_key,
        )
        logger.info("Upgraded deployment %s for rollouts: %s", dep_id, result.get("upgraded_containers"))
        return await self._summary(project_id, step, await self._containers())


def secret_file(step: dict[str, Any], suffix: str) -> str | None:
    """A token the deployment step wrote for its containers (``deployment_handler._new_secret_file``), or None. It is
    in the folder of the step's project, or in the flat folder for a deployment made before project folders."""
    name = f"{step['job_id']}.{suffix}"
    for root in (deployment_root(project_of(step)), legacy_deployment_root()):
        try:
            return (root / name).read_text(encoding="utf-8").strip() or None
        except FileNotFoundError:
            continue
        except OSError:
            logger.warning("Cannot read a token file of deployment %s", step["job_id"], exc_info=True)
            return None
    return None


def _api_key(step: dict[str, Any]) -> str:
    """The key the deployment step wrote for its containers (``deployment_handler._new_api_key``)."""
    key = secret_file(step, API_KEY_SUFFIX)
    if key is None:
        raise DeploymentRequestError("The deployment needs an API key and its key file is missing")
    return key


def api_key_for(step: dict[str, Any]) -> str:
    """The API key to send to the step's containers ('' when the deployment needs none)."""
    if not (step.get("settings") or {}).get("require_api_key"):
        return ""
    return _api_key(step)


def new_secret_file(context_root: Path, deployment_id: str, suffix: str) -> tuple[str, Path]:
    """A random token written to ``<deployment id>.<suffix>``, readable only by the owner (never into run logs)."""
    context_root.mkdir(parents=True, exist_ok=True)
    key = secrets.token_urlsafe(32)
    path = context_root / f"{deployment_id}.{suffix}"
    path.touch(mode=0o600)
    path.chmod(0o600)
    path.write_text(key + "\n", encoding="utf-8")
    return key, path


def _try_answer(reply: ModelAnswer) -> dict[str, Any]:
    """'Try it' shows the server's answer, error statuses included."""
    text = reply.body.decode(errors="replace")
    try:
        body: Any = json.loads(text)
    except ValueError:
        body = text
    return {
        "status_code": reply.status_code,
        "elapsed_ms": reply.elapsed_ms,
        "body": body if isinstance(body, (dict, str)) else text,
    }


async def push_policy(
    deployments: Deployments, project_id: str, deployment_id: str, keys: list[dict[str, Any]]
) -> list[str]:
    """Send the deployment's serving policy (its settings and ``keys``) to every running replica (``/_policy``, with
    the routing token); returns the replicas that took it. Raises DeploymentRequestError when a replica refuses it, or
    when the deployment has none to tell (the keys then apply when the replicas next get a push, e.g. after a restart)."""
    from backend.core.engines.ml.serving.config import POLICY_FIELDS, serving_policy
    from backend.core.engines.ml.serving.metrics import POLICY_PATH, ROUTING_TOKEN_HEADER

    step = await deployments.step(project_id, deployment_id)
    token = secret_file(step, ROUTING_TOKEN_SUFFIX)
    if not token:
        raise DeploymentRequestError("This deployment has no routing token: upgrade it first")
    settings_of = step.get("settings") or {}
    wanted = {name: settings_of[name] for name in (*POLICY_FIELDS, "require_api_key") if name in settings_of}
    body = json.dumps({**serving_policy(DeploymentConfig.model_validate(wanted)), "keys": keys}).encode()
    headers = {"Content-Type": "application/json", ROUTING_TOKEN_HEADER: token}
    replicas = await deployments.replicas(step)
    if not replicas:
        raise DeploymentRequestError("The deployment has no running replicas to give the keys to")
    taken: list[str] = []
    for replica in replicas:
        try:
            answer = await asyncio.to_thread(
                get_deployer().call_model, replica, "PUT", POLICY_PATH, body, headers, 10.0
            )
        except ModelServerUnreachableError as exc:
            raise DeploymentRequestError(f"{replica.get('container')} did not take the policy: {exc}") from exc
        if answer.status_code >= 400:  # noqa: PLR2004
            raise DeploymentRequestError(
                f"{replica.get('container')} refused the policy ({answer.status_code}): {answer.body[:200]!r}"
            )
        taken.append(str(replica.get("container")))
    return taken
