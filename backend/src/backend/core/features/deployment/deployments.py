"""Deployments as the Deployments screen sees them: deployment steps of the project joined with their containers.

A deployment is a completed (or running, or failed) deployment step; its id is the step's job id, which is also the
label on its containers (``core/engines/ml/serving/deploy.py``). Status and replica readiness come from the containers Docker
reports (a rollout's candidate containers are not replicas); the endpoint, model and options from the step. Traffic
comes from the monitoring buckets and the active rollout from the rollout store, through the callables the service is
given (``core/features/monitoring``, ``core/features/rollouts``; they depend on this module, not the other way round).
"""

from __future__ import annotations

import asyncio
import http.client
import json
import logging
import time
import urllib.error
import urllib.request
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.core.engines.ml.serving.cloud.base import CloudConfigError, EndpointStatus
from backend.core.engines.ml.serving.cloud.registry import CLOUD_TARGETS, is_cloud_target
from backend.core.engines.ml.serving.deploy import CONTAINER_PORT, DeploymentError, usage
from backend.core.features.deployment.cloud_endpoints import CloudEndpoints
from backend.core.features.deployment.deployer import get_deployer
from backend.core.features.registry.model_files import DEPLOYMENT_STEP, describe_model, model_uri_of
from backend.core.features.registry.store import RegistryStore
from backend.core.pipeline.engine.run_store import RunStore

logger = logging.getLogger(__name__)

LATEST = "latest"
HEALTH_PATH = "/health"
HEALTH_TIMEOUT_SECONDS = 3.0
PREDICT_TIMEOUT_SECONDS = 60.0
MAX_TRY_BODY_BYTES = 16 * 1024 * 1024
# Routes 'Try it' may call on a model server (core/engines/ml/serving/deploy.py); anything else is refused.
TRY_ROUTES = ("/predict", "/generate", "/fill-mask", "/info", "/health")
GET_ROUTES = ("/info", "/health")
DEPLOYMENT_SCAN_LIMIT = 500
CANDIDATE_ROLE = "candidate"  # containers of a rollout's candidate (core/engines/ml/serving/candidates.py)
ROUTING_TOKEN_SUFFIX = "routing_token"
API_KEY_SUFFIX = "api_key"
TARGET_LABELS = {
    "docker": ("Docker", "Docker on this machine"),
    "kubernetes": ("Kubernetes manifest", "Kubernetes"),
    **{target.id: (target.short_label, target.label) for target in CLOUD_TARGETS.values()},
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


class Deployments:
    """The project's deployments, their health, restart and the 'Try it' proxy.

    ``traffic`` (deployment id -> last 24 hours' traffic or None) and ``active_rollout`` (deployment id -> rollout id
    or None) are given by the dependency layer, so this module does not import the subsystems built on it."""

    def __init__(
        self,
        run_store: RunStore,
        registry: RegistryStore,
        traffic: TrafficLookup | None = None,
        active_rollout: RolloutLookup | None = None,
        cloud: CloudEndpoints | None = None,
    ) -> None:
        self.run_store = run_store
        self.registry = registry
        self.traffic = traffic
        self.active_rollout = active_rollout
        self.cloud = cloud or CloudEndpoints()

    async def _steps(self, project_id: str | None) -> list[dict[str, Any]]:
        steps = await self.run_store.steps([DEPLOYMENT_STEP], project_id, limit=DEPLOYMENT_SCAN_LIMIT)
        return [s for s in steps if s.get("job_id")]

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
        model_uri = model_uri_of(step)
        versions = await self.registry.versions_by_uri(project_id, model_uri) if model_uri else []
        started = [_parse(c.get("started_at")) for c in mine or [] if c.get("status") == "running"]
        started_at = min((s for s in started if s), default=None) or _parse(step.get("ended_at"))
        running = status in ("healthy", "degraded")
        target = _target(step)
        return {
            "deployment_id": deployment_id,
            "model_name": versions[0]["model_name"] if versions else None,
            "model_version": versions[0]["version"] if versions else None,
            "model_uri": model_uri,
            "target": target,
            "target_short_label": TARGET_LABELS[target][0],
            "status": status,
            "replicas_ready": ready,
            "replicas_desired": desired,
            "endpoint": (step.get("outputs") or {}).get("endpoint"),
            "started_at": started_at if running else None,
            "uptime_seconds": int((datetime.now(UTC) - started_at).total_seconds()) if running and started_at else None,
            "active_rollout_id": await self.active_rollout(deployment_id) if self.active_rollout else None,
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
        summary = await self._summary(project_id, step, containers)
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
            "target_label": TARGET_LABELS[target][1],
            "runtime_label": facts.get("optimization"),
            "routes": routes,
            "api_key_required": with_key,
            "health": health
            or {"status": "unknown", "checked_at": datetime.now(UTC), "response_ms": None, "path": HEALTH_PATH},
            "traffic_24h": await self.traffic(summary["deployment_id"]) if self.traffic else None,
            "usage": snippets,
            "input_kind": facts.get("input_kind") if facts.get("input_kind") in ("image_folder", "tabular") else "text",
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

    def _base_url(self, step: dict[str, Any], containers: dict[str, list[dict[str, Any]]] | None) -> str | None:
        """Where this process reaches the first replica: the published port, or the container by name on
        ``DEPLOY_NETWORK`` when the deployer runs in a container (as ``deploy_model`` probes it)."""
        from backend.core.platform.config import settings

        endpoint = (step.get("outputs") or {}).get("endpoint")
        if settings.DEPLOY_NETWORK and containers is not None:
            mine = [
                c
                for c in containers.get(str(step["job_id"]), [])
                if c.get("status") == "running" and c.get("role") != CANDIDATE_ROLE
            ]
            if mine:
                return f"http://{mine[0]['container']}:{CONTAINER_PORT}"
        return str(endpoint) if endpoint else None

    async def _health(
        self, step: dict[str, Any], containers: dict[str, list[dict[str, Any]]] | None, summary: dict[str, Any]
    ) -> dict[str, Any] | None:
        if summary["target"] != "docker" or summary["status"] in ("stopped", "failed", "unknown"):
            return None
        base = self._base_url(step, containers)
        if base is None:
            return None
        return await asyncio.to_thread(_probe, base)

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

    async def delete(self, project_id: str, deployment_id: str) -> dict[str, Any]:
        """Delete a cloud endpoint, or stop and remove a Docker deployment's containers."""
        step = await self._step(project_id, deployment_id)
        target = _target(step)
        if is_cloud_target(target):
            return await self.cloud.delete(project_id, step)
        if target == "kubernetes":
            raise DeploymentRequestError("Delete a Kubernetes deployment with kubectl delete -f <its manifest>")
        removed: dict[str, Any] = await asyncio.to_thread(get_deployer().remove, str(step["job_id"]), False)
        return {
            "deployment_id": str(step["job_id"]),
            "target": target,
            "deleted": True,
            "removed_containers": removed.get("removed_containers") or [],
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
        base = self._base_url(step, containers)
        if base is None or step.get("status") != "completed":
            raise DeploymentRequestError("The deployment has no endpoint to call")
        facts = await asyncio.to_thread(describe_model, model_uri_of(step))
        path = route or ("/predict" if facts.get("kind") == "graph" else "/generate")
        if path not in TRY_ROUTES:
            raise DeploymentRequestError(f"Route {path} is not a model server route ({', '.join(TRY_ROUTES)})")
        payload = json.dumps(body).encode()
        if len(payload) > MAX_TRY_BODY_BYTES:
            raise DeploymentRequestError(f"The request body is over {MAX_TRY_BODY_BYTES // 2**20} MB")
        key = _api_key(str(step["job_id"])) if (step.get("settings") or {}).get("require_api_key") else ""
        answer = await asyncio.to_thread(_send, base + path, None if path in GET_ROUTES else payload, key)
        _LAST_TRY[str(step["job_id"])] = answer
        return answer


def secret_file(deployment_id: str, suffix: str) -> str | None:
    """A token the deployment step wrote for its containers (``deployment_handler._new_secret_file``), or None."""
    from backend.core.platform.config import settings

    path = Path(settings.DATA_STORAGE_PATH).resolve() / "deployments" / f"{deployment_id}.{suffix}"
    try:
        return path.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _api_key(deployment_id: str) -> str:
    """The key the deployment step wrote for its containers (``deployment_handler._new_api_key``)."""
    key = secret_file(deployment_id, API_KEY_SUFFIX)
    if key is None:
        raise DeploymentRequestError("The deployment needs an API key and its key file is missing")
    return key


def api_key_for(step: dict[str, Any]) -> str:
    """The API key to send to the step's containers ('' when the deployment needs none)."""
    if not (step.get("settings") or {}).get("require_api_key"):
        return ""
    return _api_key(str(step["job_id"]))


def container_url(container: dict[str, Any]) -> str | None:
    """Where this process reaches one model container: by name on ``DEPLOY_NETWORK``, else its published endpoint."""
    from backend.core.platform.config import settings

    if settings.DEPLOY_NETWORK:
        return f"http://{container['container']}:{CONTAINER_PORT}"
    endpoint = container.get("endpoint")
    return str(endpoint) if endpoint else None


def _probe(base: str) -> dict[str, Any]:
    started = time.perf_counter()
    checked = datetime.now(UTC)
    try:
        with urllib.request.urlopen(base + HEALTH_PATH, timeout=HEALTH_TIMEOUT_SECONDS) as response:
            ok = response.status == http.client.OK
    except (OSError, http.client.HTTPException) as exc:  # URLError is an OSError
        logger.info("Health check of %s failed: %s", base, exc)
        ok = False
    return {
        "status": "ok" if ok else "failing",
        "checked_at": checked,
        "age_ms": 0,
        "response_ms": round((time.perf_counter() - started) * 1000, 1),
        "path": HEALTH_PATH,
    }


def _send(url: str, payload: bytes | None, api_key: str) -> dict[str, Any]:
    headers = {"Content-Type": "application/json", **({"X-API-Key": api_key} if api_key else {})}
    request = urllib.request.Request(
        url, data=payload, method="POST" if payload is not None else "GET", headers=headers
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=PREDICT_TIMEOUT_SECONDS) as response:
            status, raw = response.status, response.read()
    except urllib.error.HTTPError as exc:  # the server answered with an error: show it as the response
        status, raw = exc.code, exc.read()
    except (OSError, http.client.HTTPException) as exc:
        raise DeploymentRequestError(f"The model server did not answer: {exc}") from exc
    elapsed = round((time.perf_counter() - started) * 1000, 1)
    text = raw.decode(errors="replace")
    try:
        body: dict[str, Any] | str = json.loads(text)
    except ValueError:
        body = text
    return {"status_code": status, "elapsed_ms": elapsed, "body": body if isinstance(body, (dict, str)) else text}
