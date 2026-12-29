"""The traffic split of a rollout: start and stop the candidate container, and set the share the replicas forward.

How the split works (d21 Rollout): clients keep calling the deployment's endpoint, that is its replica containers. Each
replica runs the split from ``core/engines/ml/serving/metrics.py``: told ``PUT /_routing {"candidate_url", "percent"}``
(authorised by the deployment's routing token), it forwards that share of prediction requests to the candidate
container by name on a Docker network they share (``core/engines/ml/serving/candidates.py``). The candidate is started through
the deployer, and the split is set through the deployer's ``call_model``, so both work with the deploy runner (Compose)
too.

On Kubernetes (ISS-0165) the candidate is a second Deployment and Service in the namespace and the split is set on
every replica pod the same way (``core/features/deployment/kubernetes.py``); the platform must run in the cluster.

Deployments made before rollouts existed have no routing token: ``POST /deployment/deployments/{id}/routing-token``
upgrades a Docker one in place (``Deployments.reissue_routing_token``); a Kubernetes one is deployed again.

``DockerTraffic`` is the real implementation (Docker and Kubernetes); tests pass a fake with the same methods.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from typing import Any, Protocol

from backend.core.engines.ml.serving.candidates import candidate_name
from backend.core.engines.ml.serving.deploy import CONTAINER_PORT
from backend.core.engines.ml.serving.metrics import ROUTING_PATH, ROUTING_TOKEN_HEADER
from backend.core.engines.ml.serving.runtimes import BUILT_IN
from backend.core.features.deployment.deployer import deployment_root, get_deployer
from backend.core.features.deployment.deployments import (
    ROUTING_TOKEN_SUFFIX,
    Deployments,
    api_key_for,
    is_applied,
    is_kubernetes,
    secret_file,
)
from backend.core.features.deployment.kubernetes import candidate_service_url
from backend.core.features.deployment.model_http import ModelServerUnreachableError
from backend.core.tenancy.projects import project_of

HTTP_ERROR = 400

logger = logging.getLogger(__name__)

ROUTING_TIMEOUT_SECONDS = 5.0


class TrafficError(RuntimeError):
    """The split could not be changed or the candidate could not be started, explained."""


class TrafficControl(Protocol):
    def check(self, step: dict[str, Any]) -> None: ...

    async def start_candidate(
        self, step: dict[str, Any], version: int, model_uri: str, cancelled: Callable[[], bool]
    ) -> str: ...

    async def set_split(self, step: dict[str, Any], version: int, percent: int) -> None: ...

    async def stop_candidate(self, step: dict[str, Any], version: int) -> None: ...


def candidate_url(deployment_id: str, version: int) -> str:
    """The URL replicas forward to: the candidate container by name (``serving_candidates.candidate_name``)."""
    return f"http://{candidate_name(deployment_id, version)}:{CONTAINER_PORT}"


def _kubernetes_options(step: dict[str, Any]) -> dict[str, str]:
    settings_of = step.get("settings") or {}
    return {
        "namespace": str(settings_of.get("k8s_namespace") or "default"),
        "kube_context": str(settings_of.get("kube_context") or ""),
    }


def routing_token(step: dict[str, Any]) -> str:
    """The deployment's routing token, or TrafficError when it was deployed before rollouts existed."""
    token = secret_file(step, ROUTING_TOKEN_SUFFIX)
    if not token:
        if is_kubernetes(step):
            raise TrafficError(
                "This Kubernetes deployment has no routing token: it was deployed before rollouts were available."
                " Run its deployment step again (the manifests are re-applied with a token), then start the rollout."
            )
        raise TrafficError(
            "This deployment has no routing token: it was deployed before rollouts were available. Upgrade it in"
            f" place with POST /api/v1/deployment/deployments/{step['job_id']}/routing-token (rebuilds its image and"
            " recreates its replicas on the same ports), or run its deployment step again; then start the rollout."
        )
    return token


def _put_routing(replica: dict[str, Any], body: dict[str, Any], token: str, api_key: str) -> None:
    from backend.core.features.deployment.deployer import get_deployer

    headers = {"Content-Type": "application/json", ROUTING_TOKEN_HEADER: token}
    if api_key:
        headers["X-API-Key"] = api_key
    name = replica.get("container")
    try:
        answer = get_deployer().call_model(
            replica, "PUT", ROUTING_PATH, json.dumps(body).encode(), headers, ROUTING_TIMEOUT_SECONDS
        )
    except ModelServerUnreachableError as exc:
        raise TrafficError(f"{name} did not take the traffic split: {exc}") from exc
    if answer.status_code >= HTTP_ERROR:
        raise TrafficError(f"{name} refused the traffic split ({answer.status_code}): {answer.body[:200]!r}")


class DockerTraffic:
    """The split on Docker and Kubernetes deployments, through the deployer and the replicas' routing endpoint."""

    def __init__(self, deployments: Deployments) -> None:
        self.deployments = deployments

    def check(self, step: dict[str, Any]) -> None:
        """Refuse a deployment the split cannot work on (manifests never applied, or no routing token)."""
        if is_kubernetes(step) and not is_applied(step):
            raise TrafficError(
                "The deployment's Kubernetes manifests were written but not applied; apply them (or deploy with"
                " apply on) before starting a rollout"
            )
        runtime = str((step.get("settings") or {}).get("serving_framework") or "")
        if runtime.lower() not in BUILT_IN:
            raise TrafficError(f"Rollouts are not available for a deployment served with {runtime}; deploy the new version")
        routing_token(step)

    async def start_candidate(
        self, step: dict[str, Any], version: int, model_uri: str, cancelled: Callable[[], bool]
    ) -> str:
        """Build and start the candidate; returns the URL the replicas forward to."""
        from backend.core.engines.ml.serving.deploy import DeploymentError

        routing_token(step)  # fail before a long image build
        settings_of = step.get("settings") or {}
        options: dict[str, Any] = {
            "memory_limit": settings_of.get("memory_limit") or "2g",
            "cpus": float(settings_of.get("cpus") or 2.0),
            "bind_address": settings_of.get("bind_address") or "127.0.0.1",
            "api_key": api_key_for(step),
        }
        if is_kubernetes(step):
            options = {
                "memory_limit": options["memory_limit"],
                "cpus": options["cpus"],
                "api_key": options["api_key"],
                "target": "kubernetes",
                "registry": str(settings_of.get("image_registry") or ""),
                **_kubernetes_options(step),
            }
        context_root = deployment_root(project_of(step))
        deployment_id = str(step["job_id"])
        try:
            started = await asyncio.to_thread(
                get_deployer().start_candidate,
                model_uri,
                deployment_id,
                version,
                context_root,
                lambda p, m: logger.info("Rollout candidate v%s of %s: %s", version, deployment_id, m),
                cancelled,
                **options,
            )
        except DeploymentError as exc:
            raise TrafficError(str(exc)) from exc
        return str(started.get("candidate_url") or "") or self._candidate_url(step, version)

    @staticmethod
    def _candidate_url(step: dict[str, Any], version: int) -> str:
        deployment_id = str(step["job_id"])
        if is_kubernetes(step):
            return candidate_service_url(deployment_id, version, _kubernetes_options(step)["namespace"])
        return candidate_url(deployment_id, version)

    async def set_split(self, step: dict[str, Any], version: int, percent: int) -> None:
        """Tell every running replica to forward ``percent`` of prediction requests to the candidate."""
        token = routing_token(step)
        key = api_key_for(step)
        replicas = await self.deployments.replicas(step)
        if replicas is None:
            where = "The cluster" if is_kubernetes(step) else "Docker"
            raise TrafficError(f"{where} cannot be reached to find the deployment's replicas")
        if not replicas:
            raise TrafficError("The deployment has no running replica to split traffic on")
        body = {"candidate_url": self._candidate_url(step, version) if percent else None, "percent": percent}
        for replica in replicas:
            await asyncio.to_thread(_put_routing, replica, body, token, key)

    async def stop_candidate(self, step: dict[str, Any], version: int) -> None:
        """Remove the candidate's containers (best effort: logged when Docker refuses)."""
        from backend.core.engines.ml.serving.deploy import DeploymentError

        options = _kubernetes_options(step) if is_kubernetes(step) else {}
        try:
            await asyncio.to_thread(get_deployer().stop_candidate, str(step["job_id"]), version, **options)
        except DeploymentError as exc:
            logger.warning("Could not remove candidate v%s of %s: %s", version, step["job_id"], exc)
