"""The ``kubernetes`` runtime (D23 §7.2, §7.3): each unit is a pod of the worker image in a cluster.

Only a launcher, not a second scheduler: the pods run the same worker and take steps from the same Redis queue. The
node's agent runs where it can reach the cluster's API (inside it with a service account, or beside it with a
kubeconfig, ``COMPUTE_KUBERNETES_CONTEXT``) and keeps one pod per unit in ``COMPUTE_KUBERNETES_NAMESPACE``.

- **Image:** the unit environment's image, as for ``docker`` (``COMPUTE_WORKER_IMAGE``, ``COMPUTE_ENVIRONMENT_IMAGES``).
- **GPUs:** the unit's GPU count as ``nvidia.com/gpu`` (needs the cluster's NVIDIA device plugin). The cluster picks
  the GPUs, so the unit's GPU indices only give the count; inside the pod they are numbered from 0. A memory fraction
  still caps the worker's own use.
- **Limits:** ``cpu_cores`` and ``memory_gb`` are the container's requests and limits.
- **Files:** pods share no disk with the platform, so the runtime needs ``ARTIFACT_STORE=s3``; the runtime folder is
  an ``emptyDir``.
- **Network:** the pods must reach Redis and the object store at the addresses in the platform settings.
- **Stop:** a graceful stop deletes the pod with a long grace period (Kubernetes sends SIGTERM and the worker drains;
  ``COMPUTE_KUBERNETES_DRAIN_SECONDS``); a hard stop deletes it at once. ``restartPolicy: Never``: the agent restarts
  a unit (with its back-off), not the kubelet. Pods are labelled with their node and unit and carry the unit's spec,
  so a restarted agent adopts the ones still running.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any, ClassVar

from pydantic import ValidationError

from backend.core.pipeline.compute.agent.launchers.base import (
    EXIT_CODE_UNKNOWN,
    Availability,
    Handle,
    LauncherUnavailableError,
)
from backend.core.pipeline.compute.agent.launchers.docker import container_command, container_env
from backend.core.pipeline.compute.environments import image_for
from backend.core.pipeline.compute.nodes import ComputeUnit

logger = logging.getLogger(__name__)

NODE_LABEL = "modelwright.io/node"
UNIT_LABEL = "modelwright.io/unit"
NODE_ANNOTATION = "modelwright.io/node-id"
SPEC_ANNOTATION = "modelwright.io/spec"
CONTAINER = "worker"
RUNTIME_DIR = "/app/var"
GPU_RESOURCE = "nvidia.com/gpu"
_NAME_MAX = 63
_LABEL_RE = re.compile(r"[^a-z0-9-]+")
# Waiting reasons of a pod that will not start without a change (wrong image, missing secret): reported as exited.
_STUCK_REASONS = {"ErrImagePull", "ImagePullBackOff", "InvalidImageName", "CreateContainerConfigError"}
_HTTP_NOT_FOUND = 404


def _dns_name(prefix: str, value: str) -> str:
    """A DNS-1123 label from ``value``: lower case, ``-`` for anything else, a hash suffix when it had to change or be
    shortened, so two units never share a name."""
    clean = _LABEL_RE.sub("-", value.lower()).strip("-")
    name = f"{prefix}{clean}"
    if name == f"{prefix}{value}" and len(name) <= _NAME_MAX:
        return name
    digest = hashlib.sha1(value.encode()).hexdigest()[:8]
    return f"{name[: _NAME_MAX - 9].rstrip('-')}-{digest}"


def pod_name(unit_id: str) -> str:
    return _dns_name("mw-unit-", unit_id)


def label_value(value: str) -> str:
    return _dns_name("", value)


def pod_manifest(
    unit: ComputeUnit,
    command: list[str],
    env: dict[str, str],
    image: str,
    namespace: str,
    drain_seconds: int,
    pull_secret: str = "",
) -> dict[str, Any]:
    """The pod of one unit."""
    resources: dict[str, dict[str, str]] = {"requests": {}, "limits": {}}
    if unit.cpu_cores:
        resources["requests"]["cpu"] = resources["limits"]["cpu"] = str(unit.cpu_cores)
    if unit.memory_gb:
        memory = f"{int(unit.memory_gb * 1024)}Mi"
        resources["requests"]["memory"] = resources["limits"]["memory"] = memory
    if unit.gpus:
        resources["limits"][GPU_RESOURCE] = str(len(unit.gpus))
    spec: dict[str, Any] = {
        "restartPolicy": "Never",
        "terminationGracePeriodSeconds": drain_seconds,
        "containers": [
            {
                "name": CONTAINER,
                "image": image,
                "imagePullPolicy": "IfNotPresent",
                "command": container_command(command, unit),
                "env": [{"name": k, "value": v} for k, v in sorted(container_env(env, unit, RUNTIME_DIR).items())],
                "resources": {k: v for k, v in resources.items() if v},
                "volumeMounts": [{"name": "runtime", "mountPath": RUNTIME_DIR}],
            }
        ],
        "volumes": [{"name": "runtime", "emptyDir": {}}],
    }
    if pull_secret:
        spec["imagePullSecrets"] = [{"name": pull_secret}]
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": pod_name(unit.id),
            "namespace": namespace,
            "labels": {
                "app.kubernetes.io/managed-by": "modelwright",
                NODE_LABEL: label_value(unit.node_id),
                UNIT_LABEL: label_value(unit.id),
            },
            "annotations": {
                NODE_ANNOTATION: unit.node_id,
                SPEC_ANNOTATION: json.dumps(unit.model_dump(mode="json")),
            },
        },
        "spec": spec,
    }


def _field(obj: Any, *path: str) -> Any:
    """``obj.a.b`` for the client's objects or ``obj["a"]["b"]`` for dicts; None when a step is missing."""
    for key in path:
        if obj is None:
            return None
        obj = obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)
    return obj


def exit_code(pod: Any) -> int | None:
    """None while the pod runs or waits to be scheduled, else its worker's exit code."""
    phase = _field(pod, "status", "phase")
    statuses = _field(pod, "status", "container_statuses") or []
    state = _field(statuses[0], "state") if statuses else None
    terminated = _field(state, "terminated")
    if terminated is not None and phase in ("Succeeded", "Failed"):
        return int(_field(terminated, "exit_code") or 0)
    if phase == "Succeeded":
        return 0
    if phase == "Failed":
        return EXIT_CODE_UNKNOWN
    waiting = _field(state, "waiting")
    reason = _field(waiting, "reason")
    if reason in _STUCK_REASONS:
        logger.warning(
            "Pod %s cannot start: %s %s", _field(pod, "metadata", "name"), reason, _field(waiting, "message") or ""
        )
        return EXIT_CODE_UNKNOWN
    return None


def _not_found(exc: Exception) -> bool:
    return getattr(exc, "status", None) == _HTTP_NOT_FOUND


class KubernetesLauncher:
    id: ClassVar[str] = "kubernetes"

    def __init__(self, api: Any = None, namespace: str | None = None) -> None:
        """``api``: a ``CoreV1Api`` (a fake in tests); by default loaded from the cluster or the kubeconfig."""
        self._api = api
        self._namespace = namespace

    # -- set-up ------------------------------------------------------------------------------------------------------

    def _core(self) -> Any:
        if self._api is None:
            from backend.core.platform.config import settings

            try:
                from kubernetes import client, config
            except ImportError as exc:
                raise LauncherUnavailableError(
                    "the kubernetes runtime needs the kubernetes client (uv sync --extra plugin-distributed)"
                ) from exc
            try:
                if settings.COMPUTE_KUBERNETES_CONTEXT:
                    config.load_kube_config(context=settings.COMPUTE_KUBERNETES_CONTEXT)
                else:
                    try:
                        config.load_incluster_config()
                    except config.ConfigException:
                        config.load_kube_config()
            except Exception as exc:  # ConfigException, a missing or unreadable kubeconfig
                raise LauncherUnavailableError(f"no Kubernetes cluster is configured for this node: {exc}") from exc
            self._api = client.CoreV1Api()
        return self._api

    def namespace(self) -> str:
        if self._namespace is None:
            from backend.core.platform.config import settings

            self._namespace = settings.COMPUTE_KUBERNETES_NAMESPACE
        return self._namespace

    def availability(self) -> Availability:
        from backend.core.platform.config import settings

        if not settings.COMPUTE_WORKER_IMAGE:
            return Availability(False, "COMPUTE_WORKER_IMAGE is not set on this node")
        if settings.ARTIFACT_STORE == "local":
            return Availability(False, "pods share no disk with the platform: set ARTIFACT_STORE to s3, gcs or azure")
        try:
            self._core().list_namespaced_pod(self.namespace(), limit=1)
        except LauncherUnavailableError as exc:
            return Availability(False, str(exc))
        except Exception as exc:  # noqa: BLE001 - ApiException, connection errors: the cluster cannot be used
            return Availability(False, f"the Kubernetes API cannot list pods in {self.namespace()}: {exc}")
        return Availability(True)

    # -- units -------------------------------------------------------------------------------------------------------

    def start(self, unit: ComputeUnit, command: list[str], env: dict[str, str]) -> Handle:
        from backend.core.platform.config import settings

        image = image_for(unit.environment)
        if not image:
            raise LauncherUnavailableError(f"no image for environment {unit.environment!r} on this node")
        manifest = pod_manifest(
            unit,
            command,
            env,
            image,
            self.namespace(),
            settings.COMPUTE_KUBERNETES_DRAIN_SECONDS,
            settings.COMPUTE_KUBERNETES_PULL_SECRET,
        )
        name = manifest["metadata"]["name"]
        self._delete(name, grace=0)  # a finished pod of an earlier start
        try:
            self._core().create_namespaced_pod(self.namespace(), manifest)
        except LauncherUnavailableError:
            raise
        except Exception as exc:  # ApiException (quota, admission), connection errors
            raise OSError(f"could not create the pod of {unit.id}: {exc}") from exc
        logger.info("Started unit %s as pod %s/%s (image %s)", unit.id, self.namespace(), name, image)
        return Handle(unit_id=unit.id, pid=0, native=name)

    def _delete(self, name: str, grace: int | None) -> None:
        try:
            if grace is None:
                self._core().delete_namespaced_pod(name, self.namespace())
            else:
                self._core().delete_namespaced_pod(name, self.namespace(), grace_period_seconds=grace)
        except LauncherUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001 - NotFound is the usual case
            if not _not_found(exc):
                logger.warning("Could not delete pod %s: %s", name, exc)

    def stop(self, handle: Handle, graceful: bool) -> None:
        self._delete(handle.native or pod_name(handle.unit_id), None if graceful else 0)

    def status(self, handle: Handle) -> int | None:
        try:
            pod = self._core().read_namespaced_pod(handle.native or pod_name(handle.unit_id), self.namespace())
        except LauncherUnavailableError:
            return EXIT_CODE_UNKNOWN
        except Exception as exc:  # noqa: BLE001 - deleted (a drained unit) or the API is away: treat as exited
            if not _not_found(exc):
                logger.warning("Could not read the pod of unit %s: %s", handle.unit_id, exc)
            return EXIT_CODE_UNKNOWN
        if _field(pod, "metadata", "deletion_timestamp") is not None:
            return None  # draining: the pod ends when the worker has finished its step
        return exit_code(pod)

    def forget(self, handle: Handle) -> None:
        self._delete(handle.native or pod_name(handle.unit_id), grace=0)

    def adopt_all(self, node_id: str) -> list[tuple[Handle, ComputeUnit]]:
        adopted: list[tuple[Handle, ComputeUnit]] = []
        try:
            found = self._core().list_namespaced_pod(
                self.namespace(), label_selector=f"{NODE_LABEL}={label_value(node_id)}"
            )
        except LauncherUnavailableError:
            return adopted
        except Exception as exc:  # noqa: BLE001 - the cluster is away: nothing to adopt now
            logger.warning("Could not list this node's pods: %s", exc)
            return adopted
        for pod in _field(found, "items") or []:
            annotations = _field(pod, "metadata", "annotations") or {}
            name = _field(pod, "metadata", "name")
            if annotations.get(NODE_ANNOTATION) != node_id:
                continue  # another node whose id maps to the same label
            try:
                unit = ComputeUnit.model_validate(json.loads(annotations.get(SPEC_ANNOTATION, "")))
            except (ValueError, ValidationError) as exc:
                logger.warning("Ignoring pod %s with an unreadable unit: %s", name, exc)
                continue
            if exit_code(pod) is not None:
                self._delete(name, grace=0)
                continue
            logger.info("Adopted unit %s (pod %s) started by an earlier agent", unit.id, name)
            adopted.append((Handle(unit_id=unit.id, pid=0, adopted=True, native=name), unit))
        return adopted
