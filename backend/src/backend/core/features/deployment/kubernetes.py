"""Kubernetes deployment target: the model server image plus a Deployment, a Service and (optionally) a Secret.

The image is built with the local Docker daemon, as for the ``local`` target. With ``image_registry`` set it is tagged
and pushed there, so a cluster can pull it; otherwise the manifests reference the local tag, which suits a cluster
that shares this Docker daemon (Docker Desktop, kind with ``kind load docker-image``, minikube's docker-env).
``kubectl apply`` runs only when asked and ``kubectl`` is on the PATH; otherwise the manifests are written for the
user to apply.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from backend.core.engines.ml.serving.deploy import CONTAINER_PORT, DeploymentError, build_image, push_image

logger = logging.getLogger(__name__)

SERVER_UID = 10001  # the non-root user of the model server image (serving.py Dockerfiles)
NAME_PATTERN = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")


def resource_name(deployment_id: str) -> str:
    """A DNS-1123 name for one deployment's objects."""
    return f"llm-model-{deployment_id.replace('-', '')[:12]}"


def k8s_memory(limit: str) -> str:
    """Docker-style ``2g`` / ``512m`` as a Kubernetes quantity (``2Gi`` / ``512Mi``)."""
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kmgKMG])?[bB]?\s*", limit)
    if not match:
        raise ValueError(f"Memory limit {limit!r} is not like 2g or 512m")
    number, unit = match.groups()
    return f"{number}{ {'k': 'Ki', 'm': 'Mi', 'g': 'Gi'}[unit.lower()] if unit else '' }"


def render_manifests(
    deployment_id: str,
    image: str,
    *,
    namespace: str = "default",
    replicas: int = 1,
    memory_limit: str = "2g",
    cpus: float = 2.0,
    service_type: str = "ClusterIP",
    api_key: str = "",
    pull_policy: str = "IfNotPresent",
) -> list[dict[str, Any]]:
    """The objects to apply: Secret (with an API key), Deployment and Service."""
    if not NAME_PATTERN.match(namespace):
        raise ValueError(f"Namespace {namespace!r} is not a valid Kubernetes name")
    name = resource_name(deployment_id)
    labels = {"app.kubernetes.io/name": name, "app.kubernetes.io/part-of": "llm-platform"}
    meta = {"name": name, "namespace": namespace, "labels": labels}
    memory = k8s_memory(memory_limit)
    env: list[dict[str, Any]] = [{"name": "NUM_THREADS", "value": str(max(1, int(cpus)))}]
    docs: list[dict[str, Any]] = []
    if api_key:
        docs.append(
            {
                "apiVersion": "v1",
                "kind": "Secret",
                "metadata": meta,
                "type": "Opaque",
                "stringData": {"API_KEY": api_key},
            }
        )
        env.append({"name": "API_KEY", "valueFrom": {"secretKeyRef": {"name": name, "key": "API_KEY"}}})
    probe = {"httpGet": {"path": "/health", "port": "http"}, "periodSeconds": 10, "timeoutSeconds": 3}
    docs.append(
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": meta,
            "spec": {
                "replicas": replicas,
                "selector": {"matchLabels": {"app.kubernetes.io/name": name}},
                "template": {
                    "metadata": {"labels": labels},
                    "spec": {
                        "automountServiceAccountToken": False,
                        "securityContext": {
                            "runAsNonRoot": True,
                            "runAsUser": SERVER_UID,
                            "seccompProfile": {"type": "RuntimeDefault"},
                        },
                        "containers": [
                            {
                                "name": "model-server",
                                "image": image,
                                "imagePullPolicy": pull_policy,
                                "ports": [{"name": "http", "containerPort": CONTAINER_PORT}],
                                "env": env,
                                "resources": {
                                    "requests": {"cpu": str(min(cpus, 1.0)), "memory": memory},
                                    "limits": {"cpu": str(cpus), "memory": memory},
                                },
                                "startupProbe": {**probe, "failureThreshold": 30},
                                "readinessProbe": probe,
                                "livenessProbe": {**probe, "failureThreshold": 3},
                                "securityContext": {
                                    "allowPrivilegeEscalation": False,
                                    "capabilities": {"drop": ["ALL"]},
                                },
                            }
                        ],
                    },
                },
            },
        }
    )
    docs.append(
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": meta,
            "spec": {
                "type": service_type,
                "selector": {"app.kubernetes.io/name": name},
                "ports": [{"name": "http", "port": 80, "targetPort": "http"}],
            },
        }
    )
    return docs


def write_manifests(docs: list[dict[str, Any]], path: Path) -> Path:
    """Multi-document YAML, readable by the owner only (it may hold the API key Secret)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(mode=0o600)
    path.chmod(0o600)
    path.write_text(yaml.safe_dump_all(docs, sort_keys=False), encoding="utf-8")
    return path


def _push(image: Any, local_tag: str, registry: str, report: Callable[[float | None, str], None]) -> str:
    """Tag the image for ``registry`` and push it; returns the remote reference."""
    return push_image(image, local_tag, registry, report)


def apply_manifests(path: Path, context: str = "") -> str:
    kubectl = shutil.which("kubectl")
    if kubectl is None:
        raise DeploymentError("kubectl is not on the PATH; apply the manifests yourself or install kubectl")
    cmd = [kubectl, *(["--context", context] if context else []), "apply", "-f", str(path)]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    if done.returncode != 0:
        raise DeploymentError(f"kubectl apply failed: {done.stderr.strip() or done.stdout.strip()}")
    return done.stdout.strip()


def deploy_kubernetes(
    model_path: str,
    deployment_id: str,
    context_root: Path,
    *,
    namespace: str,
    replicas: int,
    memory_limit: str,
    cpus: float,
    service_type: str,
    registry: str,
    apply: bool,
    kube_context: str,
    api_key: str,
    report: Callable[[float | None, str], None],
    should_stop: Callable[[], bool] = lambda: False,
    builder: Callable[..., tuple[str, Any, Path]] | None = None,
) -> dict[str, Any]:
    """Build (and push) the image, write the manifests, and apply them when asked."""
    tag, image, ctx = (builder or build_image)(model_path, deployment_id, context_root, report, should_stop)
    reference = _push(image, tag, registry, report) if registry else tag
    docs = render_manifests(
        deployment_id,
        reference,
        namespace=namespace,
        replicas=replicas,
        memory_limit=memory_limit,
        cpus=cpus,
        service_type=service_type,
        api_key=api_key,
        pull_policy="Always" if registry else "IfNotPresent",
    )
    manifest = write_manifests(docs, context_root / f"{deployment_id}.k8s.yaml")
    report(85, f"Wrote {manifest}")
    applied = ""
    if apply:
        report(90, "kubectl apply")
        applied = apply_manifests(manifest, kube_context)
    name = resource_name(deployment_id)
    return {
        "endpoint": f"http://{name}.{namespace}.svc.cluster.local",
        "deployment_id": deployment_id,
        "image": reference,
        "manifest": str(manifest),
        "applied": bool(apply),
        "kubectl_output": applied,
        "namespace": namespace,
        "objects": [f"{d['kind']}/{d['metadata']['name']}" for d in docs],
        "build_context": str(ctx),
        "next_step": "" if apply else f"kubectl apply -f {manifest}",
    }
