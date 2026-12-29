"""Kubernetes deployment target: the model server image plus a Deployment, a Service and (optionally) a Secret.

The image is built with the local Docker daemon, as for the ``local`` target. With ``image_registry`` set it is tagged
and pushed there, so a cluster can pull it; otherwise the manifests reference the local tag, which suits a cluster
that shares this Docker daemon (Docker Desktop, kind with ``kind load docker-image``, minikube's docker-env).
``kubectl apply`` runs only when asked and ``kubectl`` is on the PATH; otherwise the manifests are written for the
user to apply.

Monitoring and rollouts on a cluster (ISS-0165) use ``kubectl`` too, so they need the platform (or the deploy runner)
to have it and to reach pod IPs, that is to run inside the cluster:

- ``list_pods`` lists a deployment's pods (replicas and rollout candidates) in the shape ``list_deployments`` gives
  Docker containers, with each pod's IP as its endpoint; the collector scrapes each pod's ``/metrics``.
- A rollout candidate is a second Deployment and Service (``<name>-v<version>``, labelled ``role=candidate``) next to
  the replicas. The replicas' Service is unchanged; as on Docker, each replica forwards its share of prediction
  requests to the candidate Service (``PUT /_routing`` on every pod, authorised by ``ROUTING_TOKEN`` from the
  deployment's Secret). A weighted split of one Service by replica counts was rejected: it only gives shares in steps
  of one replica and needs the candidate scaled like the baseline.

The tests fake ``kubectl``; ``scale`` (Stop and Start) was also run against a kind cluster.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import threading
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any

import yaml

from backend.core.engines.ml.serving.deploy import (
    CONTAINER_PORT,
    DeploymentError,
    build_image,
    find_runtime,
    push_image,
)
from backend.core.engines.ml.serving.logs import DEFAULT_TAIL, MAX_TAIL, LogLine, merge_lines
from backend.core.engines.ml.serving.logs import line as log_line
from backend.core.engines.ml.serving.runtimes import ServingRuntime

logger = logging.getLogger(__name__)

SERVER_UID = 10001  # the non-root user of the model server image (serving.py Dockerfiles)
NAME_PATTERN = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")
# A pod name is a DNS subdomain: labels joined by dots.
POD_NAME_PATTERN = re.compile(r"^[a-z0-9]([-a-z0-9.]*[a-z0-9])?$")
MAX_POD_NAME = 253
NAME_LABEL = "app.kubernetes.io/name"
GPU_RESOURCE = "nvidia.com/gpu"  # the NVIDIA device plugin's extended resource
PART_OF_LABEL = "app.kubernetes.io/part-of"
PART_OF = "modelwright"
ROLE_LABEL = "modelwright/role"
VERSION_LABEL = "modelwright/version"
# Names applied before the rename to Modelwright: pods carrying them are still listed and read.
LEGACY_PART_OF = "llm-platform"
LEGACY_ROLE_LABEL = "llm-platform/role"
LEGACY_VERSION_LABEL = "llm-platform/version"
CANDIDATE_ROLE = "candidate"
SERVICE_PORT = 80
KUBECTL_TIMEOUT_SECONDS = 120
LIST_TIMEOUT_SECONDS = 20
ROLLOUT_WAIT_SECONDS = 240  # a started deployment's pods load the model before they are ready

Kubectl = Callable[[list[str], float], subprocess.CompletedProcess[str]]


def resource_name(deployment_id: str, version: int | None = None) -> str:
    """A DNS-1123 name for one deployment's objects (``version``: its rollout candidate's)."""
    name = f"llm-model-{deployment_id.replace('-', '')[:12]}"
    return f"{name}-v{version}" if version is not None else name


def candidate_service_url(deployment_id: str, version: int, namespace: str) -> str:
    """The in-cluster URL replicas forward a candidate's share to."""
    return f"http://{resource_name(deployment_id, version)}.{namespace}.svc.cluster.local"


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
    routing_token: str = "",
    version: int | None = None,
    policy: dict[str, Any] | None = None,
    gpu: int = 0,
    runtime: ServingRuntime | None = None,
    runtime_options: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """The objects to apply: Secret (with an API key or a routing token), Deployment and Service.

    ``version`` renders a rollout candidate's objects instead (own name, ``role=candidate`` labels)."""
    if not NAME_PATTERN.match(namespace):
        raise ValueError(f"Namespace {namespace!r} is not a valid Kubernetes name")
    name = resource_name(deployment_id, version)
    labels = {NAME_LABEL: name, PART_OF_LABEL: PART_OF}
    if version is not None:
        labels.update({ROLE_LABEL: CANDIDATE_ROLE, VERSION_LABEL: str(version)})
    meta = {"name": name, "namespace": namespace, "labels": labels}
    memory = k8s_memory(memory_limit)
    env: list[dict[str, Any]] = [{"name": "NUM_THREADS", "value": str(max(1, int(cpus)))}]
    if runtime_options:
        env.append({"name": "RUNTIME_OPTIONS", "value": json.dumps(runtime_options)})
    shared_memory = runtime.shm_size if runtime else None
    docs: list[dict[str, Any]] = []
    secrets = {
        k: v
        for k, v in (
            ("API_KEY", api_key),
            ("ROUTING_TOKEN", routing_token),
            ("POLICY_JSON", json.dumps(policy) if policy else ""),  # holds the keys' hashes, so it is a Secret too
        )
        if v
    }
    if secrets:
        docs.append({"apiVersion": "v1", "kind": "Secret", "metadata": meta, "type": "Opaque", "stringData": secrets})
        env.extend(
            {"name": key, "valueFrom": {"secretKeyRef": {"name": name, "key": key}}} for key in secrets
        )
    probe = {"httpGet": {"path": "/health", "port": "http"}, "periodSeconds": 10, "timeoutSeconds": 3}
    docs.append(
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": meta,
            "spec": {
                "replicas": replicas,
                "selector": {"matchLabels": {NAME_LABEL: name}},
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
                                    "limits": {"cpu": str(cpus), "memory": memory, **({GPU_RESOURCE: str(gpu)} if gpu else {})},
                                },
                                "startupProbe": {**probe, "failureThreshold": max(30, (runtime.start_seconds if runtime else 0) // 10)},
                                "readinessProbe": probe,
                                "livenessProbe": {**probe, "failureThreshold": 3},
                                "securityContext": {
                                    "allowPrivilegeEscalation": False,
                                    "capabilities": {"drop": ["ALL"]},
                                },
                                **({"volumeMounts": [{"name": "shm", "mountPath": "/dev/shm"}]} if shared_memory else {}),
                            }
                        ],
                        **(
                            {"volumes": [{"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": k8s_memory(shared_memory)}}]}
                            if shared_memory
                            else {}
                        ),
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
                "selector": {NAME_LABEL: name},
                "ports": [{"name": "http", "port": SERVICE_PORT, "targetPort": "http"}],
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


def _push(
    image: Any, local_tag: str, registry: str, report: Callable[[float | None, str], None], tag: str = "latest"
) -> str:
    """Tag the image for ``registry`` and push it; returns the remote reference."""
    return push_image(image, local_tag, registry, report)


def _run_kubectl(args: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
    kubectl = shutil.which("kubectl")
    if kubectl is None:
        raise DeploymentError("kubectl is not on the PATH; apply the manifests yourself or install kubectl")
    return subprocess.run([kubectl, *args], capture_output=True, text=True, timeout=timeout, check=False)


def _spawn_kubectl(args: list[str]) -> Any:
    """Start ``kubectl args`` with its output piped (stdout and stderr together), for a log that is followed."""
    kubectl = shutil.which("kubectl")
    if kubectl is None:
        raise DeploymentError("kubectl is not on the PATH: the pods' logs cannot be read here")
    return subprocess.Popen([kubectl, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def _kubectl(args: list[str], context: str, timeout: float, run: Kubectl | None) -> str:
    """Run ``kubectl [--context c] args``; DeploymentError with its message when it fails."""
    done = (run or _run_kubectl)([*(["--context", context] if context else []), *args], timeout)
    if done.returncode != 0:
        raise DeploymentError(f"kubectl {args[0]} failed: {done.stderr.strip() or done.stdout.strip()}")
    return done.stdout.strip()


def apply_manifests(path: Path, context: str = "", run: Kubectl | None = None) -> str:
    return _kubectl(["apply", "-f", str(path)], context, KUBECTL_TIMEOUT_SECONDS, run)


def _pod_view(pod: dict[str, Any], deployment_id: str, namespace: str, context: str) -> dict[str, Any] | None:
    """A pod in the shape ``deploy.list_deployments`` gives a container; None for another deployment's pod."""
    meta = pod.get("metadata") or {}
    labels = meta.get("labels") or {}
    base = resource_name(deployment_id)
    app = str(labels.get(NAME_LABEL) or "")
    if app != base and not app.startswith(base + "-v"):
        return None
    status = pod.get("status") or {}
    ready = any(c.get("type") == "Ready" and c.get("status") == "True" for c in status.get("conditions") or [])
    phase = str(status.get("phase") or "unknown").lower()
    version = str(labels.get(VERSION_LABEL) or labels.get(LEGACY_VERSION_LABEL) or "")
    ip = status.get("podIP")
    return {
        "deployment_id": deployment_id,
        "container": meta.get("name"),
        "role": labels.get(ROLE_LABEL) or labels.get(LEGACY_ROLE_LABEL) or "replica",
        "model_version": int(version) if version.isdigit() else None,
        "restart_count": sum(int(c.get("restartCount") or 0) for c in status.get("containerStatuses") or []),
        # A pod that runs but fails its readiness probe gets no traffic from the Service: not counted as running.
        "status": ("running" if ready else "unready") if phase == "running" else phase,
        "endpoint": f"http://{ip}:{CONTAINER_PORT}" if ip else None,
        "started_at": status.get("startTime"),
        "target": "kubernetes",
        "namespace": namespace,
        "kube_context": context,
    }


def list_pods(deployment_id: str, namespace: str, context: str = "", run: Kubectl | None = None) -> list[dict[str, Any]]:
    """The pods of a deployment (replicas and rollout candidates), with each pod's IP as its endpoint."""
    if not NAME_PATTERN.match(namespace):
        raise DeploymentError(f"Namespace {namespace!r} is not a valid Kubernetes name")
    out = _kubectl(
        ["get", "pods", "-n", namespace, "-l", f"{PART_OF_LABEL} in ({PART_OF},{LEGACY_PART_OF})", "-o", "json"],
        context,
        LIST_TIMEOUT_SECONDS,
        run,
    )
    try:
        items = json.loads(out or "{}").get("items") or []
    except ValueError as exc:
        raise DeploymentError(f"kubectl get pods did not return JSON: {exc}") from exc
    views = [_pod_view(pod, deployment_id, namespace, context) for pod in items]
    return [v for v in views if v is not None]


def scale(
    deployment_id: str, namespace: str, replicas: int, context: str = "", wait: bool = False, run: Kubectl | None = None
) -> dict[str, Any]:
    """Scale a deployment's replicas (0 stops it, its Service, Secret and image kept; ISS-0551). ``wait`` returns once
    the rollout is ready (``kubectl rollout status``), so the pods can be given the per-user keys at once."""
    if not NAME_PATTERN.match(namespace):
        raise DeploymentError(f"Namespace {namespace!r} is not a valid Kubernetes name")
    target = f"deployment/{resource_name(deployment_id)}"
    out = _kubectl(["scale", target, f"--replicas={replicas}", "-n", namespace], context, KUBECTL_TIMEOUT_SECONDS, run)
    if wait and replicas > 0:
        waited = _kubectl(
            ["rollout", "status", target, "-n", namespace, f"--timeout={ROLLOUT_WAIT_SECONDS}s"],
            context,
            ROLLOUT_WAIT_SECONDS + 10,
            run,
        )
        out = f"{out}\n{waited}"
    return {"deployment_id": deployment_id, "replicas": replicas, "kubectl_output": out}


# ``kubectl logs --prefix``: "[pod/<pod>/<container>] " before each line.
_POD_PREFIX = re.compile(r"^\[pod/([^/\]]+)/[^\]]*\]\s(.*)$", re.S)


def _pod_line(_: str, raw: str) -> LogLine:
    found = _POD_PREFIX.match(raw)
    pod, rest = (found.group(1), found.group(2)) if found else ("", raw)
    return log_line(pod, rest)


def pod_logs(
    deployment_id: str,
    namespace: str,
    context: str = "",
    replica: str | None = None,
    tail: int = DEFAULT_TAIL,
    follow: bool = False,
    stop: threading.Event | None = None,
    popen: Callable[[list[str]], Any] = _spawn_kubectl,
) -> Iterator[LogLine | None]:
    """The output of a Kubernetes deployment's replica pods (``replica`` names one pod) through ``kubectl logs``, the
    last ``tail`` lines of each; with ``follow``, then every new line until ``stop`` is set (``None`` = heartbeat)."""
    if not NAME_PATTERN.match(namespace):
        raise DeploymentError(f"Namespace {namespace!r} is not a valid Kubernetes name")
    if replica and not (len(replica) <= MAX_POD_NAME and POD_NAME_PATTERN.match(replica)):
        raise DeploymentError(f"Replica {replica!r} is not a valid pod name")
    tail = max(1, min(int(tail), MAX_TAIL))
    target = [f"pod/{replica}"] if replica else ["-l", f"{NAME_LABEL}={resource_name(deployment_id)}"]
    args = [
        *([f"--context={context}"] if context else []), "logs", "-n", namespace, *target,
        "--prefix", "--timestamps", f"--tail={tail}", "--max-log-requests=16", *(["-f"] if follow else []),
    ]
    process = popen(args)
    lines = merge_lines(
        [("", process.stdout)], stop or threading.Event(), closers=[process.kill], parse=_pod_line
    )
    if follow:
        yield from lines
        return
    yield from sorted((entry for entry in lines if entry is not None), key=lambda entry: entry["at"] or "")


def start_candidate_kubernetes(
    model_path: str,
    deployment_id: str,
    version: int,
    context_root: Path,
    *,
    namespace: str,
    memory_limit: str,
    cpus: float,
    registry: str,
    kube_context: str,
    api_key: str,
    report: Callable[[float | None, str], None],
    should_stop: Callable[[], bool] = lambda: False,
    builder: Callable[..., tuple[str, Any, Path]] | None = None,
    run: Kubectl | None = None,
) -> dict[str, Any]:
    """Build (and push) the candidate's image and apply its Deployment and Service; returns the URL to forward to."""
    from backend.core.engines.ml.serving.deploy import image_tag

    local_tag = image_tag(deployment_id).rsplit(":", 1)[0] + f":v{version}"
    tag, image, _ = (builder or build_image)(
        model_path, f"{deployment_id}-v{version}", context_root, report, should_stop, tag=local_tag
    )
    reference = _push(image, tag, registry, report, tag=f"v{version}") if registry else tag
    docs = render_manifests(
        deployment_id,
        reference,
        namespace=namespace,
        replicas=1,
        memory_limit=memory_limit,
        cpus=cpus,
        api_key=api_key,
        pull_policy="Always" if registry else "IfNotPresent",
        version=version,
    )
    manifest = write_manifests(docs, context_root / f"{deployment_id}-v{version}.k8s.yaml")
    report(90, f"kubectl apply {manifest.name}")
    applied = apply_manifests(manifest, kube_context, run)
    return {
        "container": resource_name(deployment_id, version),
        "candidate_url": candidate_service_url(deployment_id, version, namespace),
        "image": reference,
        "manifest": str(manifest),
        "kubectl_output": applied,
    }


def stop_candidate_kubernetes(
    deployment_id: str, version: int, namespace: str, kube_context: str = "", run: Kubectl | None = None
) -> dict[str, Any]:
    """Delete a candidate's Deployment, Service and Secret."""
    name = resource_name(deployment_id, version)
    out = _kubectl(
        ["delete", "deployment,service,secret", name, "-n", namespace, "--ignore-not-found"],
        kube_context,
        KUBECTL_TIMEOUT_SECONDS,
        run,
    )
    return {"deployment_id": deployment_id, "removed_containers": [name], "kubectl_output": out}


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
    routing_token: str = "",
    policy: dict[str, Any] | None = None,
    gpu: bool = False,
    gpu_count: int = 1,
    runtime: str = "",
    runtime_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build (and push) the image, write the manifests, and apply them when asked."""
    options: dict[str, Any] = {**({"gpu": True} if gpu else {}), **({"runtime": runtime} if runtime else {})}
    build = builder or partial(build_image, **options)  # a plain CPU build keeps the old call
    tag, image, ctx = build(model_path, deployment_id, context_root, report, should_stop)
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
        routing_token=routing_token,
        policy=policy,
        gpu=gpu_count if gpu else 0,
        runtime=find_runtime(runtime),
        runtime_options=runtime_options,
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
