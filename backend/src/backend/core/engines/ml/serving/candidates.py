"""Rollout candidates: containers serving a newer model version next to a deployment's replicas (d21 Rollout).

The candidate image is built like a deployment's (``serving.build_image``) under its own tag. Its container is labelled
with the deployment id, role ``candidate`` and the registry version, so ``list_deployments`` reports it, ``undeploy``
removes it and the metrics collector files its counters under the candidate version.

The replicas forward their share of requests to the candidate by container name, so both must be on one Docker
network: ``DEPLOY_NETWORK`` when the deployer runs in a container (Compose), otherwise a network per deployment
(``serving.network_name``) that this module creates and connects the running replicas to. Docker is needed; tests fake
the deployer above this module.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.core.engines.ml.serving.deploy import (
    CONTAINER_PORT,
    IMAGE_PREFIX,
    LABEL,
    LEGACY_IMAGE_PREFIX,
    ROLE_LABEL,
    VERSION_LABEL,
    _client,
    _free_port,
    _published_port,
    build_image,
    container_label,
    network_name,
    stack_containers,
    stack_labels,
    wait_healthy,
)

logger = logging.getLogger(__name__)

CANDIDATE_ROLE = "candidate"


def candidate_name(deployment_id: str, version: int) -> str:
    """Container name of a deployment's candidate for one registry version."""
    return f"llm-model-{deployment_id.replace('-', '')[:12]}-v{version}"


def _ensure_network(client: Any, deployment_id: str) -> str:
    """The deployment's own network, created if needed, with every running replica connected."""
    import docker.errors

    name = network_name(deployment_id)
    try:
        network = client.networks.get(name)
    except docker.errors.NotFound:
        network = client.networks.create(name, driver="bridge", labels={LABEL: deployment_id, **stack_labels()})
    for container in stack_containers(client, deployment_id, all=False):
        if container_label(container, ROLE_LABEL) == CANDIDATE_ROLE:
            continue
        joined = (container.attrs.get("NetworkSettings") or {}).get("Networks") or {}
        if name not in joined:
            network.connect(container)
    return name


def start_candidate(
    model_path: str,
    deployment_id: str,
    version: int,
    context_root: Path,
    report: Callable[[float | None, str], None],
    should_stop: Callable[[], bool] = lambda: False,
    memory_limit: str = "2g",
    cpus: float = 2.0,
    bind_address: str = "127.0.0.1",
    api_key: str = "",
    health_timeout: float = 180.0,
) -> dict[str, Any]:
    """Build and start the candidate container; returns its name, the URL replicas forward to and its host endpoint."""
    import docker.errors

    from backend.core.platform.config import settings

    client = _client()
    short = deployment_id.replace("-", "")[:12]
    tag, _, _ = build_image(
        model_path,
        f"{deployment_id}-v{version}",
        context_root,
        report,
        should_stop,
        tag=f"{IMAGE_PREFIX}{short}:v{version}",
    )
    shared = settings.DEPLOY_NETWORK
    network = shared or _ensure_network(client, deployment_id)
    name = candidate_name(deployment_id, version)
    try:
        client.containers.get(name).remove(force=True)
    except docker.errors.DockerException as exc:  # usually NotFound: no earlier candidate to replace
        logger.debug("No old candidate %s to remove: %s", name, exc)
    port = None if shared else _free_port(None, bind_address)
    report(80, f"Starting candidate container {name}")
    container = client.containers.run(
        tag,
        detach=True,
        name=name,
        network=network,
        ports={f"{CONTAINER_PORT}/tcp": (bind_address, port)},
        labels={LABEL: deployment_id, ROLE_LABEL: CANDIDATE_ROLE, VERSION_LABEL: str(version), **stack_labels()},
        mem_limit=memory_limit,
        nano_cpus=int(cpus * 1e9),
        environment={"NUM_THREADS": str(max(1, int(cpus))), **({"API_KEY": api_key} if api_key else {})},
        restart_policy={"Name": "unless-stopped"},
    )
    host_port = port or _published_port(container)
    probe = f"http://{name}:{CONTAINER_PORT}" if shared else f"http://localhost:{host_port}"
    report(90, "Waiting for the candidate to become healthy")
    wait_healthy([container], [probe], health_timeout, should_stop)
    return {
        "container": name,
        "candidate_url": f"http://{name}:{CONTAINER_PORT}",
        "endpoint": f"http://localhost:{host_port}",
        "image": tag,
    }


def stop_candidate(deployment_id: str, version: int | None = None) -> dict[str, Any]:
    """Remove the deployment's candidate containers (of one version, or all)."""
    import docker.errors

    client = _client()
    removed = []
    for container in stack_containers(client, deployment_id):
        if container_label(container, ROLE_LABEL) != CANDIDATE_ROLE:
            continue
        if version is not None and container_label(container, VERSION_LABEL) != str(version):
            continue
        container.remove(force=True)
        removed.append(container.name)
    if version is not None and removed:  # the candidate's image goes with it (ISS-0267)
        short = deployment_id.replace("-", "")[:12]
        for prefix in (IMAGE_PREFIX, LEGACY_IMAGE_PREFIX):  # a candidate started before the rename has the old name
            try:
                client.images.remove(f"{prefix}{short}:v{version}")
            except docker.errors.DockerException as exc:  # best effort: still used by another container, or gone
                logger.info("Candidate image %s%s:v%s not removed: %s", prefix, short, version, exc)
    return {"deployment_id": deployment_id, "removed_containers": removed}
