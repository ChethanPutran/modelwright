"""Deploy runner: the only process that talks to Docker (ISS-0028, d17).

The Docker socket is root-equivalent on the host. With ``DEPLOY_RUNNER_URL`` set, the API and the pipeline workers
hold no socket; they ask this runner, which can only:

* build the platform's model-server image from a model folder under ``RUNTIME_PATH`` and run it (local target),
* build it and write Kubernetes manifests (kubernetes target),
* list and remove containers labelled ``modelwright.deployment`` (or ``llm-platform.deployment``, from before the
  rename), start and stop rollout candidates, and upgrade an
  older deployment's replicas in place (ISS-0165),
* list a Kubernetes deployment's pods, and scale it (Stop and Start), with ``kubectl``,
* make the platform's calls to its model servers (``/metrics``, ``/_routing``, ``/health``, 'Try it'): in Compose
  only the runner shares the ``models`` network with them. The caller names a deployment and a container; the runner
  finds that container among the ones it labelled (or the deployment's pods) and calls only model server routes
  (``model_http.MODEL_SERVER_PATHS``), so it cannot be used to reach other addresses.
* run a custom Model Studio component's test in a hardened, throw-away container (``POST /custom-tests``, ISS-0122)
  of the image its own ``CUSTOM_CODE_IMAGE`` names.

Every request needs ``Authorization: Bearer <DEPLOY_RUNNER_TOKEN>``. Start it with:

    python -m backend.core.features.deployment.runner --host 127.0.0.1 --port 8100

Deploy requests stream newline-delimited JSON: ``{"progress": p, "message": m}`` lines, then ``{"result": {...}}``
or ``{"error": "..."}``.
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import logging
import os
import queue
import re
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.core.engines.model_studio.custom_sandbox import ContainerTestRequest
from backend.core.tenancy.projects import DEFAULT_PROJECT, PROJECT_FOLDER_RE

logger = logging.getLogger(__name__)

DEPLOYMENT_ID = re.compile(r"^[0-9a-fA-F-]{8,64}$")
# The build context goes to the folder of the request's project (ISS-0416).
PROJECT_ID_PATTERN = f"^(?:{PROJECT_FOLDER_RE.pattern})$"


class DeployRequest(BaseModel):
    model_path: str
    deployment_id: str
    project_id: str = Field(default=DEFAULT_PROJECT, pattern=PROJECT_ID_PATTERN)
    replicas: int = Field(default=1, ge=1, le=8)
    host_port: int | None = Field(default=None, ge=1024, le=65535)
    memory_limit: str = Field(default="2g", pattern=r"^\d+(\.\d+)?[kmgKMG]?[bB]?$")
    cpus: float = Field(default=2.0, gt=0, le=64)
    bind_address: Literal["127.0.0.1", "0.0.0.0"] = "127.0.0.1"
    api_key: str = ""
    routing_token: str = ""
    policy: dict[str, Any] = Field(default_factory=dict)  # serving limits and keys (serving/config.py serving_policy)
    gpu: bool = False
    gpu_count: int = Field(default=1, ge=1, le=8)
    gpu_device_ids: str = Field(default="", pattern=r"^(\d+(,\d+)*)?$")
    runtime: str = Field(default="", pattern=r"^[a-z0-9_-]{0,64}$")  # a plugin's server (serving/runtimes.py)
    runtime_options: dict[str, Any] = Field(default_factory=dict)


class CandidateRequest(BaseModel):
    model_path: str
    deployment_id: str
    project_id: str = Field(default=DEFAULT_PROJECT, pattern=PROJECT_ID_PATTERN)
    version: int = Field(ge=1)
    memory_limit: str = Field(default="2g", pattern=r"^\d+(\.\d+)?[kmgKMG]?[bB]?$")
    cpus: float = Field(default=2.0, gt=0, le=64)
    bind_address: Literal["127.0.0.1", "0.0.0.0"] = "127.0.0.1"
    api_key: str = ""
    # A Kubernetes deployment's candidate (kubernetes.start_candidate_kubernetes)
    target: Literal["docker", "kubernetes"] = "docker"
    namespace: str = "default"
    registry: str = ""
    kube_context: str = ""


class UpgradeRequest(BaseModel):
    model_path: str
    deployment_id: str
    project_id: str = Field(default=DEFAULT_PROJECT, pattern=PROJECT_ID_PATTERN)
    routing_token: str = Field(min_length=16)
    api_key: str = ""


class ModelCallRequest(BaseModel):
    """One call to a model server on the API's behalf (``model_http``)."""

    container: str = Field(min_length=1, max_length=253)
    namespace: str = ""
    kube_context: str = ""
    method: Literal["GET", "PUT", "POST"] = "GET"
    path: str
    headers: dict[str, str] = Field(default_factory=dict)
    body: str | None = None
    timeout: float = Field(default=10.0, gt=0, le=120)


class KubernetesRequest(DeployRequest):
    namespace: str = "default"
    service_type: Literal["ClusterIP", "NodePort", "LoadBalancer"] = "ClusterIP"
    registry: str = ""
    apply: bool = False
    kube_context: str = ""


def _settings() -> Any:
    from backend.core.platform.config import settings

    return settings


def _require_token(authorization: str = Header(default="")) -> None:
    token = _settings().DEPLOY_RUNNER_TOKEN
    supplied = authorization.removeprefix("Bearer ").strip()
    if not token or not hmac.compare_digest(supplied.encode(), token.encode()):
        raise HTTPException(status_code=401, detail="Missing or wrong runner token")


def _check(req: DeployRequest | CandidateRequest | UpgradeRequest) -> Path:
    """The model must lie under the runtime folder; returns the build-context root."""
    settings = _settings()
    if not DEPLOYMENT_ID.match(req.deployment_id):
        raise HTTPException(status_code=422, detail="Invalid deployment id")
    root = os.path.realpath(settings.RUNTIME_PATH)
    model = os.path.realpath(req.model_path)  # follows symlinks, so a link cannot point outside
    if not model.startswith(root + os.sep):
        raise HTTPException(status_code=422, detail=f"Model must be an existing folder under {root}")
    if not os.path.isdir(model):
        raise HTTPException(status_code=422, detail=f"Model must be an existing folder under {root}")
    from backend.core.features.deployment.deployer import deployment_root

    return deployment_root(req.project_id)


def _stream(work: Callable[[Callable[[float | None, str], None]], dict[str, Any]]) -> Iterator[bytes]:
    """Run ``work`` in a thread and yield its progress, then its result, as JSON lines."""
    lines: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def run() -> None:
        try:
            result = work(lambda p, m: lines.put({"progress": p, "message": m}))
            lines.put({"result": result})
        except Exception as exc:  # reported to the caller, who fails the pipeline step
            logger.exception("Runner job failed")
            lines.put({"error": str(exc)})
        finally:
            lines.put(None)

    threading.Thread(target=run, daemon=True).start()
    while (line := lines.get()) is not None:
        yield (json.dumps(line, default=str) + "\n").encode()


app = FastAPI(title="Deploy runner", dependencies=[Depends(_require_token)])


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/deploy")
async def deploy(req: DeployRequest) -> StreamingResponse:
    from backend.core.engines.ml.serving.deploy import deploy_model
    from backend.core.features.plugins import ensure_plugins_loaded

    ensure_plugins_loaded()  # a model assembled from components is served with the plugin's code
    context_root = _check(req)
    return StreamingResponse(
        _stream(
            lambda report: deploy_model(
                req.model_path,
                req.deployment_id,
                context_root,
                replicas=req.replicas,
                host_port=req.host_port,
                memory_limit=req.memory_limit,
                cpus=req.cpus,
                report=report,
                bind_address=req.bind_address,
                api_key=req.api_key,
                routing_token=req.routing_token,
                policy=req.policy or None,
                gpu=req.gpu,
                gpu_count=req.gpu_count,
                gpu_device_ids=req.gpu_device_ids,
                runtime=req.runtime,
                runtime_options=req.runtime_options,
            )
        ),
        media_type="application/x-ndjson",
    )


@app.post("/candidates")
async def candidate(req: CandidateRequest) -> StreamingResponse:
    """Build and start a rollout candidate next to a deployment's replicas (serving_candidates.py)."""
    from backend.core.engines.ml.serving.candidates import start_candidate
    from backend.core.features.deployment.kubernetes import start_candidate_kubernetes

    context_root = _check(req)
    if req.target == "kubernetes":
        return StreamingResponse(
            _stream(
                lambda report: start_candidate_kubernetes(
                    req.model_path,
                    req.deployment_id,
                    req.version,
                    context_root,
                    namespace=req.namespace,
                    memory_limit=req.memory_limit,
                    cpus=req.cpus,
                    registry=req.registry,
                    kube_context=req.kube_context,
                    api_key=req.api_key,
                    report=report,
                )
            ),
            media_type="application/x-ndjson",
        )
    return StreamingResponse(
        _stream(
            lambda report: start_candidate(
                req.model_path,
                req.deployment_id,
                req.version,
                context_root,
                report=report,
                memory_limit=req.memory_limit,
                cpus=req.cpus,
                bind_address=req.bind_address,
                api_key=req.api_key,
            )
        ),
        media_type="application/x-ndjson",
    )


@app.delete("/deployments/{deployment_id}/candidates")
async def remove_candidates(
    deployment_id: str, version: int | None = None, namespace: str = "", kube_context: str = ""
) -> dict[str, Any]:
    from backend.core.features.deployment.deployer import LocalDeployer

    if not DEPLOYMENT_ID.match(deployment_id):
        raise HTTPException(status_code=422, detail="Invalid deployment id")
    removed: dict[str, Any] = await _deployment_call(
        LocalDeployer().stop_candidate, deployment_id, version, namespace=namespace, kube_context=kube_context
    )
    return removed


async def _deployment_call(work: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run a deployer operation in a thread; its DeploymentError is the caller's 422."""
    from backend.core.engines.ml.serving.deploy import DeploymentError

    try:
        return await asyncio.to_thread(work, *args, **kwargs)
    except DeploymentError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/deployments/{deployment_id}/upgrade")
async def upgrade(deployment_id: str, req: UpgradeRequest) -> StreamingResponse:
    """Rebuild an older deployment's image and recreate its replicas with a routing token (deploy.upgrade_replicas)."""
    from backend.core.engines.ml.serving.deploy import upgrade_replicas

    if deployment_id != req.deployment_id:
        raise HTTPException(status_code=422, detail="The deployment id of the path and the body differ")
    context_root = _check(req)
    return StreamingResponse(
        _stream(
            lambda report: upgrade_replicas(
                req.model_path,
                req.deployment_id,
                context_root,
                routing_token=req.routing_token,
                api_key=req.api_key,
                report=report,
            )
        ),
        media_type="application/x-ndjson",
    )


@app.get("/deployments/{deployment_id}/pods")
async def pods(deployment_id: str, namespace: str, kube_context: str = "") -> list[dict[str, Any]]:
    from backend.core.features.deployment.kubernetes import list_pods

    if not DEPLOYMENT_ID.match(deployment_id):
        raise HTTPException(status_code=422, detail="Invalid deployment id")
    found: list[dict[str, Any]] = await _deployment_call(list_pods, deployment_id, namespace, kube_context)
    return found


class ScaleRequest(BaseModel):
    """Scale a Kubernetes deployment's replicas: 0 stops it, more starts it again (ISS-0551)."""

    namespace: str = Field(min_length=1, max_length=63)
    kube_context: str = ""
    replicas: int = Field(ge=0, le=8)
    wait: bool = False


@app.post("/deployments/{deployment_id}/scale")
async def scale(deployment_id: str, req: ScaleRequest) -> dict[str, Any]:
    from backend.core.features.deployment.kubernetes import scale as scale_deployment

    if not DEPLOYMENT_ID.match(deployment_id):
        raise HTTPException(status_code=422, detail="Invalid deployment id")
    scaled: dict[str, Any] = await _deployment_call(
        scale_deployment, deployment_id, req.namespace, req.replicas, req.kube_context, req.wait
    )
    return scaled


@app.get("/deployments/{deployment_id}/logs")
def logs(
    deployment_id: str,
    target: Literal["docker", "kubernetes"] = "docker",
    namespace: str = "default",
    kube_context: str = "",
    replica: str | None = None,
    tail: int = 200,
    follow: bool = False,
) -> StreamingResponse:
    """The model servers' output as JSON lines (``{}`` = heartbeat, so the API notices a closed stream); the
    API's ``Deployer.logs`` reads it (D26 §4). The stream stops when the API closes the connection."""
    from backend.core.features.deployment.deployer import LocalDeployer

    if not DEPLOYMENT_ID.match(deployment_id):
        raise HTTPException(status_code=422, detail="Invalid deployment id")
    stop = threading.Event()
    kubernetes = {"namespace": namespace, "kube_context": kube_context} if target == "kubernetes" else None
    lines = LocalDeployer().logs(deployment_id, kubernetes, replica, tail, follow, stop)

    def frames() -> Iterator[bytes]:
        try:
            for entry in lines:
                yield (json.dumps(entry or {}, default=str) + "\n").encode()
        finally:
            stop.set()

    return StreamingResponse(frames(), media_type="application/x-ndjson")


@app.post("/deployments/{deployment_id}/call")
async def call(deployment_id: str, req: ModelCallRequest) -> dict[str, Any]:
    """Call one of the deployment's model servers; the answer carries the server's status code and body."""
    from backend.core.engines.ml.serving.deploy import list_deployments
    from backend.core.features.deployment.kubernetes import list_pods
    from backend.core.features.deployment.model_http import ModelServerUnreachableError, call_direct, check_call

    if not DEPLOYMENT_ID.match(deployment_id):
        raise HTTPException(status_code=422, detail="Invalid deployment id")
    try:
        check_call(req.method, req.path)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if req.namespace:
        known = await _deployment_call(list_pods, deployment_id, req.namespace, req.kube_context)
    else:
        known = await _deployment_call(list_deployments)
    container = next(
        (c for c in known if c.get("deployment_id") == deployment_id and c.get("container") == req.container), None
    )
    if container is None:
        raise HTTPException(status_code=404, detail=f"{req.container} is not a container of deployment {deployment_id}")
    body = req.body.encode("utf-8") if req.body is not None else None
    try:
        answer = await asyncio.to_thread(call_direct, container, req.method, req.path, body, req.headers, req.timeout)
    except ModelServerUnreachableError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return answer.as_dict()


@app.post("/kubernetes")
async def kubernetes(req: KubernetesRequest) -> StreamingResponse:
    from backend.core.features.deployment.kubernetes import deploy_kubernetes

    context_root = _check(req)
    return StreamingResponse(
        _stream(
            lambda report: deploy_kubernetes(
                req.model_path,
                req.deployment_id,
                context_root,
                namespace=req.namespace,
                replicas=req.replicas,
                memory_limit=req.memory_limit,
                cpus=req.cpus,
                service_type=req.service_type,
                registry=req.registry,
                apply=req.apply,
                kube_context=req.kube_context,
                api_key=req.api_key,
                routing_token=req.routing_token,
                policy=req.policy or None,
                gpu=req.gpu,
                gpu_count=req.gpu_count,
                runtime=req.runtime,
                runtime_options=req.runtime_options,
                report=report,
            )
        ),
        media_type="application/x-ndjson",
    )


@app.get("/deployments")
async def deployments() -> list[dict[str, Any]]:
    from backend.core.engines.ml.serving.deploy import list_deployments

    return await asyncio.to_thread(list_deployments)


@app.delete("/deployments/{deployment_id}")
async def remove(deployment_id: str, remove_image: bool = False) -> dict[str, Any]:
    from backend.core.engines.ml.serving.deploy import undeploy

    if not DEPLOYMENT_ID.match(deployment_id):
        raise HTTPException(status_code=422, detail="Invalid deployment id")
    return await asyncio.to_thread(undeploy, deployment_id, remove_image)


@app.post("/deployments/{deployment_id}/restart")
async def restart(deployment_id: str) -> dict[str, Any]:
    from backend.core.engines.ml.serving.deploy import restart

    if not DEPLOYMENT_ID.match(deployment_id):
        raise HTTPException(status_code=422, detail="Invalid deployment id")
    return await asyncio.to_thread(restart, deployment_id)


@app.post("/deployments/{deployment_id}/stop")
async def stop(deployment_id: str) -> dict[str, Any]:
    from backend.core.engines.ml.serving.deploy import stop_containers

    if not DEPLOYMENT_ID.match(deployment_id):
        raise HTTPException(status_code=422, detail="Invalid deployment id")
    return await asyncio.to_thread(stop_containers, deployment_id)


@app.post("/deployments/{deployment_id}/start")
async def start(deployment_id: str) -> dict[str, Any]:
    from backend.core.engines.ml.serving.deploy import start_containers

    if not DEPLOYMENT_ID.match(deployment_id):
        raise HTTPException(status_code=422, detail="Invalid deployment id")
    return await asyncio.to_thread(start_containers, deployment_id)


@app.post("/custom-tests")
async def custom_test(req: ContainerTestRequest) -> dict[str, Any]:
    """One custom component test in a T1 container; 503 when Docker or the image is not available here."""
    from backend.core.engines.model_studio.custom_sandbox import CustomCodeSandboxError, run_locally

    try:
        return await asyncio.to_thread(run_locally, req.test, req.timeout_seconds, _settings().CUSTOM_CODE_IMAGE)
    except CustomCodeSandboxError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Deploy runner: owns the Docker socket for model deployments")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    args = parser.parse_args(argv)
    if not _settings().DEPLOY_RUNNER_TOKEN:
        raise SystemExit("Set DEPLOY_RUNNER_TOKEN (a long random string shared with the API) before starting")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
