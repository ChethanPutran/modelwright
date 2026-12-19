"""Ship area of the demo (opt-in, needs Docker): run a train-and-deploy pipeline, register the model, send the
container real requests and let the collector record them.

Everything here is made by the platform's own code paths: the run is a pipeline execution of the orchestrator, the
model image is built by the deployer, the metrics come from the container's own counters. Nothing is invented, so this
step needs a Docker daemon and several minutes (the first image build downloads torch).
"""

from __future__ import annotations

import asyncio
import base64
import itertools
import json
import logging
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from backend.core.features.deployment.deployments import Deployments
from backend.core.features.evaluation.reports import EvaluationReports
from backend.core.features.monitoring import MetricsCollector, MonitoringService, get_monitoring_store
from backend.core.features.monitoring.drift import MIN_PREDICTIONS
from backend.core.features.registry.store import get_registry_store
from backend.core.features.workspace.store import get_workspace_store
from backend.dependencies.controller import get_orchestrator
from backend.seed.context import MODEL_NAME, SeedContext
from backend.seed.project import DEPLOY_PIPELINE
from backend.seed.rollout import seed_rollout
from backend.seed.runs import run_document, step

logger = logging.getLogger(__name__)

PIPELINE_NAME = DEPLOY_PIPELINE
IMAGES_PER_CLASS = 20
TRAFFIC_REQUESTS = MIN_PREDICTIONS + 20  # above the minimum a drift score needs
REQUEST_TIMEOUT_SECONDS = 60
COLUMN_GAP = 260
DEPLOY_SETTINGS = {
    "serving_framework": "docker",
    "replicas": 1,
    "require_api_key": False,
    "cpus": 1.0,
    "memory_limit": "2g",
}


def train_and_deploy_document(base: dict[str, Any]) -> dict[str, Any]:
    """The sample pipeline's steps plus a deployment step fed by the training step."""
    nodes = [dict(n) for n in base["nodes"]]
    training = next(n for n in nodes if n["type"] == "training")
    deploy = {
        "id": "deployment-demo",
        "type": "deployment",
        "name": "Deployment",
        "settings": dict(DEPLOY_SETTINGS),
        "position": {"x": float(len(nodes) * COLUMN_GAP), "y": 0.0},
    }
    edges = [dict(e) for e in base["edges"]] + [{"source": training["id"], "target": deploy["id"]}]
    return {"nodes": [*nodes, deploy], "edges": edges}


def _images(dataset_path: str) -> list[bytes]:
    """A few pictures of every class folder, interleaved so the traffic mixes the classes."""
    per_class = [
        [f.read_bytes() for f in sorted(d.iterdir())[:IMAGES_PER_CLASS] if f.is_file()]
        for d in sorted(Path(dataset_path).iterdir())
        if d.is_dir()
    ]
    return [image for group in zip(*per_class, strict=False) for image in group]


def _predict(endpoint: str, image: bytes) -> None:
    body = json.dumps({"images": [base64.b64encode(image).decode()], "top_k": 1}).encode()
    request = urllib.request.Request(
        f"{endpoint}/predict", data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:  # a model container we started
        response.read()


async def _send_traffic(endpoint: str, dataset_path: str) -> int:
    """TRAFFIC_REQUESTS predictions, cycling through the pictures (enough for a drift score)."""
    images = await asyncio.to_thread(_images, dataset_path)
    sent = 0
    for image in itertools.islice(itertools.cycle(images), TRAFFIC_REQUESTS if images else 0):
        try:
            await asyncio.to_thread(_predict, endpoint, image)
            sent += 1
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            logger.warning("A demo request to %s failed: %s", endpoint, exc)
    return sent


async def seed_deployment(ctx: SeedContext) -> str:
    """Train, evaluate and deploy the demo model, register it, send traffic and collect metrics; returns the
    deployment id."""
    workspace = get_workspace_store()
    base = (await workspace.get_definition(ctx.project_id, ctx.pipeline_id))["document"]
    document = train_and_deploy_document(base)
    saved = await workspace.create_definition(ctx.project_id, PIPELINE_NAME, document, ctx.actor)
    ctx.count("pipelines")
    orchestrator = get_orchestrator()  # started by the app's lifespan (``runner.seed_demo``)
    execution_id, snapshot = await run_document(orchestrator, ctx, PIPELINE_NAME, document, saved["id"])
    training, deploy = step(snapshot, "model_training"), step(snapshot, "model_deployment")
    await _register(ctx, training, execution_id)
    deployment_id = str(deploy["job_id"])
    await _collect(ctx, orchestrator, str(deploy["outputs"]["endpoint"]), deployment_id)
    await seed_rollout(ctx, orchestrator, deployment_id)
    return deployment_id


async def _register(ctx: SeedContext, training: dict[str, Any], execution_id: str) -> None:
    registry = get_registry_store()
    if MODEL_NAME not in {m["name"] for m in await registry.list_models(ctx.project_id)}:  # the activity areas made it
        await registry.create_model(
            ctx.project_id, MODEL_NAME, "image_classification", "Demo model trained on the shapes dataset", ctx.user_id
        )
        ctx.count("registered_models")
    await registry.add_version(
        ctx.project_id,
        MODEL_NAME,
        str(training["outputs"]["model_path"]),
        stage="production",
        description="Trained and deployed by the demo",
        execution_id=execution_id,
        node_id=str(training["node_id"]),
        created_by=ctx.user_id,
    )
    ctx.count("model_versions")


async def _collect(ctx: SeedContext, orchestrator: Any, endpoint: str, deployment_id: str) -> None:
    """Scrape once (the baseline), send traffic, scrape again: the second scrape files the requests as buckets."""
    run_store = orchestrator.run_store
    registry = get_registry_store()
    deployments = Deployments(run_store, registry)
    monitoring = get_monitoring_store()
    reports = EvaluationReports(run_store, registry)
    collector = MetricsCollector(deployments, reports, monitoring)
    await collector.collect_once()
    sent = await _send_traffic(endpoint, str(ctx.dataset["path"]))
    await collector.collect_once()
    ctx.count("predict_requests", sent)
    rules = await MonitoringService(monitoring, deployments, reports).rules(ctx.project_id, deployment_id)
    ctx.count("alert_rules", len(rules))
