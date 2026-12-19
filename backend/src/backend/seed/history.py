"""Run history of the demo: real pipeline runs of the shapes model, started through the API and run by the orchestrator.

Each run trains the small shapes CNN on the CPU (seconds), so every step snapshot, metric series, log line, placement
and resource peak is what the platform recorded for that run. The history has

- a failed run (its training step is pointed at one class folder, so the trainer explains it has a single class),
- a stopped run (stopped through the API after a few epochs, so the graph trainer keeps its checkpoint for the
  Checkpoints screen),
- a completed run of a longer pipeline that also quantizes the model and scores the dataset (batch inference),
- three completed runs of the demo pipeline with different settings, the newest, so Compare opens on them.

``runner`` calls them in that order, with the model registry (and its export run) after the longer run.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.seed.client import SeedApiError, SeedClient
from backend.seed.context import SeedContext

logger = logging.getLogger(__name__)

RUN_TIMEOUT_SECONDS = 600.0
STOP_AFTER_EPOCHS = 3  # epochs of the long training run done (and checkpointed) before it is stopped
LONG_RUN = {"num_epochs": 100, "max_steps": 100_000, "early_stopping_patience": 0}
FINISHED = {"completed", "failed", "cancelled", "interrupted"}
COLUMN_GAP = 260.0
FULL_PIPELINE = "Shapes: train, quantize and score"
FAILING_PIPELINE = "Shapes: one class only"
LONG_PIPELINE = "Shapes: long training"
# Settings of the demo pipeline's three runs: the baseline, then two changes compared on the Compare screen.
BASE_RUNS: tuple[dict[str, Any], ...] = (
    {"num_epochs": 3, "learning_rate": 0.0005},
    {"num_epochs": 5, "learning_rate": 0.001},
    {"num_epochs": 5, "learning_rate": 0.002, "batch_size": "16"},
)
FULL_RUN = {"num_epochs": 6, "learning_rate": 0.001}


@dataclass
class RunHistory:
    """The execution ids the other areas build on."""

    completed: list[str] = field(default_factory=list)
    full: str | None = None
    failed: str | None = None
    stopped: str | None = None
    model_paths: dict[str, str] = field(default_factory=dict)  # execution id -> trained model folder


def _node(document: dict[str, Any], node_type: str) -> dict[str, Any]:
    node: dict[str, Any] = next(n for n in document["nodes"] if n["type"] == node_type)
    return node


def _with_training(document: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    """A copy of ``document`` with the training step's settings changed."""
    out = copy.deepcopy(document)
    _node(out, "training")["settings"].update(changes)
    return out


def full_document(base: dict[str, Any], dataset_path: str) -> dict[str, Any]:
    """The demo pipeline plus int8 quantization and batch inference over the dataset, both fed by training."""
    out = _with_training(base, FULL_RUN)
    training = _node(out, "training")["id"]
    column = len(out["nodes"])
    extra = [
        ("optimization-demo", "optimization", "Int8 quantize", {"optimization_type": "quantization"}),
        ("batch_inference-demo", "batch_inference", "Score the dataset", {"dataset_path": dataset_path, "max_rows": 0}),
    ]
    for i, (node_id, node_type, name, settings_) in enumerate(extra):
        out["nodes"].append(
            {
                "id": node_id,
                "type": node_type,
                "name": name,
                "settings": settings_,
                "position": {"x": COLUMN_GAP * column, "y": 160.0 * i},
            }
        )
        out["edges"].append({"source": training, "target": node_id})
    return out


async def _save(client: SeedClient, name: str, document: dict[str, Any]) -> dict[str, Any]:
    return dict(await client.post("/pipelines/definitions", {"name": name, "document": document}))


async def _update(client: SeedClient, saved: dict[str, Any], document: dict[str, Any]) -> dict[str, Any]:
    body = {"name": saved["name"], "document": document, "base_revision": saved["revision"]}
    return dict(await client.put(f"/pipelines/definitions/{saved['id']}", body))


async def _start(client: SeedClient, pipeline_id: str) -> str:
    started = await client.post("/pipelines/execute", {"pipeline_id": pipeline_id, "user_id": "demo-seed"})
    return str(started["execution_id"])


async def wait_for_run(client: SeedClient, execution_id: str, timeout: float = RUN_TIMEOUT_SECONDS) -> dict[str, Any]:
    """The run once it has ended (completed, failed, cancelled or interrupted)."""
    return dict(
        await client.wait_for(f"/pipelines/executions/{execution_id}", lambda run: run["status"] in FINISHED, timeout)
    )


async def _finish(client: SeedClient, execution_id: str) -> dict[str, Any]:
    return await wait_for_run(client, execution_id)


async def _run(client: SeedClient, ctx: SeedContext, pipeline_id: str, expect: str) -> dict[str, Any]:
    """Start the saved pipeline, wait for it and check it ended as expected."""
    execution_id = await _start(client, pipeline_id)
    run = await _finish(client, execution_id)
    if run["status"] != expect:
        errors = "; ".join(f"{s['name']}: {s['error']}" for s in run.get("steps") or [] if s.get("error"))
        raise SeedApiError(f"Demo run {execution_id} ended {run['status']}, expected {expect}: {errors or 'no error'}")
    ctx.count(f"runs_{expect}")
    return run


def _model_path(run: dict[str, Any]) -> str:
    step = next(s for s in run["steps"] if s["type"] == "model_training")
    return str(step["outputs"]["model_path"])


async def _stopped_run(client: SeedClient, ctx: SeedContext, pipeline_id: str) -> str:
    """Start the long run, stop it once training has made some progress, and wait for it to end."""
    execution_id = await _start(client, pipeline_id)

    def training_progressed(run: dict[str, Any]) -> bool:
        if run["status"] in FINISHED:
            return True
        step = next((s for s in run.get("steps") or [] if s["type"] == "model_training"), None)
        return bool(step and step["status"] == "running" and (step.get("epoch") or 0) > STOP_AFTER_EPOCHS)

    await client.wait_for(f"/pipelines/executions/{execution_id}", training_progressed, RUN_TIMEOUT_SECONDS, 0.5)
    await client.post(f"/pipelines/executions/{execution_id}/stop")
    run = await _finish(client, execution_id)
    if run["status"] != "cancelled":
        raise SeedApiError(f"The demo's long run {execution_id} ended {run['status']}, expected it to be stopped")
    ctx.count("runs_stopped")
    return execution_id


async def _base(client: SeedClient, ctx: SeedContext) -> dict[str, Any]:
    return dict(await client.get(f"/pipelines/definitions/{ctx.pipeline_id}"))


async def seed_problem_runs(client: SeedClient, ctx: SeedContext, history: RunHistory) -> None:
    """The failed run and the stopped run."""
    base = (await _base(client, ctx))["document"]
    dataset_path = str(ctx.dataset["path"])
    one_class = str(next(p for p in sorted(Path(dataset_path).iterdir()) if p.is_dir()))
    failing = await _save(client, FAILING_PIPELINE, _with_training(base, {"dataset_path": one_class}))
    ctx.count("pipelines")
    history.failed = (await _run(client, ctx, failing["id"], "failed"))["execution_id"]

    long = await _save(client, LONG_PIPELINE, _with_training(base, LONG_RUN))
    ctx.count("pipelines")
    history.stopped = await _stopped_run(client, ctx, long["id"])


async def seed_full_run(client: SeedClient, ctx: SeedContext, history: RunHistory) -> None:
    """The longer pipeline: train, evaluate, quantize and score the dataset."""
    base = (await _base(client, ctx))["document"]
    full = await _save(client, FULL_PIPELINE, full_document(base, str(ctx.dataset["path"])))
    ctx.count("pipelines")
    run = await _run(client, ctx, full["id"], "completed")
    history.full = run["execution_id"]
    history.model_paths[run["execution_id"]] = _model_path(run)


async def seed_base_runs(client: SeedClient, ctx: SeedContext, history: RunHistory) -> None:
    """Three runs of the demo pipeline with different settings; the newest runs, so Compare opens on them."""
    saved = await _base(client, ctx)
    base = saved["document"]
    for changes in BASE_RUNS:
        saved = await _update(client, saved, _with_training(base, changes))
        run = await _run(client, ctx, ctx.pipeline_id, "completed")
        history.completed.append(run["execution_id"])
        history.model_paths[run["execution_id"]] = _model_path(run)
    logger.info("Demo runs made: %s", ctx.created)
