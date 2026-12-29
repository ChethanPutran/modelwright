"""Run screens (d21 "Runs", "Lineage", "FailedRun", "Checkpoints"): one run's detail, reproducibility record,
comparison, audit bundle, failure analysis and checkpoints, built from the orchestrator and the run store.

The views are computed in ``core/pipeline/engine/run_insights.py``; these routes find the run, keep it in the request's
project (a run of another project is a 404, as an unknown one) and validate the answer against the screen contracts.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi import Request as HttpRequest
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from backend.api.routes.datasets import get_dataset_controller
from backend.api.routes.pipeline import _execution_in_project
from backend.api.schemas.checkpoints import CheckpointList, CheckpointPromoteRequest
from backend.api.schemas.common import ModelVersionSummary
from backend.api.schemas.run_failures import FailureAnalysis
from backend.api.schemas.runs import RunComparison, RunDetail, RunDiff, RunPictures, RunRecord, RunViews
from backend.api.schemas.step_resources import StepResourceUsage
from backend.controllers.pipeline_controller import PipelineController
from backend.controllers.recipe_controller import get_recipe_controller
from backend.core.engines.ml.runtime.pictures import list_pictures, list_sounds
from backend.core.features.checkpoints.promote import (
    CheckpointNotFoundError,
    CheckpointPromoteError,
    CheckpointStoreError,
    promote_checkpoint,
)
from backend.core.features.checkpoints.service import CheckpointService
from backend.core.features.checkpoints.sweep import project_used_bytes
from backend.core.features.registry.service import ModelRegistry
from backend.core.features.registry.store import RegistryNotFoundError
from backend.core.pipeline.engine import run_diff, run_insights
from backend.core.pipeline.engine.artifact_resolver import allowed_input_roots
from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.pipeline.engine.viewers import MEDIA_TYPES, VIEWERS, ViewerError, resolve_file, view_files
from backend.core.pipeline.step_resources import StepResourceStore, step_usage
from backend.core.platform.config import settings
from backend.core.tenancy.identity.auth import current_principal, current_project
from backend.dependencies.controller import get_pipeline_controller
from backend.dependencies.ship import get_model_registry, get_run_store
from backend.dependencies.training import get_checkpoint_service, get_resource_store

router = APIRouter(prefix="/pipelines", tags=["runs"], dependencies=[Depends(_execution_in_project)])

LATEST = "latest"
HISTORY_LIMIT = 200  # runs searched for the previous run of a pipeline and for 'latest'
DEFAULT_TOLERANCE = 0.005


def _orchestrator(controller: PipelineController) -> PipelineOrchestrator:
    orchestrator: PipelineOrchestrator = controller.orchestrator
    return orchestrator


async def _run(execution_id: str, project_id: str, controller: PipelineController) -> dict[str, Any]:
    """The run's snapshot in the request's project; 404 for an unknown run or one of another project."""
    snapshot = await _orchestrator(controller).execution_snapshot(execution_id)
    if snapshot is None or str(snapshot.get("project_id") or "default") != project_id:
        raise HTTPException(status_code=404, detail=f"Execution {execution_id} not found")
    return snapshot


async def _history(project_id: str, controller: PipelineController) -> list[dict[str, Any]]:
    return await _orchestrator(controller).list_executions_with_history(limit=HISTORY_LIMIT, project_id=project_id)


def _in_allowed_roots(path: str) -> bool:
    real = os.path.realpath(path)
    return any(real.startswith(str(root).rstrip(os.sep) + os.sep) for root in allowed_input_roots())


@router.get("/executions/{execution_id}", response_model=RunDetail, response_model_by_alias=True)
async def get_run(
    execution_id: str, http_request: HttpRequest, controller: PipelineController = Depends(get_pipeline_controller)
) -> dict[str, Any]:
    """One run's snapshot with its number, previous run of the same pipeline, origin and per-step epoch and ETA."""
    project_id = current_project(http_request)
    snapshot = await _run(execution_id, project_id, controller)
    previous = run_insights.previous_run(snapshot, await _history(project_id, controller))
    origin = await get_recipe_controller().origin_of(str(snapshot.get("execution_id")), project_id)
    return run_insights.run_detail(snapshot, previous, origin)


@router.get("/executions/{execution_id}/record", response_model=RunRecord)
async def get_run_record(
    execution_id: str, http_request: HttpRequest, controller: PipelineController = Depends(get_pipeline_controller)
) -> dict[str, Any]:
    """What the run was made from, with the reproducibility checks the platform can make."""
    snapshot = await _run(execution_id, current_project(http_request), controller)
    store = get_dataset_controller().store
    history = await _history(current_project(http_request), controller)

    def build() -> dict[str, Any]:
        return run_insights.run_record(snapshot, store.find_by_path, os.path.exists, history)

    return await asyncio.to_thread(build)


@router.get("/executions/{execution_id}/compare", response_model=RunComparison)
async def compare_run(
    execution_id: str,
    http_request: HttpRequest,
    other: str = Query(..., min_length=1, description="execution id of the other run"),
    tolerance: float = Query(DEFAULT_TOLERANCE, ge=0, le=1),
    controller: PipelineController = Depends(get_pipeline_controller),
) -> dict[str, Any]:
    """Final metrics of this run against another run of the project, with a within-tolerance verdict."""
    project_id = current_project(http_request)
    snapshot = await _run(execution_id, project_id, controller)
    return run_insights.compare_runs(snapshot, await _run(other, project_id, controller), tolerance)


@router.get("/executions/{execution_id}/diff", response_model=RunDiff, response_model_by_alias=True)
async def diff_run(
    execution_id: str,
    http_request: HttpRequest,
    other: str = Query(..., min_length=1, description="execution id of the run to compare with"),
    controller: PipelineController = Depends(get_pipeline_controller),
) -> dict[str, Any]:
    """Two runs of the project step by step: what each was configured from (pipeline revision, recipe revision) and
    which steps differ in their settings, or only because a step upstream of them does."""
    project_id = current_project(http_request)
    snapshot = await _run(execution_id, project_id, controller)
    return run_diff.diff_runs(snapshot, await _run(other, project_id, controller))


@router.get("/executions/{execution_id}/audit-bundle")
async def get_audit_bundle(
    execution_id: str,
    http_request: HttpRequest,
    include_artifacts: bool = Query(False, description="also include the run's local output files"),
    controller: PipelineController = Depends(get_pipeline_controller),
) -> FileResponse:
    """A zip of the run snapshot, record, lineage of its outputs, metrics, log and a sha256 of every member."""
    project_id = current_project(http_request)
    snapshot = await _run(execution_id, project_id, controller)
    orchestrator = _orchestrator(controller)
    store = orchestrator.run_store
    if store is None:
        raise HTTPException(status_code=503, detail="Run history is not available (the run store did not start)")
    run_id = str(snapshot.get("execution_id"))
    outputs = sorted(run_insights.produced_paths(snapshot))
    lineage = [await orchestrator.lineage(uri, project_id, "up", 20) for uri in outputs]
    record = await asyncio.to_thread(
        run_insights.run_record, snapshot, get_dataset_controller().store.find_by_path, os.path.exists
    )
    documents = {
        "run": snapshot,
        "record": record,
        "metrics": await store.metrics(run_id),
        "lineage": lineage,
    }
    log_text = "\n".join(await store.logs(run_id)) + "\n"
    paths = [p for p in outputs if include_artifacts and os.path.exists(p) and _in_allowed_roots(p)]
    try:
        archive = await asyncio.to_thread(run_insights.write_audit_bundle, documents, log_text, paths)
    except ValueError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    return FileResponse(
        archive,
        filename=f"audit-{run_id[:8]}.zip",
        media_type="application/zip",
        background=BackgroundTask(archive.unlink, missing_ok=True),
    )


async def _failure(snapshot: dict[str, Any], node_id: str | None, controller: PipelineController) -> dict[str, Any]:
    step = run_insights.find_step(snapshot, node_id) if node_id else run_insights.failed_step(snapshot)
    if step is None:
        raise HTTPException(status_code=404, detail=f"Step {node_id} not found" if node_id else "No step failed")
    if run_insights.step_status(step.get("status")) != "failed":
        raise HTTPException(status_code=409, detail=f"Step {step.get('node_id')} did not fail")
    store = _orchestrator(controller).run_store
    lines: list[dict[str, Any]] = []
    if store is not None:
        lines = await store.last_log_entries(
            str(snapshot.get("execution_id")), str(step.get("node_id")), run_insights.LOG_EXCERPT_LINES
        )
    return run_insights.failure_analysis(snapshot, step, lines)


@router.get("/executions/{execution_id}/failure", response_model=FailureAnalysis)
async def get_run_failure(
    execution_id: str, http_request: HttpRequest, controller: PipelineController = Depends(get_pipeline_controller)
) -> dict[str, Any]:
    """Failure analysis of the run's first failed step."""
    snapshot = await _run(execution_id, current_project(http_request), controller)
    return await _failure(snapshot, None, controller)


@router.get("/executions/{execution_id}/nodes/{node_id}/failure", response_model=FailureAnalysis)
async def get_step_failure(
    execution_id: str,
    node_id: str,
    http_request: HttpRequest,
    controller: PipelineController = Depends(get_pipeline_controller),
) -> dict[str, Any]:
    """Failure analysis of one failed step: its error, last log lines, where it stopped and the run's step strip."""
    snapshot = await _run(execution_id, current_project(http_request), controller)
    return await _failure(snapshot, node_id, controller)


@router.get("/executions/{execution_id}/pictures", response_model=RunPictures)
async def get_pictures(
    execution_id: str, http_request: HttpRequest, controller: PipelineController = Depends(get_pipeline_controller)
) -> dict[str, Any]:
    """Pictures the run's generative models made while they trained; also there while the run is going."""
    snapshot = await _run(execution_id, current_project(http_request), controller)

    def find() -> list[dict[str, Any]]:
        return [
            {
                "node_id": step["node_id"],
                "step_name": step.get("name") or step["node_id"],
                "step": at,
                "content_url": f"/api/v1/pipelines/executions/{quote(execution_id)}/pictures/"
                f"{quote(step['node_id'], safe='')}/{at}",
                "sound_url": f"/api/v1/pipelines/executions/{quote(execution_id)}/sounds/"
                f"{quote(step['node_id'], safe='')}/{at}"
                if at in sounds
                else None,
            }
            for step, folder in run_insights.picture_steps(snapshot)
            if _in_allowed_roots(str(folder))
            for sounds in [list_sounds(folder)]
            for at, _ in list_pictures(folder)
        ]

    return {"pictures": await asyncio.to_thread(find)}


def _view_steps(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    return [s for s in snapshot.get("steps") or [] if isinstance(s, dict) and isinstance(s.get("views"), list)]


def _with_urls(view: dict[str, Any], base: str) -> dict[str, Any]:
    if view.get("viewer") == "episode":
        steps = [{**s, "frame_url": f"{base}/{quote(s['frame'])}" if s.get("frame") else None} for s in view["steps"]]
        return {**view, "steps": steps}
    if "files" in view:
        return {**view, "file_urls": [f"{base}/{quote(f)}" for f in view["files"]]}
    return view


@router.get("/executions/{execution_id}/views", response_model=RunViews)
async def get_views(
    execution_id: str, http_request: HttpRequest, controller: PipelineController = Depends(get_pipeline_controller)
) -> dict[str, Any]:
    """What the run's plugin steps returned to be shown (D27 §6), with the URLs of their files."""
    snapshot = await _run(execution_id, current_project(http_request), controller)
    steps = []
    for step in _view_steps(snapshot):
        base = f"/api/v1/pipelines/executions/{quote(execution_id)}/views/{quote(step['node_id'], safe='')}/files"
        views = [_with_urls(v, base) for v in step["views"] if isinstance(v, dict)]
        steps.append({"node_id": step["node_id"], "step_name": step.get("name") or step["node_id"], "views": views})
    return {"viewers": VIEWERS, "steps": steps}


@router.get("/executions/{execution_id}/views/{node_id}/files/{path:path}", response_class=FileResponse)
async def get_view_file(
    execution_id: str,
    node_id: str,
    path: str,
    http_request: HttpRequest,
    controller: PipelineController = Depends(get_pipeline_controller),
) -> FileResponse:
    """A picture, clip, sound or episode frame one of the step's views shows; only files its views name."""
    snapshot = await _run(execution_id, current_project(http_request), controller)
    for step in _view_steps(snapshot):
        folder = step.get("views_dir")
        if step.get("node_id") != node_id or not isinstance(folder, str):
            continue
        if path not in {f for v in step["views"] if isinstance(v, dict) for f in view_files(v)}:
            break
        try:
            found = resolve_file(Path(folder), path)
        except ViewerError:
            break
        if _in_allowed_roots(str(found)) and await asyncio.to_thread(found.is_file):
            return FileResponse(found, media_type=MEDIA_TYPES[found.suffix.lower()])
        break
    raise HTTPException(status_code=404, detail="The run has no such view file")


@router.get("/executions/{execution_id}/pictures/{node_id}/{step}", response_class=FileResponse)
async def get_picture(
    execution_id: str,
    node_id: str,
    step: int,
    http_request: HttpRequest,
    controller: PipelineController = Depends(get_pipeline_controller),
) -> FileResponse:
    """One grid of generated pictures, as a PNG."""
    snapshot = await _run(execution_id, current_project(http_request), controller)
    for _, folder in run_insights.picture_steps(snapshot, node_id):
        for at, path in await asyncio.to_thread(list_pictures, folder):
            if at == step and _in_allowed_roots(str(path)):
                return FileResponse(path, media_type=f"image/{path.suffix[1:]}")
    raise HTTPException(status_code=404, detail="The run has no such picture")


@router.get("/executions/{execution_id}/sounds/{node_id}/{step}", response_class=FileResponse)
async def get_sound(
    execution_id: str,
    node_id: str,
    step: int,
    http_request: HttpRequest,
    controller: PipelineController = Depends(get_pipeline_controller),
) -> FileResponse:
    """The sounds a model made at one step of its training, as a WAV file."""
    snapshot = await _run(execution_id, current_project(http_request), controller)
    for _, folder in run_insights.picture_steps(snapshot, node_id):
        path = (await asyncio.to_thread(list_sounds, folder)).get(step)
        if path is not None and _in_allowed_roots(str(path)):
            return FileResponse(path, media_type="audio/wav")
    raise HTTPException(status_code=404, detail="The run has no such sound")


@router.get("/executions/{execution_id}/checkpoints", response_model=CheckpointList)
async def get_checkpoints(
    execution_id: str,
    http_request: HttpRequest,
    node_id: str | None = Query(None, description="training step; default the run's last training step"),
    controller: PipelineController = Depends(get_pipeline_controller),
    checkpoints: CheckpointService = Depends(get_checkpoint_service),
) -> dict[str, Any]:
    """Checkpoints of a run's training step; ``latest`` means the project's newest run with a training step."""
    project_id = current_project(http_request)
    if execution_id == LATEST:
        runs = [r for r in await _history(project_id, controller) if run_insights.has_training_step(r)]
        if not runs:
            raise HTTPException(status_code=404, detail="No run of this project has a training step yet")
        snapshot = await _run(str(runs[0]["execution_id"]), project_id, controller)
    else:
        snapshot = await _run(execution_id, project_id, controller)
    step = run_insights.training_step(snapshot, node_id)
    if step is None:
        raise HTTPException(status_code=404, detail="The run has no such training step")
    policy = await checkpoints.policy(project_id)
    used = await asyncio.to_thread(project_used_bytes, await _history(project_id, controller))
    quota = await checkpoints.quota(project_id)
    return await asyncio.to_thread(run_insights.checkpoint_list, snapshot, step, policy, used, quota)


@router.post(
    "/executions/{execution_id}/checkpoints/{checkpoint_id}/promote", response_model=ModelVersionSummary, status_code=201
)
async def promote(
    execution_id: str,
    checkpoint_id: str,
    body: CheckpointPromoteRequest,
    http_request: HttpRequest,
    node_id: str | None = Query(None, description="training step; default the run's last training step"),
    controller: PipelineController = Depends(get_pipeline_controller),
    registry: ModelRegistry = Depends(get_model_registry),
    run_store: RunStore = Depends(get_run_store),
) -> dict[str, Any]:
    """Register a checkpoint (a copy of its weights) as the next version of a registry model, with the run as its
    lineage."""
    snapshot = await _run(execution_id, current_project(http_request), controller)
    step = run_insights.training_step(snapshot, node_id)
    if step is None:
        raise HTTPException(status_code=404, detail="The run has no such training step")
    try:
        return await promote_checkpoint(
            snapshot=snapshot,
            step=step,
            checkpoint_id=checkpoint_id,
            model_name=body.model_name,
            note=body.note,
            user=current_principal(http_request).name,
            models_root=settings.MODEL_STORAGE_PATH,
            registry=registry,
            run_store=run_store,
        )
    except CheckpointNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Checkpoint {checkpoint_id} is not on disk") from exc
    except RegistryNotFoundError as exc:
        raise HTTPException(
            status_code=404, detail=f"No model named {body.model_name!r} is registered in this project"
        ) from exc
    except CheckpointPromoteError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except CheckpointStoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/executions/{execution_id}/nodes/{node_id}/resources", response_model=StepResourceUsage)
async def get_resources(
    execution_id: str,
    node_id: str,
    http_request: HttpRequest,
    controller: PipelineController = Depends(get_pipeline_controller),
    store: StepResourceStore = Depends(get_resource_store),
) -> dict[str, Any]:
    """GPU memory and utilisation, CPU and RAM of a step over time, sampled while it ran."""
    snapshot = await _run(execution_id, current_project(http_request), controller)
    step = run_insights.find_step(snapshot, node_id)
    if step is None:
        raise HTTPException(status_code=404, detail=f"The run has no step {node_id}")
    return await step_usage(store, str(snapshot["execution_id"]), step)
