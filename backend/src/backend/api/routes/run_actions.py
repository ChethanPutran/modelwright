"""Run actions (ISS-0256, ISS-0257): re-run a recorded run (retry, resume from a checkpoint, deterministic re-run) and
delete a finished one. Registered before ``routes/pipeline.py``, whose ``{action}`` route would answer 422 to ``rerun``.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from fastapi import Request as HttpRequest

from backend.api.models import ExecutionStatusResponse
from backend.api.routes.pipeline import (
    _execution_in_project,
    _require_deploy_role_for_deployments,
    _require_graphs_in_project,
    _require_paths_in_project,
)
from backend.api.routes.runs import _run
from backend.api.schemas.run_failures import RerunRequest
from backend.common.enums import JobPriority
from backend.controllers.pipeline_controller import PipelineController
from backend.core.features.checkpoints.promote import CheckpointNotFoundError, find_checkpoint
from backend.core.features.registry.service import ModelRegistry
from backend.core.pipeline.engine import rerun
from backend.core.pipeline.engine.orchestrator import RunStillActiveError
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.platform.config import settings
from backend.core.tenancy.audit.events import annotate
from backend.core.tenancy.identity.auth import current_principal, current_project
from backend.dependencies.controller import get_pipeline_controller
from backend.dependencies.ship import get_model_registry, get_run_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/pipelines", tags=["runs"], dependencies=[Depends(_execution_in_project)])


@router.post("/executions/{execution_id}/rerun", response_model=ExecutionStatusResponse)
async def rerun_run(
    execution_id: str,
    body: RerunRequest,
    http_request: HttpRequest,
    controller: PipelineController = Depends(get_pipeline_controller),
) -> ExecutionStatusResponse:
    """Start a new run that repeats this one: a plain retry (finished steps are reused, the rest run again), a resume
    of a training step from its output folder's checkpoints, or a deterministic re-run with the recorded seeds."""
    project_id = current_project(http_request)
    snapshot = await _run(execution_id, project_id, controller)
    if snapshot.get("status") in ("running", "paused", "created", "pending"):
        raise HTTPException(status_code=409, detail=f"Execution is {snapshot['status']}; wait for it to end or stop it")
    resume_node = body.resume_from.node_id if body.resume_from else None
    resume_dir: str | None = None
    if body.resume_from:
        step = next((s for s in snapshot.get("steps") or [] if s.get("node_id") == resume_node), None)
        if step is None:
            raise HTTPException(status_code=404, detail=f"The run has no step {resume_node!r}")
        try:
            checkpoint = find_checkpoint(step, body.resume_from.checkpoint_id)
        except CheckpointNotFoundError as exc:
            raise HTTPException(
                status_code=404, detail=f"Checkpoint {body.resume_from.checkpoint_id} is not on disk"
            ) from exc
        resume_dir = rerun.checkpoint_output_dir(checkpoint)
    try:
        document = rerun.rerun_document(
            snapshot,
            overrides=body.overrides,
            deterministic=body.deterministic,
            reuse_completed_steps=body.reuse_completed_steps,
            resume_node=resume_node,
            resume_dir=resume_dir,
            path_exists=os.path.exists,
        )
    except rerun.RerunError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _require_deploy_role_for_deployments(document, http_request)
    await _require_graphs_in_project(document, http_request)
    await _require_paths_in_project(document, http_request)
    try:
        result = await controller.execute_pipeline_definition(
            pipeline_json=document,
            user_id=current_principal(http_request).name,
            priority=JobPriority.NORMAL,
            project_id=project_id,
            pipeline_id=snapshot.get("pipeline_id"),
            rerun_of=execution_id,
            deterministic=body.deterministic,
            # The re-run repeats the stored document, so it keeps what configured the original run.
            origin={
                "pipeline_revision": snapshot.get("pipeline_revision"),
                "recipe": snapshot.get("recipe_binding"),
                "sweep": snapshot.get("sweep_trial"),
            },
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    response = ExecutionStatusResponse(**result)
    if response.execution_id is not None:
        annotate(http_request, resource_id=str(response.execution_id), resource_label=str(document["name"]))
    return response


def _removable_outputs(snapshot: dict[str, Any]) -> list[str]:
    """Output folders and files of the run that lie under the runtime folder."""
    root = Path(settings.RUNTIME_PATH).resolve()
    found: list[str] = []
    for step in snapshot.get("steps") or []:
        for uri in (step.get("outputs") or {}).values():
            if isinstance(uri, str) and uri.startswith("/") and uri not in found:
                path = Path(uri).resolve()
                if path != root and path.is_relative_to(root) and path.exists():
                    found.append(str(path))
    return found


async def _delete_artifacts(
    snapshot: dict[str, Any], project_id: str, run_store: RunStore, registry: ModelRegistry
) -> list[str]:
    """Delete the run's outputs that nothing else uses: not recorded by another run (or one of another project) and not
    registered as a model version. What stays is reported in the log."""
    removed: list[str] = []
    for path in _removable_outputs(snapshot):
        others = [s for s in await run_store.artifact_steps(path) if s.get("execution_id") != snapshot["execution_id"]]
        if others or await registry.store.versions_by_uri(project_id, path):
            logger.info("Run %s deleted; kept %s (used elsewhere)", snapshot["execution_id"], path)
            continue
        target = Path(path)
        try:
            shutil.rmtree(target) if target.is_dir() else target.unlink()
            removed.append(path)
        except OSError:
            logger.warning("Could not delete %s of deleted run %s", path, snapshot["execution_id"], exc_info=True)
    return removed


@router.delete("/executions/{execution_id}")
async def delete_run(
    execution_id: str,
    http_request: HttpRequest,
    controller: PipelineController = Depends(get_pipeline_controller),
    run_store: RunStore = Depends(get_run_store),
    registry: ModelRegistry = Depends(get_model_registry),
) -> dict[str, Any]:
    """Delete a finished run, its steps, logs, metrics and lineage, and the files only it produced. 409 while the run
    is running (stop it first: ``POST /pipelines/executions/{id}/stop``)."""
    project_id = current_project(http_request)
    snapshot = await _run(execution_id, project_id, controller)
    try:
        await controller.orchestrator.delete_execution(_uuid(execution_id))
    except RunStillActiveError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    removed = await _delete_artifacts(snapshot, project_id, run_store, registry)
    annotate(http_request, resource_id=execution_id, resource_label=f"Run #{snapshot.get('run_number')}")
    return {"execution_id": execution_id, "deleted": True, "removed_artifacts": removed}


def _uuid(value: str) -> UUID:
    try:
        return UUID(value)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=f"Execution {value} not found") from exc
