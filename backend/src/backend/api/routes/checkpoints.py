"""Checkpoint retention (d21 "Checkpoints" Retention dialog): the current project's policy, applied to its training
steps' checkpoints (``core/features/checkpoints``)."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from backend.api.routes.runs import _history
from backend.api.schemas.checkpoints import CheckpointRetentionPolicy
from backend.controllers.pipeline_controller import PipelineController
from backend.core.features.checkpoints.service import CheckpointService, RetentionPolicyError
from backend.core.features.checkpoints.sweep import add_results, enforce_quota, sweep_runs
from backend.core.tenancy.identity.auth import current_principal, current_project
from backend.dependencies.controller import get_pipeline_controller
from backend.dependencies.training import get_checkpoint_service

router = APIRouter(prefix="/checkpoints", tags=["checkpoints"])


@router.get("/retention", response_model=CheckpointRetentionPolicy)
async def get_retention(
    request: Request, service: CheckpointService = Depends(get_checkpoint_service)
) -> dict[str, Any]:
    """The project's retention policy; without a saved one, nothing is kept once a step completes. No checkpoint
    quota exists, so ``quota_bytes`` is null."""
    return await service.retention(current_project(request))


@router.put("/retention", response_model=CheckpointRetentionPolicy)
async def put_retention(
    body: CheckpointRetentionPolicy,
    request: Request,
    apply_to_existing: bool = Query(False, description="also prune the checkpoints of the project's finished runs"),
    service: CheckpointService = Depends(get_checkpoint_service),
    controller: PipelineController = Depends(get_pipeline_controller),
) -> dict[str, Any]:
    """Save the project's policy; training steps that start afterwards keep the best ``keep_best`` checkpoints by
    ``metric`` (and the newest with ``keep_last``) and prune the rest. ``quota_bytes`` (null for none) caps the
    project's checkpoints: when a training step ends over it, the oldest checkpoints of finished steps are deleted.
    With ``apply_to_existing`` the project's finished steps are pruned the same way now (a step that did not complete
    keeps its newest checkpoint) and ``swept`` says what was deleted."""
    project_id = current_project(request)
    try:
        saved = await service.set_retention(project_id, body.model_dump(), current_principal(request).name)
    except RetentionPolicyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not apply_to_existing:
        return saved
    runs = await _history(project_id, controller)
    policy = await service.policy(project_id)
    swept = await asyncio.to_thread(sweep_runs, runs, policy)
    if saved["quota_bytes"] is not None:
        # Checkpoint sizes are read from disk again, so the quota sees what the policy sweep just freed.
        swept = add_results(swept, await asyncio.to_thread(enforce_quota, runs, saved["quota_bytes"], policy))
    return {**saved, "swept": swept}
