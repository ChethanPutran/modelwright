"""Saved comparisons (d21 "Compare"): a named set of two to five runs of one kind, or an experiment, kept for the
project.

The kind is read from the runs (``compare_kind``); runs of different kinds cannot be saved together.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from backend.api.schemas.comparisons import SavedComparison, SavedComparisonCreate
from backend.controllers.pipeline_controller import PipelineController
from backend.core.features.comparisons.store import ComparisonError, ComparisonNotFoundError, ComparisonStore
from backend.core.features.experiments import ExperimentNotFoundError, ExperimentStore, get_experiment_store
from backend.core.features.workspace.people import actor_of
from backend.core.pipeline.engine.compare_metrics import primary_kind
from backend.core.pipeline.engine.run_store import run_kinds
from backend.core.platform.config import settings
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity.store import Principal
from backend.dependencies.controller import get_pipeline_controller

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/comparisons", tags=["comparisons"])


@lru_cache(maxsize=1)
def _store_for(root: str) -> ComparisonStore:
    return ComparisonStore(Path(root))


def _public(record: dict[str, Any]) -> dict[str, Any]:
    """The stored record without its project (the caller is in it)."""
    return {k: v for k, v in record.items() if k != "project_id"}


def get_comparison_store() -> ComparisonStore:
    return _store_for(str(settings.RUNTIME_PATH / "comparisons"))


@router.get("", response_model=list[SavedComparison])
async def list_comparisons(
    kind: str | None = Query(None, description="only comparisons of this run kind"),
    project_id: str = Depends(auth.current_project),
    store: ComparisonStore = Depends(get_comparison_store),
) -> list[dict[str, Any]]:
    """The project's saved comparisons, newest first."""
    return [_public(r) for r in store.list(project_id, kind)]


@router.post("", response_model=SavedComparison, status_code=status.HTTP_201_CREATED)
async def create_comparison(
    body: SavedComparisonCreate,
    project_id: str = Depends(auth.current_project),
    principal: Principal = Depends(auth.current_principal),
    controller: PipelineController = Depends(get_pipeline_controller),
    store: ComparisonStore = Depends(get_comparison_store),
    experiments: ExperimentStore = Depends(get_experiment_store),
) -> dict[str, Any]:
    """Save a comparison. Every run must be of the project and all of one kind; an experiment must be of the project."""
    if body.experiment_id is not None:
        try:
            await experiments.get(body.experiment_id, project_id)
        except ExperimentNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=f"Experiment {body.experiment_id} not found"
            ) from exc
        return _save(store, project_id, body.name, "train", [], principal, body.experiment_id)
    run_ids = body.run_ids or []
    kinds: set[str] = set()
    for run_id in dict.fromkeys(run_ids):
        snapshot = await controller.orchestrator.execution_snapshot(run_id)
        if snapshot is None or str(snapshot.get("project_id") or "default") != project_id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Run {run_id} not found")
        kinds.add(primary_kind(run_kinds(snapshot.get("steps") or [])))
    if len(kinds) != 1:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Runs of different kinds cannot be compared together ({', '.join(sorted(kinds))})",
        )
    return _save(store, project_id, body.name, kinds.pop(), run_ids, principal)


def _save(
    store: ComparisonStore,
    project_id: str,
    name: str,
    kind: str,
    run_ids: list[str],
    principal: Principal,
    experiment_id: str | None = None,
) -> dict[str, Any]:
    try:
        return _public(store.create(project_id, name, kind, run_ids, actor_of(principal), experiment_id))
    except ComparisonError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc


@router.delete("/{comparison_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_comparison(
    comparison_id: str,
    project_id: str = Depends(auth.current_project),
    store: ComparisonStore = Depends(get_comparison_store),
) -> Response:
    try:
        store.delete(comparison_id, project_id)
    except ComparisonNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No such comparison") from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)
