"""Model registry routes (d21 Models, Model card, Export): registered models, versions, stages, cards and exports.

Models and their versions belong to the request's project. The response models are the contracts in
``api/schemas/models.py``, ``model_cards.py`` and ``model_exports.py``.
"""

from __future__ import annotations

import asyncio
import logging
import re
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status

from backend.api.schemas.common import JobAccepted, ModelVersionSummary
from backend.api.schemas.forms import CreateForm
from backend.api.schemas.model_cards import ModelCard, ModelCardUpdate
from backend.api.schemas.model_exports import ExportFormatCatalog, ExportRequest
from backend.api.schemas.models import (
    MODELS_EXAMPLE,
    ModelVersionCreate,
    ModelVersionDetail,
    ModelVersionUpdate,
    RegisteredModel,
    RegisteredModelCreate,
    RegisteredModelSummary,
)
from backend.controllers import create_forms
from backend.controllers.optimization_controller import OptimizationController
from backend.core.engines.ml.optimization.config import OptimizationConfig
from backend.core.features.registry.service import ModelRegistry, RegistryRequestError
from backend.core.features.registry.store import RegistryConflictError, RegistryNotFoundError
from backend.core.features.reports import render_model_card
from backend.core.platform.config import settings
from backend.core.tenancy.audit.events import annotate
from backend.core.tenancy.identity.auth import current_principal, current_project
from backend.dependencies.controller import get_optimization_controller
from backend.dependencies.ship import get_model_registry

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/models", tags=["models"])

SAFE_NAME_CHARS = "-_."


def _http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, RegistryNotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, RegistryConflictError):
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@router.get(
    "",
    response_model=list[RegisteredModelSummary],
    responses={200: {"content": {"application/json": {"example": MODELS_EXAMPLE}}}},
)
async def list_models(
    http_request: Request,
    limit: int | None = Query(None, ge=1, le=500, description="Page size; omitted = every model"),
    offset: int = Query(0, ge=0, description="Models to skip"),
    registry: ModelRegistry = Depends(get_model_registry),
) -> list[dict[str, Any]]:
    """Registered models of the current project with version count and the production/staging version."""
    found = await registry.list_models(current_project(http_request))
    return found[offset:] if limit is None else found[offset : offset + limit]


@router.post("", response_model=RegisteredModel, status_code=status.HTTP_201_CREATED)
async def create_model(
    body: RegisteredModelCreate, http_request: Request, registry: ModelRegistry = Depends(get_model_registry)
) -> dict[str, Any]:
    """Register a model (name, task, description), optionally with version 1 from a run's model output."""
    try:
        return await registry.create_model(
            current_project(http_request),
            body.name,
            body.task,
            body.description,
            body.model_uri,
            current_principal(http_request).name,
        )
    except (RegistryNotFoundError, RegistryConflictError, RegistryRequestError) as exc:
        raise _http_error(exc) from exc


@router.get("/forms/create", response_model=CreateForm)
async def get_create_form() -> CreateForm:
    """The fields of the Register Model dialog."""
    return create_forms.model_form()


@router.get("/forms/version", response_model=CreateForm)
async def get_version_form() -> CreateForm:
    """The fields of the Add Version dialog."""
    return create_forms.version_form()


@router.get("/{model_name}", response_model=RegisteredModel)
async def get_model(
    model_name: str, http_request: Request, registry: ModelRegistry = Depends(get_model_registry)
) -> dict[str, Any]:
    """One model: task, classes, source graph and its versions (newest first)."""
    try:
        return await registry.get_model(current_project(http_request), model_name)
    except RegistryNotFoundError as exc:
        raise _http_error(exc) from exc


@router.delete("/{model_name}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_model(
    model_name: str, http_request: Request, registry: ModelRegistry = Depends(get_model_registry)
) -> Response:
    """Delete a model and all its versions from the registry; the model files stay with the runs that made them.
    Refused (409) while one of its versions is deployed."""
    try:
        await registry.delete_model(current_project(http_request), model_name)
    except (RegistryNotFoundError, RegistryConflictError) as exc:
        raise _http_error(exc) from exc
    annotate(http_request, resource_label=model_name, summary="model deleted from the registry")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{model_name}/versions", response_model=ModelVersionSummary, status_code=status.HTTP_201_CREATED)
async def add_version(
    model_name: str,
    body: ModelVersionCreate,
    http_request: Request,
    registry: ModelRegistry = Depends(get_model_registry),
) -> dict[str, Any]:
    """Register a new version from a model output of one of the project's runs."""
    try:
        return await registry.add_version(
            current_project(http_request),
            model_name,
            body.model_uri,
            body.stage,
            body.description,
            current_principal(http_request).name,
        )
    except (RegistryNotFoundError, RegistryConflictError, RegistryRequestError) as exc:
        raise _http_error(exc) from exc


@router.get("/{model_name}/versions/{version}", response_model=ModelVersionDetail)
async def get_version(
    model_name: str, version: int, http_request: Request, registry: ModelRegistry = Depends(get_model_registry)
) -> dict[str, Any]:
    """One version: summary, confusion matrix of its latest evaluation, reproducibility record and lineage."""
    try:
        return await registry.version_detail(current_project(http_request), model_name, version)
    except RegistryNotFoundError as exc:
        raise _http_error(exc) from exc


@router.patch("/{model_name}/versions/{version}", response_model=ModelVersionSummary)
async def update_version(
    model_name: str,
    version: int,
    body: ModelVersionUpdate,
    http_request: Request,
    registry: ModelRegistry = Depends(get_model_registry),
) -> dict[str, Any]:
    """Promote or archive a version and edit its description; promoting archives the previous production one."""
    try:
        return await registry.update_version(
            current_project(http_request), model_name, version, body.stage, body.description
        )
    except (RegistryNotFoundError, RegistryRequestError) as exc:
        raise _http_error(exc) from exc


@router.delete("/{model_name}/versions/{version}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_version(
    model_name: str, version: int, http_request: Request, registry: ModelRegistry = Depends(get_model_registry)
) -> Response:
    """Delete one version from the registry (its files stay with the run); refused (409) while it is deployed."""
    try:
        await registry.delete_version(current_project(http_request), model_name, version)
    except (RegistryNotFoundError, RegistryConflictError) as exc:
        raise _http_error(exc) from exc
    annotate(http_request, resource_label=f"{model_name} v{version}", summary="model version deleted from the registry")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{model_name}/versions/{version}/card", response_model=ModelCard)
async def get_card(
    model_name: str, version: int, http_request: Request, registry: ModelRegistry = Depends(get_model_registry)
) -> dict[str, Any]:
    """Model card: the editable sections plus facts, training data and metrics read from the platform."""
    try:
        return await registry.card(current_project(http_request), model_name, version)
    except RegistryNotFoundError as exc:
        raise _http_error(exc) from exc


@router.get(
    "/{model_name}/versions/{version}/card.pdf",
    response_class=Response,
    responses={200: {"content": {"application/pdf": {}}}},
)
async def get_card_pdf(
    model_name: str, version: int, http_request: Request, registry: ModelRegistry = Depends(get_model_registry)
) -> Response:
    """The model card as a PDF (rendered on request, not stored)."""
    try:
        card = await registry.card(current_project(http_request), model_name, version)
    except RegistryNotFoundError as exc:
        raise _http_error(exc) from exc
    pdf = await asyncio.to_thread(render_model_card, card)
    filename = re.sub(r"[^A-Za-z0-9._-]", "_", f"{model_name}-v{version}-card.pdf")
    return Response(
        content=pdf, media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )


@router.put("/{model_name}/versions/{version}/card", response_model=ModelCard)
async def put_card(
    model_name: str,
    version: int,
    body: ModelCardUpdate,
    http_request: Request,
    registry: ModelRegistry = Depends(get_model_registry),
) -> dict[str, Any]:
    """Save the editable sections (a full replacement)."""
    try:
        return await registry.set_card(
            current_project(http_request),
            model_name,
            version,
            body.sections.model_dump(),
            body.training_data_notes,
            current_principal(http_request).name,
        )
    except (RegistryNotFoundError, RegistryRequestError) as exc:
        raise _http_error(exc) from exc


@router.get("/{model_name}/versions/{version}/export-formats", response_model=ExportFormatCatalog)
async def get_export_formats(
    model_name: str, version: int, http_request: Request, registry: ModelRegistry = Depends(get_model_registry)
) -> dict[str, Any]:
    """Formats with their status for this version: the implemented exporters, and the planned ones disabled."""
    try:
        return await registry.export_formats(current_project(http_request), model_name, version)
    except (RegistryNotFoundError, RegistryRequestError) as exc:
        raise _http_error(exc) from exc


def _export_name(artifact_name: str | None, model_name: str, version: int) -> str:
    """The export's display name: the requested one, or "<model>-v<version>", limited to safe characters."""
    wanted = artifact_name or f"{model_name}-v{version}"
    return "".join(c if c.isalnum() or c in SAFE_NAME_CHARS else "_" for c in wanted).strip(".") or "export"


def _export_folder() -> Path:
    """A new folder under the model storage for one export. The name is a random id, so no request value is part
    of the path; the export's display name is kept in the job's tags."""
    return Path(settings.MODEL_STORAGE_PATH).resolve() / "exports" / f"export-{uuid.uuid4().hex}"


@router.post("/{model_name}/versions/{version}/exports", response_model=JobAccepted, status_code=202)
async def start_export(
    model_name: str,
    version: int,
    body: ExportRequest,
    http_request: Request,
    registry: ModelRegistry = Depends(get_model_registry),
    controller: OptimizationController = Depends(get_optimization_controller),
) -> dict[str, Any]:
    """Start an export as an optimization job; its output is recorded as a run artifact like any step's."""
    try:
        optimization_type, model_uri = await registry.export_job(
            current_project(http_request), model_name, version, body.format, body.options
        )
    except (RegistryNotFoundError, RegistryRequestError) as exc:
        raise _http_error(exc) from exc
    config = OptimizationConfig(
        optimization_type=optimization_type,
        input_model_path=model_uri,
        output_model_path=str(_export_folder()),
    )
    result = await controller.add_job(
        config=config,
        tags=["export", body.format, f"name:{_export_name(body.artifact_name, model_name, version)}"],
        auto_execute=True,
    )
    logger.info("Export of %s v%d to %s started as job %s", model_name, version, body.format, result["job_id"])
    return {"job_id": result["job_id"], "execution_id": result.get("execution_id")}
