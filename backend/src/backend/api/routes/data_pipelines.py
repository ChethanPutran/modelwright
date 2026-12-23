"""Data pipelines (d21 "DataPipeline"): the step catalog, documents, YAML and code, sampled previews and builds.

HTTP only: the logic is ``core/features/data_pipelines`` (``DataPipelineService``) and builds start through
``DataPipelineController``. Everything acts in the request's project; writes need the write role (``auth.action_for``).
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse

from backend.api.schemas.common import JobAccepted
from backend.api.schemas.data_pipelines import (
    DataCodeRequest,
    DataColumnsRequest,
    DataFramework,
    DataInputColumns,
    DataPipeline,
    DataPipelineSummary,
    DataPipelineWrite,
    DataPreview,
    DataPreviewRequest,
    DataStepSpec,
)
from backend.api.schemas.pipelines import PipelineCode
from backend.controllers import dependents
from backend.controllers.data_pipeline_controller import DataPipelineController
from backend.core.features.data_pipelines import (
    DataPipelineService,
    DocumentError,
    PreviewNotFoundError,
    PreviewTimeout,
    framework_options,
    step_catalog,
    write_script,
)
from backend.core.features.workspace.people import actor_of
from backend.core.features.workspace.store import DefinitionNotFoundError, RevisionConflictError
from backend.core.tenancy.identity.auth import current_principal, current_project
from backend.dependencies.data_pipelines import get_data_pipeline_controller, get_data_pipeline_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/data-pipelines", tags=["data-pipelines"])


def _http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, (DefinitionNotFoundError, PreviewNotFoundError)):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, RevisionConflictError):
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    if isinstance(exc, DocumentError):
        detail: Any = {"message": str(exc), "node_id": exc.node_id, "field": exc.field}
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=detail)
    if isinstance(exc, PreviewTimeout):
        return HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc))
    raise exc


def _document(body: DataPipelineWrite) -> dict[str, Any]:
    return body.document.model_dump(mode="json", by_alias=True)


@router.get("/steps", response_model=list[DataStepSpec])
async def list_steps() -> list[DataStepSpec]:
    """Catalog of data steps (source, transform, split, output) with their form fields; unbuilt ones are disabled."""
    return [DataStepSpec.model_validate(step) for step in step_catalog()]


@router.get("/frameworks", response_model=list[DataFramework])
async def list_frameworks() -> list[DataFramework]:
    """What a pipeline's table steps can run on (a pipeline's ``document.framework``); unbuilt ones are disabled."""
    return [DataFramework.model_validate(item) for item in framework_options()]


@router.post("/columns", response_model=DataInputColumns)
async def input_columns(
    body: DataColumnsRequest, request: Request, service: DataPipelineService = Depends(get_data_pipeline_service)
) -> DataInputColumns:
    """The columns that reach a step (from the graph as edited), for the column pickers of its settings."""
    document = body.document.model_dump(mode="json", by_alias=True)
    try:
        result = await service.input_columns(current_project(request), document, body.node_id)
    except (DocumentError, PreviewTimeout) as exc:
        raise _http_error(exc) from exc
    return DataInputColumns.model_validate(result)


@router.post("/code", response_model=PipelineCode)
async def pipeline_code(body: DataCodeRequest) -> PipelineCode:
    """Code tab: the pipeline (as edited) as a script for its framework; steps the framework does not run are comments."""
    try:
        text = write_script(body.name, body.document.model_dump(mode="json", by_alias=True))
    except DocumentError as exc:
        raise _http_error(exc) from exc
    return PipelineCode(format="python", text=text)


@router.get("", response_model=list[DataPipelineSummary])
async def list_data_pipelines(
    request: Request, service: DataPipelineService = Depends(get_data_pipeline_service)
) -> list[DataPipelineSummary]:
    """Data pipelines of the current project, most recently edited first."""
    items = await service.list_pipelines(current_project(request))
    return [DataPipelineSummary.model_validate(item) for item in items]


@router.post("", response_model=DataPipeline, status_code=status.HTTP_201_CREATED)
async def create_data_pipeline(
    body: DataPipelineWrite, request: Request, service: DataPipelineService = Depends(get_data_pipeline_service)
) -> DataPipeline:
    """Create a data pipeline (the document may be empty; steps and edges are checked)."""
    try:
        saved = await service.create(
            current_project(request), body.name, _document(body), actor_of(current_principal(request))
        )
    except DocumentError as exc:
        raise _http_error(exc) from exc
    return DataPipeline.model_validate(saved)


@router.get("/{data_pipeline_id}", response_model=DataPipeline)
async def get_data_pipeline(
    data_pipeline_id: str, request: Request, service: DataPipelineService = Depends(get_data_pipeline_service)
) -> DataPipeline:
    """The document plus per-step stats of the cached previews of this revision."""
    try:
        return DataPipeline.model_validate(await service.get(current_project(request), data_pipeline_id))
    except DefinitionNotFoundError as exc:
        raise _http_error(exc) from exc


@router.put("/{data_pipeline_id}", response_model=DataPipeline)
async def update_data_pipeline(
    data_pipeline_id: str,
    body: DataPipelineWrite,
    request: Request,
    service: DataPipelineService = Depends(get_data_pipeline_service),
) -> DataPipeline:
    """Save the graph; 409 when it was edited from an older revision than the stored one."""
    if body.base_revision is None:
        raise HTTPException(status_code=400, detail="base_revision is required: send the revision you edited")
    try:
        saved = await service.update(
            current_project(request),
            data_pipeline_id,
            body.name,
            _document(body),
            body.base_revision,
            actor_of(current_principal(request)),
        )
    except (DefinitionNotFoundError, RevisionConflictError, DocumentError) as exc:
        raise _http_error(exc) from exc
    return DataPipeline.model_validate(saved)


@router.delete("/{data_pipeline_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_data_pipeline(
    data_pipeline_id: str,
    request: Request,
    service: DataPipelineService = Depends(get_data_pipeline_service),
    force: bool = Query(False, description="delete although something uses it (the users are then left pointing at nothing)"),
) -> Response:
    """Delete the pipeline and its cached previews; datasets it built are kept. Refused with 409 while a saved
    pipeline has a Data pipeline step on it, unless ``force`` is set."""
    users = await dependents.users_of_data_pipeline(current_project(request), data_pipeline_id)
    if users and not force:
        raise HTTPException(status_code=409, detail=dependents.refusal("data pipeline", users))
    try:
        await service.delete(current_project(request), data_pipeline_id)
    except DefinitionNotFoundError as exc:
        raise _http_error(exc) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{data_pipeline_id}/output-columns", response_model=DataInputColumns)
async def get_output_columns(
    data_pipeline_id: str, request: Request, service: DataPipelineService = Depends(get_data_pipeline_service)
) -> DataInputColumns:
    """The columns of the dataset the saved pipeline writes (for a later stage's target-column picker)."""
    try:
        result = await service.output_columns(current_project(request), data_pipeline_id)
    except (DefinitionNotFoundError, DocumentError, PreviewTimeout) as exc:
        raise _http_error(exc) from exc
    return DataInputColumns.model_validate(result)


@router.get("/{data_pipeline_id}/yaml", response_model=PipelineCode)
async def get_data_pipeline_yaml(
    data_pipeline_id: str, request: Request, service: DataPipelineService = Depends(get_data_pipeline_service)
) -> PipelineCode:
    """YAML tab: the steps in run order with their inputs and settings."""
    try:
        return PipelineCode(format="yaml", text=await service.yaml(current_project(request), data_pipeline_id))
    except (DefinitionNotFoundError, DocumentError) as exc:
        raise _http_error(exc) from exc


@router.post("/{data_pipeline_id}/previews", response_model=DataPreview)
async def run_preview(
    data_pipeline_id: str,
    body: DataPreviewRequest,
    request: Request,
    service: DataPipelineService = Depends(get_data_pipeline_service),
) -> DataPreview:
    """Run the saved graph on a sample up to one step: before/after samples, schema, stats and diagnostics."""
    try:
        result = await service.preview(current_project(request), data_pipeline_id, body.node_id, body.sample_rows)
    except (DefinitionNotFoundError, DocumentError, PreviewTimeout) as exc:
        raise _http_error(exc) from exc
    return DataPreview.model_validate(result)


@router.get("/{data_pipeline_id}/previews/{preview_id}/files/{file_name}")
async def get_preview_file(
    data_pipeline_id: str,
    preview_id: str,
    file_name: str,
    request: Request,
    service: DataPipelineService = Depends(get_data_pipeline_service),
) -> FileResponse:
    """A sample picture or clip of a preview (only the files the preview recorded)."""
    try:
        path = await service.preview_file(current_project(request), data_pipeline_id, preview_id, file_name)
    except (DefinitionNotFoundError, PreviewNotFoundError) as exc:
        raise _http_error(exc) from exc
    return FileResponse(path, media_type="audio/wav" if path.suffix == ".wav" else "image/png")


@router.post("/{data_pipeline_id}/builds", response_model=JobAccepted, status_code=status.HTTP_202_ACCEPTED)
async def build_dataset(
    data_pipeline_id: str,
    request: Request,
    service: DataPipelineService = Depends(get_data_pipeline_service),
    controller: DataPipelineController = Depends(get_data_pipeline_controller),
) -> JobAccepted:
    """Build Dataset: run the saved revision on every row as a job that writes a new dataset version."""
    try:
        config = await service.build_config(current_project(request), data_pipeline_id)
    except (DefinitionNotFoundError, DocumentError) as exc:
        raise _http_error(exc) from exc
    principal = current_principal(request)
    started = await controller.add_job(config=config, user_id=principal.user_id or principal.subject)
    return JobAccepted(job_id=started["job_id"], execution_id=started.get("execution_id"))
