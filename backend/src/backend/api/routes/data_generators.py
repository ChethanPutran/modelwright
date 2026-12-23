"""Data generators (D25, the Generators screen): kinds and verifiers, saved generators, previews, runs and reports.

HTTP only: the logic is ``core/features/data_generators`` (``DataGeneratorService``); a run is a data-pipeline build
(``DataPipelineController``) whose pipeline is the generator. Everything acts in the request's project; writes,
previews and runs need the write role (``auth.action_for``).
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse

from backend.api.schemas.common import JobAccepted
from backend.api.schemas.data_generators import (
    DataGenerator,
    DataGeneratorSummary,
    DataGeneratorWrite,
    ExclusionsUpdate,
    GenerationReport,
    GeneratorEstimate,
    GeneratorKindSpec,
    GeneratorPreview,
    GeneratorPreviewRequest,
    GeneratorRevision,
    GeneratorRun,
    GeneratorRunRequest,
    SpotCheckSample,
    UtilityRequest,
    UtilityResult,
    VerifierSpec,
)
from backend.controllers import dependents
from backend.controllers.data_pipeline_controller import DataPipelineController
from backend.core.engines.data_generation import GeneratorError
from backend.core.features.data_generators import (
    DataGeneratorService,
    GeneratorNotFoundError,
    kind_catalog,
    verifier_catalog,
)
from backend.core.features.data_pipelines import DocumentError, PreviewTimeout, StepError
from backend.core.features.workspace.people import actor_of
from backend.core.features.workspace.store import DefinitionNotFoundError, RevisionConflictError
from backend.core.tenancy.identity.auth import current_principal, current_project
from backend.dependencies.data_generators import get_data_generator_service
from backend.dependencies.data_pipelines import get_data_pipeline_controller

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/data-generators", tags=["data-generators"])

RUN_HISTORY = 200  # recent runs of the project searched for a generator's runs


def _http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, (DefinitionNotFoundError, GeneratorNotFoundError)):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, RevisionConflictError):
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    if isinstance(exc, GeneratorError):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail={"message": str(exc), "field": exc.field})
    if isinstance(exc, (DocumentError, StepError)):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail={"message": str(exc), "field": exc.field})
    if isinstance(exc, PreviewTimeout):
        return HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc))
    raise exc


async def _history(controller: DataPipelineController, project_id: str) -> list[dict[str, Any]]:
    return await controller.orchestrator.list_executions_with_history(limit=RUN_HISTORY, project_id=project_id)


@router.get("/kinds", response_model=list[GeneratorKindSpec])
async def list_kinds() -> list[GeneratorKindSpec]:
    """Every generator kind with its form fields and default document; unbuilt ones are not available."""
    return [GeneratorKindSpec.model_validate(kind) for kind in kind_catalog()]


@router.get("/verifiers", response_model=list[VerifierSpec])
async def list_verifiers() -> list[VerifierSpec]:
    """Every verifier with the modalities it applies to and its form fields."""
    return [VerifierSpec.model_validate(v) for v in verifier_catalog()]


@router.get("", response_model=list[DataGeneratorSummary])
async def list_generators(
    request: Request,
    modality: str | None = Query(None, description="only generators of this modality"),
    service: DataGeneratorService = Depends(get_data_generator_service),
    controller: DataPipelineController = Depends(get_data_pipeline_controller),
) -> list[DataGeneratorSummary]:
    """The project's generators, most recently edited first, each with its latest run."""
    project_id = current_project(request)
    items = await service.list_generators(project_id, await _history(controller, project_id), modality)
    return [DataGeneratorSummary.model_validate(item) for item in items]


@router.post("", response_model=DataGenerator, status_code=status.HTTP_201_CREATED)
async def create_generator(
    body: DataGeneratorWrite, request: Request, service: DataGeneratorService = Depends(get_data_generator_service)
) -> DataGenerator:
    """Create a generator from a document (a kind's ``default_document``, edited); 400 names a wrong field."""
    try:
        saved = await service.create(
            current_project(request), body.name, body.document, actor_of(current_principal(request))
        )
    except GeneratorError as exc:
        raise _http_error(exc) from exc
    return DataGenerator.model_validate(saved)


@router.get("/{generator_id}", response_model=DataGenerator)
async def get_generator(
    generator_id: str, request: Request, service: DataGeneratorService = Depends(get_data_generator_service)
) -> DataGenerator:
    try:
        return DataGenerator.model_validate(await service.get(current_project(request), generator_id))
    except DefinitionNotFoundError as exc:
        raise _http_error(exc) from exc


@router.put("/{generator_id}", response_model=DataGenerator)
async def update_generator(
    generator_id: str,
    body: DataGeneratorWrite,
    request: Request,
    service: DataGeneratorService = Depends(get_data_generator_service),
) -> DataGenerator:
    """Save a new revision; 409 when it was edited from an older revision than the stored one."""
    if body.base_revision is None:
        raise HTTPException(status_code=400, detail="base_revision is required: send the revision you edited")
    try:
        saved = await service.update(
            current_project(request),
            generator_id,
            body.name,
            body.document,
            body.base_revision,
            actor_of(current_principal(request)),
        )
    except (DefinitionNotFoundError, RevisionConflictError, GeneratorError) as exc:
        raise _http_error(exc) from exc
    return DataGenerator.model_validate(saved)


@router.delete("/{generator_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_generator(
    generator_id: str,
    request: Request,
    service: DataGeneratorService = Depends(get_data_generator_service),
    force: bool = Query(False, description="delete although a data pipeline uses it"),
) -> Response:
    """Delete the generator and its previews; datasets it wrote are kept. Refused with 409 while a data pipeline has a
    generator step on it, unless ``force`` is set."""
    project_id = current_project(request)
    try:
        users = await service.used_by(project_id, generator_id)
        if users and not force:
            raise HTTPException(status_code=409, detail=dependents.refusal("data generator", users))
        await service.delete(project_id, generator_id)
    except DefinitionNotFoundError as exc:
        raise _http_error(exc) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{generator_id}/revisions", response_model=list[GeneratorRevision])
async def list_revisions(
    generator_id: str, request: Request, service: DataGeneratorService = Depends(get_data_generator_service)
) -> list[GeneratorRevision]:
    try:
        items = await service.revisions(current_project(request), generator_id)
    except DefinitionNotFoundError as exc:
        raise _http_error(exc) from exc
    return [GeneratorRevision.model_validate(item) for item in items]


@router.post("/{generator_id}/previews", response_model=GeneratorPreview)
async def preview_generator(
    generator_id: str,
    body: GeneratorPreviewRequest,
    request: Request,
    service: DataGeneratorService = Depends(get_data_generator_service),
) -> GeneratorPreview:
    """Generate and verify a few rows of the document as edited (saved or not); nothing is written."""
    try:
        result = await service.preview(current_project(request), generator_id, body.document, body.rows)
    except (DefinitionNotFoundError, GeneratorError, DocumentError, StepError, PreviewTimeout) as exc:
        raise _http_error(exc) from exc
    return GeneratorPreview.model_validate(result)


@router.get("/{generator_id}/previews/{preview_id}/files/{file_name}")
async def get_preview_file(
    generator_id: str,
    preview_id: str,
    file_name: str,
    request: Request,
    service: DataGeneratorService = Depends(get_data_generator_service),
) -> FileResponse:
    """A sample picture or clip of a preview (only the files the preview recorded)."""
    try:
        path = await service.preview_file(current_project(request), generator_id, preview_id, file_name)
    except (DefinitionNotFoundError, GeneratorNotFoundError) as exc:
        raise _http_error(exc) from exc
    return FileResponse(path, media_type="audio/wav" if path.suffix == ".wav" else "image/png")


@router.get("/{generator_id}/estimate", response_model=GeneratorEstimate)
async def estimate_run(
    generator_id: str,
    request: Request,
    rows: int | None = Query(None, ge=1, description="null: the document's default_rows"),
    service: DataGeneratorService = Depends(get_data_generator_service),
) -> GeneratorEstimate:
    """For kinds that call a model: requests, tokens and the most a run of ``rows`` rows of the saved generator can
    cost (400 for kinds that call none)."""
    try:
        return GeneratorEstimate.model_validate(await service.estimate(current_project(request), generator_id, rows))
    except (DefinitionNotFoundError, GeneratorError) as exc:
        raise _http_error(exc) from exc


@router.post("/{generator_id}/runs", response_model=JobAccepted, status_code=status.HTTP_202_ACCEPTED)
async def start_run(
    generator_id: str,
    body: GeneratorRunRequest,
    request: Request,
    service: DataGeneratorService = Depends(get_data_generator_service),
    controller: DataPipelineController = Depends(get_data_pipeline_controller),
) -> JobAccepted:
    """Generate: a job that generates the rows, verifies them and writes a new version of the dataset."""
    try:
        config = await service.run_config(
            current_project(request), generator_id, body.rows, body.dataset_name, body.revision or 0, body.cost_cap
        )
    except (DefinitionNotFoundError, GeneratorError) as exc:
        raise _http_error(exc) from exc
    principal = current_principal(request)
    started = await controller.add_job(
        config=config, user_id=principal.user_id or principal.subject, title=f"Generate {config.pipeline_name}"
    )
    return JobAccepted(job_id=started["job_id"], execution_id=started.get("execution_id"))


@router.get("/{generator_id}/runs", response_model=list[GeneratorRun])
async def list_runs(
    generator_id: str,
    request: Request,
    service: DataGeneratorService = Depends(get_data_generator_service),
    controller: DataPipelineController = Depends(get_data_pipeline_controller),
) -> list[GeneratorRun]:
    """Runs of the generator among the project's recent runs, newest first (pause, resume and stop are the run's)."""
    project_id = current_project(request)
    try:
        items = await service.runs(project_id, generator_id, await _history(controller, project_id))
    except DefinitionNotFoundError as exc:
        raise _http_error(exc) from exc
    return [GeneratorRun.model_validate(item) for item in items]


@router.get("/{generator_id}/runs/{execution_id}/report", response_model=GenerationReport)
async def get_report(
    generator_id: str,
    execution_id: str,
    request: Request,
    service: DataGeneratorService = Depends(get_data_generator_service),
    controller: DataPipelineController = Depends(get_data_pipeline_controller),
) -> GenerationReport:
    """What a finished run generated, kept and dropped (by verifier and reason), with the dataset's splits and schema."""
    project_id = current_project(request)
    try:
        report = await service.report(project_id, generator_id, execution_id, await _history(controller, project_id))
    except (DefinitionNotFoundError, GeneratorNotFoundError) as exc:
        raise _http_error(exc) from exc
    return GenerationReport.model_validate(report)


@router.get("/{generator_id}/runs/{execution_id}/sample", response_model=SpotCheckSample)
async def get_spot_check_sample(
    generator_id: str,
    execution_id: str,
    request: Request,
    rows: int = Query(24, ge=1, le=100, description="rows to sample"),
    seed: int = Query(0, ge=0, le=2**31 - 1, description="another seed gives another sample"),
    service: DataGeneratorService = Depends(get_data_generator_service),
    controller: DataPipelineController = Depends(get_data_pipeline_controller),
) -> SpotCheckSample:
    """A seeded random sample of the rows a run wrote, for spot checks: each row with its key and whether the generator
    already excludes it (tables only)."""
    project_id = current_project(request)
    try:
        sample = await service.sample(
            project_id, generator_id, execution_id, await _history(controller, project_id), rows, seed
        )
    except (DefinitionNotFoundError, GeneratorNotFoundError, GeneratorError) as exc:
        raise _http_error(exc) from exc
    return SpotCheckSample.model_validate(sample)


@router.post("/{generator_id}/exclusions", response_model=DataGenerator)
async def update_exclusions(
    generator_id: str,
    body: ExclusionsUpdate,
    request: Request,
    service: DataGeneratorService = Depends(get_data_generator_service),
) -> DataGenerator:
    """Add row keys marked bad in a spot check to the generator's exclusion list (or remove them) as a new revision;
    later runs drop those rows. 409 when the generator was saved after ``base_revision``."""
    try:
        saved = await service.exclude(
            current_project(request),
            generator_id,
            body.keys,
            body.base_revision,
            body.remove,
            actor_of(current_principal(request)),
        )
    except (DefinitionNotFoundError, RevisionConflictError, GeneratorError) as exc:
        raise _http_error(exc) from exc
    return DataGenerator.model_validate(saved)


@router.post("/{generator_id}/runs/{execution_id}/utility", response_model=UtilityResult)
async def evaluate_run_utility(
    generator_id: str,
    execution_id: str,
    body: UtilityRequest,
    request: Request,
    service: DataGeneratorService = Depends(get_data_generator_service),
    controller: DataPipelineController = Depends(get_data_pipeline_controller),
) -> UtilityResult:
    """Train on synthetic, test on real: models trained on the run's rows, on the real dataset and on both, scored on
    the same held-out real rows (at most 50,000 rows a side). The result is kept in the run's report."""
    project_id = current_project(request)
    try:
        result = await service.utility(
            project_id,
            generator_id,
            execution_id,
            await _history(controller, project_id),
            body.dataset_id,
            body.target,
            body.task,
            body.test_share,
        )
    except (DefinitionNotFoundError, GeneratorNotFoundError, GeneratorError) as exc:
        raise _http_error(exc) from exc
    return UtilityResult.model_validate(result)
