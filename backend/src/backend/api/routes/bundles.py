"""Bundle export (d21 "Bundle"): preview, build, status and download of a project's ``.mwbundle``.

Exports and imports act on the project in ``X-Project-Id`` and are visible only there. An import is an upload with a
preview (signature, hashes, and how each item relates to the project), then an apply job with a resolution per item.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse

from backend.api.schemas.bundles import (
    BundleExport,
    BundleExportAccepted,
    BundleExportPreview,
    BundleExportRequest,
    BundleImportApply,
    BundleImportPreview,
)
from backend.api.schemas.common import JobAccepted
from backend.controllers.workspace_controller import WorkspaceController
from backend.core.features.bundles import imports
from backend.core.features.bundles.archive import BundleImportError
from backend.core.features.bundles.discussion import export_payload
from backend.core.features.bundles.import_store import BundleImportNotFoundError, ImportStore
from backend.core.features.bundles.service import (
    BundleError,
    BundleNotReadyError,
    BundleSource,
    choose,
    collect,
    exports,
    preview,
)
from backend.core.features.collaboration.store import get_collaboration_store
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.tenancy.audit.events import annotate
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity.store import Principal, get_identity_store
from backend.dependencies.admin import get_bundle_imports
from backend.dependencies.controller import get_orchestrator
from backend.dependencies.ship import get_run_store

router = APIRouter(prefix="/bundles", tags=["bundles"])

MAX_RUN_RECORDS = 10000


async def _project(project_id: str) -> dict[str, str]:
    project = await get_identity_store().project(project_id)
    return {"id": project_id, "name": str(project["name"]) if project else project_id}


async def _sources(project_id: str) -> list[BundleSource]:
    runs: list[dict[str, Any]] = await get_orchestrator().list_executions_with_history(
        limit=MAX_RUN_RECORDS, project_id=project_id
    )
    discussion = await export_payload(get_collaboration_store(), project_id)
    return collect(project_id, runs, discussion)


def _not_found(exc: BundleError) -> HTTPException:
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))


@router.get("/export-preview", response_model=BundleExportPreview)
async def export_preview(project_id: str = Depends(auth.current_project)) -> BundleExportPreview:
    """What an export of the project would hold: groups, items, sizes, per-item options and the file name."""
    project = await _project(project_id)
    return BundleExportPreview.model_validate(preview(project_id, project["name"], await _sources(project_id)))


@router.post("/exports", response_model=BundleExportAccepted, status_code=status.HTTP_202_ACCEPTED)
async def start_export(
    body: BundleExportRequest,
    request: Request,
    project_id: str = Depends(auth.current_project),
    principal: Principal = Depends(auth.current_principal),
) -> BundleExportAccepted:
    """Build the bundle with the chosen items. ``job_id`` is the export id: follow it with GET /bundles/exports/{id}."""
    project = await _project(project_id)
    sources = await _sources(project_id)
    try:
        selected = choose(sources, body.groups, [i.model_dump() for i in body.items])
    except BundleError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    file_name = body.file_name or preview(project_id, project["name"], [])["file_name"]
    record = exports.start(
        project,
        file_name,
        {"id": principal.user_id or principal.subject, "name": principal.name, "kind": "user"},
        selected,
    )
    annotate(
        request,
        resource_id=record["id"],
        resource_label=record["file_name"],
        summary=f"{record['file_name']} · {len(selected)} item(s)",
    )
    return BundleExportAccepted(job_id=record["id"], export_id=record["id"])


@router.get("/exports/{export_id}", response_model=BundleExport)
async def get_export(export_id: str, project_id: str = Depends(auth.current_project)) -> BundleExport:
    try:
        return BundleExport.model_validate(exports.get(export_id, project_id))
    except BundleError as exc:
        raise _not_found(exc) from exc


@router.get("/exports/{export_id}/download")
async def download_export(export_id: str, project_id: str = Depends(auth.current_project)) -> FileResponse:
    try:
        path, name = exports.file(export_id, project_id)
    except BundleNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except BundleError as exc:
        raise _not_found(exc) from exc
    return FileResponse(path, media_type="application/octet-stream", filename=name)


def _author(principal: Principal) -> dict[str, str]:
    return {"id": principal.user_id or principal.subject, "name": principal.name}


@router.post("/imports", response_model=BundleImportPreview, status_code=status.HTTP_201_CREATED)
async def start_import(
    file: UploadFile = File(..., description="A .mwbundle exported from this platform"),
    project_id: str = Depends(auth.current_project),
    principal: Principal = Depends(auth.current_principal),
    store: ImportStore = Depends(get_bundle_imports),
    run_store: RunStore = Depends(get_run_store),
) -> BundleImportPreview:
    """Upload a bundle: its signature and hashes are checked and each item is compared with the project."""
    try:
        collab = get_collaboration_store()
        existing = (len(await collab.notes_of_project(project_id)), len(await collab.list_comments(project_id)))
        preview = await imports.create_import(store, run_store, file, project_id, _author(principal)["id"], existing)
    except BundleImportError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    return BundleImportPreview.model_validate(preview)


@router.post("/imports/{import_id}/apply", response_model=JobAccepted, status_code=status.HTTP_202_ACCEPTED)
async def apply_import(
    import_id: str,
    body: BundleImportApply,
    request: Request,
    project_id: str = Depends(auth.current_project),
    principal: Principal = Depends(auth.current_principal),
    store: ImportStore = Depends(get_bundle_imports),
) -> JobAccepted:
    """Apply the import with a keep, replace or rename choice per item; follow the job with GET /jobs/{job_id}."""
    rename_to = body.rename_to or {}
    try:
        record = await store.get(import_id, project_id)
        imports.check_applicable(record, body.resolutions, rename_to)
    except BundleImportNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except imports.ImportRequestError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except imports.ImportConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    job_id = imports.new_job_id()
    if not await store.claim(import_id, job_id):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=f"Bundle import {import_id} is already applying"
        )
    members = {str(m["user_id"]): str(m["name"]) for m in await WorkspaceController.members(project_id)}
    imports.jobs.start(record, dict(body.resolutions), rename_to, _author(principal), job_id, members)
    annotate(
        request,
        resource_label=f"from {record['source_project_name']}",
        summary=f"{len(record['items'])} item(s) from {record['source_project_name']}",
    )
    return JobAccepted(job_id=job_id, execution_id=None)
