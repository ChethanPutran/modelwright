"""Labeling (d21 "Labeling"): tasks on a dataset version, the labeler's queue, items, annotations, skips,
disagreements, export and saving the labels as a new dataset version.

HTTP only: the work is in the labeling plugin (``LabelingService``, D27 §4.2). Tasks belong to the project in ``X-Project-Id``;
annotations and skips belong to the calling user.
"""

from __future__ import annotations

import logging
import mimetypes
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse

from backend.api.schemas.base import Page
from backend.api.schemas.common import JobAccepted
from backend.api.schemas.forms import CreateForm
from backend.api.schemas.labeling import (
    LABELING_QUEUE_EXAMPLE,
    Annotation,
    AnnotationCreate,
    LabelingDisagreement,
    LabelingItem,
    LabelingQueueItem,
    LabelingSaveVersionRequest,
    LabelingTask,
    LabelingTaskCreate,
    LabelingTaskUpdate,
)
from backend.controllers import create_forms
from backend.core.features.labeling import LabelingError, LabelingForbiddenError, LabelingNotFoundError, LabelingService
from backend.core.tenancy.audit import events as audit_events
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity.store import Principal
from backend.dependencies.data import get_labeling_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/labeling-tasks", tags=["labeling"])
MAX_PAGE = 200
MAX_THUMB = 1024


def _user(principal: Principal) -> tuple[str, str]:
    return principal.user_id or principal.subject, principal.name


def _http_error(exc: LabelingError) -> HTTPException:
    if isinstance(exc, LabelingNotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, LabelingForbiddenError):
        return HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    return HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc))


@router.get("", response_model=list[LabelingTask])
async def list_tasks(
    project_id: str = Depends(auth.current_project), service: LabelingService = Depends(get_labeling_service)
) -> list[dict[str, Any]]:
    """The project's labeling tasks, newest first, with progress, labelers and agreement."""
    return await service.list_tasks(project_id)


@router.post("", response_model=LabelingTask, status_code=status.HTTP_201_CREATED)
async def create_task(
    body: LabelingTaskCreate,
    project_id: str = Depends(auth.current_project),
    principal: Principal = Depends(auth.current_principal),
    service: LabelingService = Depends(get_labeling_service),
) -> dict[str, Any]:
    """Create a task on a dataset version (an image folder or a CSV/Parquet table). With a suggestion model, a job
    scores the items; ``uncertainty`` order needs one."""
    try:
        return await service.create(project_id, body.model_dump(), _user(principal))
    except LabelingError as exc:
        raise _http_error(exc) from exc


@router.get("/forms/create", response_model=CreateForm)
async def get_create_form() -> CreateForm:
    """The fields of the New Labeling Task dialog."""
    return create_forms.labeling_form()


@router.get("/forms/edit", response_model=CreateForm)
async def get_edit_form() -> CreateForm:
    """The fields of the Edit Labeling Task dialog."""
    return create_forms.labeling_edit_form()


@router.get("/{task_id}", response_model=LabelingTask)
async def get_task(
    task_id: str,
    project_id: str = Depends(auth.current_project),
    service: LabelingService = Depends(get_labeling_service),
) -> dict[str, Any]:
    try:
        return await service.get(project_id, task_id)
    except LabelingError as exc:
        raise _http_error(exc) from exc


@router.get(
    "/{task_id}/queue",
    response_model=Page[LabelingQueueItem],
    responses={200: {"content": {"application/json": {"example": LABELING_QUEUE_EXAMPLE}}}},
)
async def get_queue(
    task_id: str,
    limit: int = Query(10, ge=1, le=MAX_PAGE),
    cursor: str | None = Query(None, description="from next_cursor"),
    project_id: str = Depends(auth.current_project),
    principal: Principal = Depends(auth.current_principal),
    service: LabelingService = Depends(get_labeling_service),
) -> dict[str, Any]:
    """The caller's queue: the last items they labelled, the current item, then the next ones (skipped items last)."""
    try:
        return await service.queue(project_id, task_id, _user(principal)[0], limit, cursor)
    except LabelingError as exc:
        raise _http_error(exc) from exc


@router.get("/{task_id}/items/{item_id}", response_model=LabelingItem)
async def get_item(
    task_id: str,
    item_id: str,
    project_id: str = Depends(auth.current_project),
    service: LabelingService = Depends(get_labeling_service),
) -> dict[str, Any]:
    """One item with its metadata, the model's suggestion (null without a suggestion model) and every annotation."""
    try:
        return await service.item(project_id, task_id, item_id)
    except LabelingError as exc:
        raise _http_error(exc) from exc


@router.get(
    "/{task_id}/items/{item_id}/content",
    responses={200: {"content": {"image/*": {}, "application/json": {}}}},
)
async def get_item_content(
    task_id: str,
    item_id: str,
    thumb: int | None = Query(None, ge=16, le=MAX_THUMB, description="longest side of a PNG thumbnail, in pixels"),
    project_id: str = Depends(auth.current_project),
    service: LabelingService = Depends(get_labeling_service),
) -> Response:
    """The item's image (or a thumbnail of it), or a table row as JSON."""
    try:
        content, media_type = await service.content(project_id, task_id, item_id, thumb)
    except LabelingError as exc:
        raise _http_error(exc) from exc
    if isinstance(content, Path):
        guessed = mimetypes.guess_type(content.name)[0] or "application/octet-stream"
        return FileResponse(content, media_type=guessed)
    return Response(content=content, media_type=media_type)


@router.post("/{task_id}/items/{item_id}/annotations", response_model=Annotation, status_code=status.HTTP_201_CREATED)
async def annotate(
    task_id: str,
    item_id: str,
    body: AnnotationCreate,
    project_id: str = Depends(auth.current_project),
    principal: Principal = Depends(auth.current_principal),
    service: LabelingService = Depends(get_labeling_service),
) -> dict[str, Any]:
    """The caller's label (and boxes, in pixels) for an item; it replaces their earlier annotation of the item."""
    boxes = [b.model_dump() for b in body.boxes]
    try:
        return await service.annotate(project_id, task_id, item_id, _user(principal), body.label, boxes)
    except LabelingError as exc:
        raise _http_error(exc) from exc


@router.patch("/{task_id}", response_model=LabelingTask)
async def update_task(
    task_id: str,
    body: LabelingTaskUpdate,
    request: Request,
    project_id: str = Depends(auth.current_project),
    service: LabelingService = Depends(get_labeling_service),
) -> dict[str, Any]:
    """Rename a task, change its question or add classes at the end (existing classes keep their name and order)."""
    changes = body.model_dump(exclude_unset=True)
    try:
        before = await service.get(project_id, task_id)
        task = await service.update(project_id, task_id, changes)
    except LabelingError as exc:
        raise _http_error(exc) from exc
    audit_events.annotate(
        request,
        resource_label=task["name"],
        summary=f"labeling task edited ({', '.join(sorted(changes)) or 'nothing changed'})",
        changes={"name": (before["name"], task["name"])} if before["name"] != task["name"] else None,
    )
    return task


@router.delete("/{task_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_task(
    task_id: str,
    request: Request,
    project_id: str = Depends(auth.current_project),
    service: LabelingService = Depends(get_labeling_service),
) -> Response:
    """Delete a task with its items and every labeler's annotations; dataset versions saved from it are kept."""
    try:
        task = await service.delete(project_id, task_id)
    except LabelingError as exc:
        raise _http_error(exc) from exc
    audit_events.annotate(request, resource_label=task["name"], summary="labeling task deleted")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("/{task_id}/annotations/{annotation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_annotation(
    task_id: str,
    annotation_id: str,
    project_id: str = Depends(auth.current_project),
    principal: Principal = Depends(auth.current_principal),
    service: LabelingService = Depends(get_labeling_service),
) -> Response:
    """Undo one of the caller's annotations."""
    try:
        await service.delete_annotation(project_id, task_id, annotation_id, _user(principal)[0])
    except LabelingError as exc:
        raise _http_error(exc) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{task_id}/items/{item_id}/skip", status_code=status.HTTP_204_NO_CONTENT)
async def skip_item(
    task_id: str,
    item_id: str,
    project_id: str = Depends(auth.current_project),
    principal: Principal = Depends(auth.current_principal),
    service: LabelingService = Depends(get_labeling_service),
) -> Response:
    """Skip an item for the caller: it moves to the end of their queue."""
    try:
        await service.skip(project_id, task_id, item_id, _user(principal)[0])
    except LabelingError as exc:
        raise _http_error(exc) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{task_id}/disagreements", response_model=Page[LabelingDisagreement])
async def list_disagreements(
    task_id: str,
    limit: int = Query(50, ge=1, le=MAX_PAGE),
    cursor: str | None = Query(None, description="from next_cursor"),
    project_id: str = Depends(auth.current_project),
    service: LabelingService = Depends(get_labeling_service),
) -> dict[str, Any]:
    """Items labelers gave different labels, in queue order."""
    try:
        return await service.disagreements(project_id, task_id, limit, cursor)
    except LabelingError as exc:
        raise _http_error(exc) from exc


@router.get("/{task_id}/export", responses={200: {"content": {"application/json": {}, "text/csv": {}}}})
async def export_annotations(
    task_id: str,
    format: Literal["label_studio", "csv", "coco"] = Query(..., description="one of LabelingTask.export_formats"),
    project_id: str = Depends(auth.current_project),
    service: LabelingService = Depends(get_labeling_service),
) -> Response:
    """Download every annotation of the task in an external format."""
    try:
        content, media_type, filename = await service.export(project_id, task_id, format)
    except LabelingError as exc:
        raise _http_error(exc) from exc
    return Response(
        content=content, media_type=media_type, headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )


@router.post("/{task_id}/dataset-versions", response_model=JobAccepted, status_code=status.HTTP_202_ACCEPTED)
async def save_dataset_version(
    task_id: str,
    body: LabelingSaveVersionRequest,
    project_id: str = Depends(auth.current_project),
    principal: Principal = Depends(auth.current_principal),
    service: LabelingService = Depends(get_labeling_service),
) -> dict[str, Any]:
    """Start a job writing the labelled items as the next version of the task's dataset; follow it at
    GET /jobs/{job_id}."""
    try:
        return await service.save_version(project_id, task_id, body.note, body.resolve_disagreements, _user(principal))
    except LabelingError as exc:
        raise _http_error(exc) from exc
