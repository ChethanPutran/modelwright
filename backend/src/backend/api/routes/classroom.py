"""Classroom routes (d21 Classroom): the course of the project in ``X-Project-Id``, its assignments, students'
progress, results and published bundles.

Contracts: ``api/schemas/classroom.py``. Logic: the plugin ``plugins/modelwright-classroom`` over the tables in
``core/features/classroom``; without it every route answers 501 naming it. Reading is open to every member of the
project; setting up the course, assignments, enrolment and bundles need the maintainer role; a student records their
own submission.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status

from backend.api.schemas.classroom import (
    Assignment,
    AssignmentCreate,
    AssignmentResult,
    Classroom,
    ClassroomBundle,
    ClassroomBundlePublish,
    ClassroomSetup,
    StudentEnrol,
    StudentProgress,
    StudentProgressPage,
    SubmissionUpdate,
)
from backend.core.features.bundles.service import BundleError, BundleExports
from backend.core.features.classroom import (
    CLASSROOM,
    ClassroomConflictError,
    ClassroomError,
    ClassroomNotFoundError,
    ClassroomService,
    get_classroom_store,
)
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity.store import Principal
from backend.dependencies.controller import get_orchestrator
from backend.dependencies.features import require_feature
from backend.dependencies.ship import page_offset

router = APIRouter(prefix="/classroom", tags=["classroom"])


def get_classroom_service() -> ClassroomService:
    """The classroom plugin's service; 501 naming the plugin when it is not installed."""
    feature = require_feature(CLASSROOM)
    service: ClassroomService = feature.service(get_classroom_store(), get_orchestrator().execution_snapshot)
    return service


def _is_instructor(principal: Principal) -> bool:
    return principal.can("deploy")


def _instructor(principal: Principal = Depends(auth.current_principal)) -> Principal:
    auth.require(principal, "deploy")
    return principal


def _http(exc: Exception) -> HTTPException:
    if isinstance(exc, ClassroomNotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, ClassroomConflictError):
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@router.get("", response_model=Classroom)
async def get_classroom(
    project_id: str = Depends(auth.current_project),
    principal: Principal = Depends(auth.current_principal),
    service: ClassroomService = Depends(get_classroom_service),
) -> dict[str, Any]:
    """The course, the caller's role and the assignments (tabs); 404 until an instructor sets it up."""
    try:
        return await service.course(project_id, _is_instructor(principal))
    except ClassroomNotFoundError as exc:
        raise _http(exc) from exc


@router.put("", response_model=Classroom)
async def set_classroom(
    body: ClassroomSetup,
    project_id: str = Depends(auth.current_project),
    principal: Principal = Depends(_instructor),
    service: ClassroomService = Depends(get_classroom_service),
) -> dict[str, Any]:
    """Create the project's course or change its code and title."""
    await service.set_course(project_id, body.code, body.title)
    return await service.course(project_id, _is_instructor(principal))


@router.post("/students", status_code=status.HTTP_204_NO_CONTENT)
async def enrol_student(
    body: StudentEnrol,
    project_id: str = Depends(auth.current_project),
    _: Principal = Depends(_instructor),
    service: ClassroomService = Depends(get_classroom_service),
) -> None:
    """Enrol a student in the course."""
    try:
        await service.enrol(project_id, body.user_id, body.name)
    except (ClassroomError, ClassroomNotFoundError) as exc:
        raise _http(exc) from exc


@router.post("/assignments", response_model=Assignment, status_code=status.HTTP_201_CREATED)
async def create_assignment(
    body: AssignmentCreate,
    project_id: str = Depends(auth.current_project),
    _: Principal = Depends(_instructor),
    service: ClassroomService = Depends(get_classroom_service),
) -> dict[str, Any]:
    """Add an assignment to the course."""
    try:
        return await service.create_assignment(project_id, body.model_dump())
    except (ClassroomError, ClassroomNotFoundError) as exc:
        raise _http(exc) from exc


@router.get("/assignments/{assignment_id}", response_model=Assignment)
async def get_assignment(
    assignment_id: str,
    project_id: str = Depends(auth.current_project),
    service: ClassroomService = Depends(get_classroom_service),
) -> dict[str, Any]:
    """An assignment with its brief, due date, starter bundle, quota, metric, baseline and status counts."""
    try:
        return await service.assignment(project_id, assignment_id)
    except ClassroomNotFoundError as exc:
        raise _http(exc) from exc


@router.get("/assignments/{assignment_id}/students", response_model=StudentProgressPage)
async def list_students(
    assignment_id: str,
    limit: int = Query(8, ge=1, le=200),
    cursor: str | None = Query(None),
    sort: str = Query("status"),
    project_id: str = Depends(auth.current_project),
    service: ClassroomService = Depends(get_classroom_service),
) -> dict[str, Any]:
    """Students' progress on an assignment, sorted."""
    try:
        return await service.students(project_id, assignment_id, sort, page_offset(cursor), limit)
    except (ClassroomError, ClassroomNotFoundError) as exc:
        raise _http(exc) from exc


@router.get("/assignments/{assignment_id}/results", response_model=list[AssignmentResult])
async def list_results(
    assignment_id: str,
    limit: int = Query(10, ge=1, le=200),
    project_id: str = Depends(auth.current_project),
    service: ClassroomService = Depends(get_classroom_service),
) -> list[dict[str, Any]]:
    """The final metric of every submitted run, best first."""
    try:
        return await service.results(project_id, assignment_id, limit)
    except ClassroomNotFoundError as exc:
        raise _http(exc) from exc


@router.put("/assignments/{assignment_id}/submission", response_model=StudentProgress)
async def save_submission(
    assignment_id: str,
    body: SubmissionUpdate,
    project_id: str = Depends(auth.current_project),
    principal: Principal = Depends(auth.current_principal),
    service: ClassroomService = Depends(get_classroom_service),
) -> dict[str, Any]:
    """Record the caller's work (or, for an instructor, a named student's): the run, its model and whether it is handed in."""
    own_id = principal.user_id or principal.subject
    user_id = body.user_id or own_id
    if user_id != own_id:
        auth.require(principal, "deploy")  # recording for someone else is the instructor's
    name = principal.name if user_id == own_id else (body.user_id or user_id)
    try:
        return await service.record_submission(project_id, assignment_id, user_id, name, body.model_dump())
    except (ClassroomError, ClassroomNotFoundError) as exc:
        raise _http(exc) from exc


@router.get("/bundles", response_model=list[ClassroomBundle])
async def list_bundles(
    project_id: str = Depends(auth.current_project),
    service: ClassroomService = Depends(get_classroom_service),
) -> list[dict[str, Any]]:
    """Bundles published to the course."""
    return await service.bundles(project_id)


@router.post("/bundles", response_model=ClassroomBundle, status_code=status.HTTP_201_CREATED)
async def publish_bundle(
    body: ClassroomBundlePublish,
    project_id: str = Depends(auth.current_project),
    _: Principal = Depends(_instructor),
    service: ClassroomService = Depends(get_classroom_service),
) -> dict[str, Any]:
    """Make a finished export of this project available to the students."""
    try:
        export = BundleExports().get(body.export_id, project_id)
    except BundleError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    try:
        return await service.publish_bundle(project_id, body.title, export)
    except (ClassroomError, ClassroomNotFoundError) as exc:
        raise _http(exc) from exc
