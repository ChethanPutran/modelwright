"""The audit log (d21 "AuditLog", d17 §13): filter options, events newest first, one event's details, CSV export.

Workspace-wide and for platform admins only (``/audit/`` is not project-scoped in the auth middleware). Events are
written by the auth middleware for the writes listed in ``core/tenancy/audit/events.RULES``.
"""

from __future__ import annotations

import csv
import io
from collections.abc import AsyncIterator
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse

from backend.api.schemas.audit import AUDIT_EVENTS_EXAMPLE, AuditEventDetail, AuditEventPage, AuditFacets
from backend.core.platform.config import settings
from backend.core.tenancy.audit.events import ACTION_LABELS, RESOURCE_TYPE_LABELS
from backend.core.tenancy.audit.store import AuditError, AuditFilter, get_audit_store
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity.store import Principal

router = APIRouter(prefix="/audit", tags=["audit"])

EXPORT_COLUMNS = (
    "at",
    "actor",
    "action",
    "resource_type",
    "resource_label",
    "summary",
    "project_id",
    "ip",
    "client",
    "outcome",
)


def _filter(
    actor_id: str | None = Query(None),
    action: str | None = Query(None, description="AuditAction id"),
    resource_type: str | None = Query(None),
    since: datetime | None = Query(None, description="inclusive"),
    until: datetime | None = Query(None, description="exclusive"),
    project_id: str | None = Query(None, description="default all projects"),
) -> AuditFilter:
    for what, value, known in (("action", action, ACTION_LABELS), ("resource type", resource_type, RESOURCE_TYPE_LABELS)):
        if value is not None and value not in known:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Unknown audit {what} {value!r}; GET /audit/facets lists them",
            )
    return AuditFilter(actor_id, action, resource_type, since, until, project_id)


@router.get("/facets", response_model=AuditFacets)
async def audit_facets(principal: Principal = Depends(auth.current_principal)) -> AuditFacets:
    """What the filters offer: the actions and resource types the platform records, and the retention period."""
    auth.require(principal, "admin")
    return AuditFacets.model_validate(
        {
            "actions": [{"id": key, "label": label} for key, label in ACTION_LABELS.items()],
            "resource_types": [{"id": key, "label": label} for key, label in RESOURCE_TYPE_LABELS.items()],
            "retention_days": settings.AUDIT_RETENTION_DAYS,
        }
    )


@router.get(
    "/events",
    response_model=AuditEventPage,
    responses={200: {"content": {"application/json": {"example": AUDIT_EVENTS_EXAMPLE}}}},
)
async def audit_events(
    limit: int = Query(12, ge=1, le=200),
    cursor: str | None = Query(None, description="from next_cursor"),
    where: AuditFilter = Depends(_filter),
    principal: Principal = Depends(auth.current_principal),
) -> AuditEventPage:
    """Audit events, newest first, filtered."""
    auth.require(principal, "admin")
    try:
        items, next_cursor, total = await get_audit_store().page(where, limit, cursor)
    except AuditError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    return AuditEventPage.model_validate({"items": items, "next_cursor": next_cursor, "total": total})


@router.get("/events/export")
async def export_audit_events(
    where: AuditFilter = Depends(_filter), principal: Principal = Depends(auth.current_principal)
) -> StreamingResponse:
    """Every event that matches the filters as a CSV file (no paging)."""
    auth.require(principal, "admin")

    async def rows() -> AsyncIterator[str]:
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(EXPORT_COLUMNS)
        async for event in get_audit_store().stream(where):
            writer.writerow(
                [
                    event["at"].isoformat(),
                    event["actor"]["name"],
                    event["action"],
                    event["resource_type"],
                    event["resource_label"],
                    event["summary"],
                    event["project_id"] or "",
                    event["ip"] or "",
                    event["client"],
                    event["outcome"],
                ]
            )
            yield buffer.getvalue()
            buffer.seek(0)
            buffer.truncate()
        yield buffer.getvalue()

    return StreamingResponse(
        rows(), media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="audit-log.csv"'}
    )


@router.get("/events/{event_id}", response_model=AuditEventDetail)
async def audit_event(event_id: str, principal: Principal = Depends(auth.current_principal)) -> AuditEventDetail:
    """One event with its request id and before/after change."""
    auth.require(principal, "admin")
    try:
        return AuditEventDetail.model_validate(await get_audit_store().get(event_id))
    except AuditError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
