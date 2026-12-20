"""Monitoring routes (d21 Monitoring): traffic, latency, class shares and drift of a deployment, its alerts and rules.

Contracts: ``api/schemas/monitoring.py``. Logic: ``core/features/monitoring``. ``deployment_id`` may be ``latest`` (the newest
deployment of the project).
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from backend.api.schemas.base import Page
from backend.api.schemas.monitoring import (
    ALERTS_EXAMPLE,
    AlertRule,
    AlertRuleOptions,
    DeploymentAlert,
    DeploymentMonitoring,
)
from backend.core.features.deployment.deployments import DeploymentNotFoundError
from backend.core.features.monitoring import MonitoringError, MonitoringService
from backend.core.features.monitoring.alerts import rule_options
from backend.core.tenancy.identity.auth import current_project
from backend.dependencies.ship import get_monitoring, page_offset

router = APIRouter(prefix="/deployment/deployments", tags=["monitoring"])


def _error(exc: Exception) -> HTTPException:
    if isinstance(exc, DeploymentNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    return HTTPException(status_code=400, detail=str(exc))


@router.get("/{deployment_id}/metrics", response_model=DeploymentMonitoring)
async def get_metrics(
    deployment_id: str,
    http_request: Request,
    window: Literal["1h", "24h", "7d", "30d"] = Query("24h"),
    monitoring: MonitoringService = Depends(get_monitoring),
) -> dict[str, Any]:
    """Traffic tiles, latency series, prediction distribution and drift of a deployment over a window."""
    try:
        return await monitoring.metrics(current_project(http_request), deployment_id, window)
    except (DeploymentNotFoundError, MonitoringError) as exc:
        raise _error(exc) from exc


@router.get(
    "/{deployment_id}/alerts",
    response_model=Page[DeploymentAlert],
    responses={200: {"content": {"application/json": {"example": ALERTS_EXAMPLE}}}},
)
async def list_alerts(
    deployment_id: str,
    http_request: Request,
    status: Literal["open", "resolved"] | None = Query(None),
    limit: int = Query(20, ge=1, le=200),
    cursor: str | None = Query(None),
    monitoring: MonitoringService = Depends(get_monitoring),
) -> dict[str, Any]:
    """Alert events of a deployment, open first then newest."""
    offset = page_offset(cursor)
    try:
        items, more = await monitoring.alerts(current_project(http_request), deployment_id, status, offset, limit)
    except DeploymentNotFoundError as exc:
        raise _error(exc) from exc
    return {"items": items, "next_cursor": str(offset + limit) if more else None}


@router.get("/{deployment_id}/alert-rules", response_model=list[AlertRule])
async def get_alert_rules(
    deployment_id: str, http_request: Request, monitoring: MonitoringService = Depends(get_monitoring)
) -> list[dict[str, Any]]:
    """Alert rules of a deployment (the defaults until they are edited)."""
    try:
        return await monitoring.rules(current_project(http_request), deployment_id)
    except DeploymentNotFoundError as exc:
        raise _error(exc) from exc


@router.get("/{deployment_id}/alert-rules/options", response_model=AlertRuleOptions)
async def get_alert_rule_options(deployment_id: str) -> dict[str, Any]:
    """The metrics and severities a new alert rule can use, with the values it starts from."""
    return rule_options()


@router.put("/{deployment_id}/alert-rules", response_model=list[AlertRule])
async def put_alert_rules(
    deployment_id: str,
    rules: list[AlertRule],
    http_request: Request,
    monitoring: MonitoringService = Depends(get_monitoring),
) -> list[dict[str, Any]]:
    """Replace every alert rule of a deployment (an empty list restores the defaults)."""
    try:
        return await monitoring.replace_rules(
            current_project(http_request), deployment_id, [r.model_dump() for r in rules]
        )
    except (DeploymentNotFoundError, MonitoringError) as exc:
        raise _error(exc) from exc
