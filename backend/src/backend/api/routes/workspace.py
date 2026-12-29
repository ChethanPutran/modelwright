"""Workspace routes of the current project (X-Project-Id): sidebar, empty states, activity, notifications, search.

Contracts: d21 "Sidebar", "EmptyStates", "Overview", "Notifications" and "CommandPalette" (models in
``api/schemas/workspace.py``, ``empty_states.py`` and ``notifications.py``). Everything is derived from the stores; only notification read state is written.
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from backend.api.schemas.base import Page
from backend.api.schemas.empty_states import ProjectEmptyStates
from backend.api.schemas.notifications import (
    ActivityEvent,
    Notification,
    NotificationCounts,
    NotificationSettings,
    NotificationSettingsUpdate,
    NotificationUpdate,
)
from backend.api.schemas.workspace import (
    ACTIVITY_EXAMPLE,
    NOTIFICATIONS_EXAMPLE,
    SEARCH_EXAMPLE,
    OnboardingChecklist,
    ProductTour,
    SearchGroup,
    SidebarSummary,
)
from backend.controllers.workspace_controller import WorkspaceController
from backend.core.features.collaboration import kinds
from backend.core.features.samples import guided_projects
from backend.core.features.workspace import notifications as notification_rules
from backend.core.features.workspace.overview import page
from backend.core.features.workspace.store import get_workspace_store
from backend.core.features.workspace.tour import product_tour
from backend.core.tenancy.audit.events import annotate
from backend.core.tenancy.identity.auth import current_principal, current_project
from backend.core.tenancy.preferences import get_preference_store

router = APIRouter(tags=["workspace"])

_controller = WorkspaceController()
NotificationFilter = Literal["all", "mentions", "alerts"]
PAGE_LIMIT_MAX = 100
SEARCH_LIMIT_MAX = 20


def get_workspace_controller() -> WorkspaceController:
    return _controller


@router.get("/workspace/sidebar", response_model=SidebarSummary)
async def get_sidebar(
    request: Request, controller: WorkspaceController = Depends(get_workspace_controller)
) -> SidebarSummary:
    """Counts next to the sidebar items that have a store behind them (others are left out), the compute line and
    the executor line."""
    return SidebarSummary.model_validate(await controller.sidebar(current_project(request)))


@router.get("/workspace/empty-states", response_model=ProjectEmptyStates)
async def get_empty_states(
    request: Request, controller: WorkspaceController = Depends(get_workspace_controller)
) -> ProjectEmptyStates:
    return ProjectEmptyStates.model_validate(await controller.empty_states(current_project(request)))


def _example(value: object) -> dict[int | str, dict[str, object]]:
    """A whole response as the operation's example in /docs (the design's data)."""
    return {200: {"content": {"application/json": {"example": value}}}}


@router.get(
    "/activity",
    response_model=Page[ActivityEvent],
    responses=_example({"items": ACTIVITY_EXAMPLE, "next_cursor": "ev_790"}),
)
async def get_activity(
    request: Request,
    limit: int = Query(20, ge=1, le=PAGE_LIMIT_MAX),
    cursor: str | None = Query(None),
    controller: WorkspaceController = Depends(get_workspace_controller),
) -> Page[ActivityEvent]:
    """The project's activity, newest first: runs started, finished and failed, datasets uploaded."""
    return Page[ActivityEvent].model_validate(await controller.activity(current_project(request), limit, cursor))


@router.get(
    "/notifications",
    response_model=Page[Notification],
    responses=_example({"items": NOTIFICATIONS_EXAMPLE, "next_cursor": "n_3270"}),
)
async def list_notifications(
    request: Request,
    filter_name: NotificationFilter = Query("all", alias="filter"),
    unread_only: bool = Query(False),
    limit: int = Query(20, ge=1, le=PAGE_LIMIT_MAX),
    cursor: str | None = Query(None),
    controller: WorkspaceController = Depends(get_workspace_controller),
) -> Page[Notification]:
    """The caller's notifications in the current project, newest first."""
    found = await controller.notifications(current_principal(request), current_project(request))
    chosen = notification_rules.matching(found, filter_name, unread_only)
    return Page[Notification].model_validate(page(chosen, limit, cursor))


@router.get("/notifications/counts", response_model=NotificationCounts)
async def notification_counts(
    request: Request, controller: WorkspaceController = Depends(get_workspace_controller)
) -> NotificationCounts:
    found = await controller.notifications(current_principal(request), current_project(request))
    return NotificationCounts.model_validate(notification_rules.counts(found))


@router.get("/notification-settings", response_model=NotificationSettings)
async def get_notification_settings(request: Request) -> NotificationSettings:
    """Which kinds of notification the caller receives: every kind the platform sends, with its group, label and
    whether it is on. Stored per user."""
    disabled = await get_preference_store().disabled_notification_kinds(current_principal(request).subject)
    return NotificationSettings.model_validate({"kinds": kinds.options(disabled)})


@router.put("/notification-settings", response_model=NotificationSettings)
async def put_notification_settings(body: NotificationSettingsUpdate, request: Request) -> NotificationSettings:
    """Turn kinds on or off for the caller (any role: it changes only what the caller sees). A kind that is turned
    off is hidden from the list and the unread counts; nothing is deleted, so turning it on shows it again."""
    wrong = kinds.unknown(list(body.kinds))
    if wrong:
        raise HTTPException(status_code=422, detail=f"Unknown notification kind(s): {', '.join(wrong)}")
    store, subject = get_preference_store(), current_principal(request).subject
    before = set(await store.disabled_notification_kinds(subject))
    off = (before | {k for k, on in body.kinds.items() if not on}) - {k for k, on in body.kinds.items() if on}
    saved = await store.set_disabled_notification_kinds(subject, sorted(off))
    changed = sorted(before ^ set(saved))
    annotate(
        request, resource_id=subject, resource_label="Notification settings", summary=", ".join(changed) or "no change"
    )
    return NotificationSettings.model_validate({"kinds": kinds.options(saved)})


@router.patch("/notifications/{notification_id}", response_model=Notification)
async def update_notification(
    notification_id: str,
    body: NotificationUpdate,
    request: Request,
    controller: WorkspaceController = Depends(get_workspace_controller),
) -> Notification:
    """Mark one read or unread (for the caller only)."""
    principal, project_id = current_principal(request), current_project(request)
    found = await controller.notifications(principal, project_id)
    item = next((n for n in found if n["id"] == notification_id), None)
    if item is None:
        raise HTTPException(status_code=404, detail=f"No notification {notification_id!r} in this project")
    await get_workspace_store().set_read(principal.subject, project_id, [notification_id], body.read)
    return Notification.model_validate({**item, "read": body.read})


@router.post("/notifications/read-all", response_model=NotificationCounts)
async def read_all_notifications(
    request: Request,
    filter_name: NotificationFilter = Query("all", alias="filter"),
    controller: WorkspaceController = Depends(get_workspace_controller),
) -> NotificationCounts:
    """Mark every unread notification (of one filter) read; returns the new counts."""
    principal, project_id = current_principal(request), current_project(request)
    found = await controller.notifications(principal, project_id)
    unread = notification_rules.matching(found, filter_name, unread_only=True)
    await get_workspace_store().set_read(principal.subject, project_id, [n["id"] for n in unread], True)
    marked = {n["id"] for n in unread}
    return NotificationCounts.model_validate(
        notification_rules.counts([{**n, "read": n["read"] or n["id"] in marked} for n in found])
    )


@router.get("/search", response_model=list[SearchGroup], responses=_example(SEARCH_EXAMPLE))
async def search(
    request: Request,
    q: str = Query("", max_length=200),
    scope: Literal["all", "actions", "runs", "people"] = Query("all"),
    limit: int = Query(5, ge=1, le=SEARCH_LIMIT_MAX),
    controller: WorkspaceController = Depends(get_workspace_controller),
) -> list[SearchGroup]:
    """Grouped quick-open results in the current project."""
    groups = await controller.search(current_project(request), q, scope, limit)
    return [SearchGroup.model_validate(g) for g in groups]


@router.get("/onboarding", response_model=OnboardingChecklist)
async def get_onboarding(
    request: Request, controller: WorkspaceController = Depends(get_workspace_controller)
) -> OnboardingChecklist:
    """Getting-started checklist for the caller, with what is already done."""
    checklist = await controller.onboarding(current_principal(request), current_project(request))
    return OnboardingChecklist.model_validate(checklist)


@router.post("/onboarding/dismiss", response_model=OnboardingChecklist)
async def dismiss_onboarding(
    request: Request, controller: WorkspaceController = Depends(get_workspace_controller)
) -> OnboardingChecklist:
    """ "Skip for now" on the first-run page: remembered for the caller on the server, so the projects home stops
    opening it by itself in every browser (ISS-0130). The checklist stays reachable."""
    checklist = await controller.dismiss_onboarding(current_principal(request), current_project(request))
    return OnboardingChecklist.model_validate(checklist)


@router.get("/onboarding/tour", response_model=ProductTour)
async def get_tour(request: Request) -> ProductTour:
    """The product tour's screens and steps, in order, and the guided projects. Compute and Settings, which only
    platform admins see, are left out for everyone else."""
    guides = guided_projects()
    tour = product_tour(admin=current_principal(request).can("admin"))
    return ProductTour.model_validate({**tour, "guided_project": guides[0], "guided_projects": guides})


@router.post("/onboarding/tour/complete", response_model=OnboardingChecklist)
async def complete_tour(
    request: Request, controller: WorkspaceController = Depends(get_workspace_controller)
) -> OnboardingChecklist:
    """The caller finished or skipped the product tour: it no longer starts by itself, in any browser. The Help menu
    can still start it."""
    checklist = await controller.complete_tour(current_principal(request), current_project(request))
    return OnboardingChecklist.model_validate(checklist)
