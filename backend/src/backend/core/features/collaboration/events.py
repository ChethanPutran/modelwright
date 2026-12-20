"""Stored notifications for things that happen outside a request: a deployment turning unhealthy, a sweep or a data
import ending (ISS-0293). The code that sees the event calls one of these; a failure to store a notification is logged
and never breaks the job that caused it.

Whom they reach: the person who started the sweep or import; for a deployment, its creator and the project's
maintainers and admins (the people who can act on it). Whether a user sees a kind is their own setting
(``kinds``), applied when notifications are read.
"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any

from sqlalchemy.exc import SQLAlchemyError

from backend.core.features.collaboration.store import CollaborationStore
from backend.core.tenancy.identity.store import get_identity_store
from backend.core.tenancy.projects import DEFAULT_PROJECT

logger = logging.getLogger(__name__)

STEWARD_ROLES = ("admin", "maintainer")
TEXT_CHARS = 200
# A deployment that stays unhealthy is reported again no sooner than this.
UNHEALTHY_REPEAT = timedelta(hours=6)


async def stewards(project_id: str, *extra: str | None) -> list[str]:
    """Ids of the people who look after a project (maintainers and admins) plus ``extra`` (e.g. the creator)."""
    identity = get_identity_store()
    try:
        if project_id == DEFAULT_PROJECT:
            people = [u for u in await identity.list_users() if not u["disabled"]]
            ids = [str(u["id"]) for u in people if u["role"] in STEWARD_ROLES]
        else:
            ids = [str(m["user_id"]) for m in await identity.members(project_id) if m["role"] in STEWARD_ROLES]
    except SQLAlchemyError:
        logger.exception("Could not read the members of project %s for a notification", project_id)
        ids = []
    return list(dict.fromkeys([*(e for e in extra if e), *ids]))


async def deliver(
    store: CollaborationStore,
    project_id: str,
    user_ids: list[str],
    item: dict[str, Any],
    not_again_within: timedelta | None = None,
) -> None:
    """Store ``item`` for each user; logs instead of raising."""
    try:
        await store.add_notifications(project_id, user_ids, item, not_again_within)
    except SQLAlchemyError:
        logger.exception("Could not store the %s notification for project %s", item.get("kind"), project_id)


def deployment_unhealthy(deployment_id: str, name: str, reason: str) -> dict[str, Any]:
    return {
        "kind": "deployment_unhealthy",
        "category": "alert",
        "severity": "error",
        "title": f"Deployment {name} is unhealthy",
        "text": reason[:TEXT_CHARS],
        "target": {"kind": "deployment", "id": deployment_id, "label": name},
    }


def sweep_ended(sweep: dict[str, Any], failed: bool, text: str) -> dict[str, Any]:
    return {
        "kind": "sweep_failed" if failed else "sweep_finished",
        "category": "alert" if failed else "info",
        "severity": "error" if failed else "success",
        "title": f"Sweep {sweep['name']} " + ("failed" if failed else "finished"),
        "text": text[:TEXT_CHARS],
        "target": {"kind": "sweep", "id": sweep["id"], "label": sweep["name"]},
    }


def import_ended(ref: str, project_id: str, failed: bool, text: str, dataset: tuple[str, str] | None) -> dict[str, Any]:
    """``dataset`` is (id, name) of the imported dataset, which a finished import opens; a failed one opens the project."""
    target = (
        {"kind": "dataset", "id": dataset[0], "label": dataset[1]}
        if dataset and not failed
        else {"kind": "project", "id": project_id, "label": ref}
    )
    return {
        "kind": "import_failed" if failed else "import_finished",
        "category": "alert" if failed else "info",
        "severity": "error" if failed else "success",
        "title": f"Import of {ref} " + ("failed" if failed else "finished"),
        "text": text[:TEXT_CHARS],
        "target": target,
    }
