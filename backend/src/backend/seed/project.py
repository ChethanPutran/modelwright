"""The sample project of the demo: the project, its generated dataset, a Model Studio graph and a saved pipeline."""

from __future__ import annotations

import logging
from typing import Any

from backend.core.engines.model_studio.store import ModelGraphStore
from backend.core.features.samples import SampleProjects
from backend.core.features.samples.catalog import sample
from backend.core.features.workspace.store import get_workspace_store
from backend.core.tenancy.identity.store import IdentityStore, Principal, get_identity_store
from backend.seed.context import DEMO_USER_NAME, DEMO_USER_SUBJECT, SeedContext

logger = logging.getLogger(__name__)

SAMPLE_ID = "shapes"
DEPLOY_PIPELINE = "Shapes: train and deploy"  # made by seed.deployment
PROJECT_NAME = "Demo project"
DESCRIPTION = (
    "Demo data made by `python -m backend.seed`: real CPU runs of a small shapes classifier (completed, failed and "
    "stopped), its registered versions, evaluations and batch scores, plus a stopped sweep and a disabled automation."
)


def admin_principal(user_id: str) -> Principal:
    """The demo user acting as an admin (used to read all projects)."""
    return Principal(subject=DEMO_USER_SUBJECT, name=DEMO_USER_NAME, role="admin", via="anonymous", user_id=user_id)


async def existing_project(identity: IdentityStore, user_id: str) -> dict[str, Any] | None:
    """The demo project when an earlier run made it."""
    for project in await identity.projects_for(admin_principal(user_id)):
        if project["name"] == PROJECT_NAME:
            return project
    return None


async def create_project(identity: IdentityStore, datasets: Any, graphs: ModelGraphStore, user_id: str) -> SeedContext:
    """Create the sample project with its dataset, graph and saved pipeline; returns the context for the other areas."""
    author = {"user_id": user_id, "name": DEMO_USER_NAME}
    samples = SampleProjects(identity, datasets, graphs, get_workspace_store())
    created = await samples.instantiate(SAMPLE_ID, user_id, author)
    project_id = str(created["project"]["id"])
    # The onboarding sample uses the title "Shapes (sample)"; the demo has its own name so each can exist alone.
    await identity.update_project(project_id, PROJECT_NAME, DESCRIPTION)
    dataset = datasets.list(project_id)[0]
    graph_ids = [g["id"] for g in graphs.list(project_id)]
    logger.info("Demo project %s created (dataset %s)", project_id, dataset["id"])
    return SeedContext(
        project_id=project_id,
        user_id=user_id,
        user_name=DEMO_USER_NAME,
        dataset=dataset,
        graph_id=str(graph_ids[0]) if graph_ids else None,
        pipeline_id=str(created["pipeline_id"]),
    )


async def demo_user(identity: IdentityStore) -> str:
    """The id of the user that owns the demo records (created once)."""
    user = await identity.upsert_user(DEMO_USER_SUBJECT, DEMO_USER_NAME, "admin")
    return str(user["id"])


def identity_store() -> IdentityStore:
    """The process's identity store."""
    return get_identity_store()


async def context_of(found: dict[str, Any], datasets: Any, graphs: ModelGraphStore, user_id: str) -> SeedContext:
    """The context of a demo project an earlier run made (to add an area to it)."""
    project_id = str(found["id"])
    graph_ids = [g["id"] for g in graphs.list(project_id)]
    base_name = sample(SAMPLE_ID).title  # the sample saves its pipeline under its title; the demo adds others
    base = next(d for d in await get_workspace_store().list_definitions(project_id) if d["name"] == base_name)
    return SeedContext(
        project_id=project_id,
        user_id=user_id,
        user_name=DEMO_USER_NAME,
        dataset=datasets.list(project_id)[0],
        graph_id=str(graph_ids[0]) if graph_ids else None,
        pipeline_id=str(base["id"]),
    )


async def has_pipeline(project_id: str, name: str) -> bool:
    """Whether the project has a saved pipeline with this name."""
    return any(d["name"] == name for d in await get_workspace_store().list_definitions(project_id))
