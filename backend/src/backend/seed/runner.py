"""Runs the demo areas once, in dependency order; a second run finds the project and changes nothing."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from backend.controllers.recipe_controller import RecipeController
from backend.core.features.labeling.service import LabelingService
from backend.core.features.labeling.store import get_labeling_store
from backend.core.platform.config import settings
from backend.dependencies.data import get_data_jobs, get_dataset_store
from backend.seed import data, deployment, project, studio, training
from backend.seed.context import SeedContext

logger = logging.getLogger(__name__)


@dataclass
class SeedReport:
    """What a run did: ``already_seeded`` when the demo project was there, else the records made per kind."""

    project_id: str
    already_seeded: bool
    created: dict[str, int] = field(default_factory=dict)
    deployment_id: str | None = None


async def seed_demo(deploy: bool = False) -> SeedReport:
    """Create the demo project and fill its areas. Safe to repeat. ``deploy`` also trains, deploys and monitors a
    model in Docker (``deployment.seed_deployment``); it can be added to a demo made without it."""
    from backend.api.routes.model_studio import get_model_studio_controller

    identity = project.identity_store()
    user_id = await project.demo_user(identity)
    found = await project.existing_project(identity, user_id)
    datasets = get_dataset_store()
    graphs = get_model_studio_controller().store
    if found is not None:
        logger.info("Demo data already present in project %s", found["id"])
        report = SeedReport(project_id=str(found["id"]), already_seeded=True)
        if deploy and not await project.has_pipeline(report.project_id, project.DEPLOY_PIPELINE):
            await _deploy(await project.context_of(found, datasets, graphs, user_id), report)
        return report
    ctx: SeedContext = await project.create_project(identity, datasets, graphs, user_id)
    ctx.count("projects")
    ctx.count("datasets")
    ctx.count("pipelines")
    try:
        training.seed_recipe(ctx, RecipeController())
        await training.seed_sweep(ctx)
        await data.seed_labeling(ctx, LabelingService(get_labeling_store(), datasets, get_data_jobs()))
        await data.seed_connection(ctx)
        await studio.seed_automation(ctx)
    except Exception:
        # A half-made demo would make the next run think it is complete: remove the project so a rerun starts over.
        logger.exception("Seeding failed; removing the half-made demo project %s", ctx.project_id)
        await identity.delete_project(ctx.project_id)
        raise
    logger.info("Demo data created in project %s under %s: %s", ctx.project_id, settings.RUNTIME_PATH, ctx.created)
    report = SeedReport(project_id=ctx.project_id, already_seeded=False, created=ctx.created)
    if deploy:
        await _deploy(ctx, report)
    return report


async def _deploy(ctx: SeedContext, report: SeedReport) -> None:
    """The Docker step. A failure leaves the rest of the demo in place; run again with ``deploy`` to retry."""
    report.deployment_id = await deployment.seed_deployment(ctx)
    report.created.update(ctx.created)
