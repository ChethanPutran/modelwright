"""Runs the demo areas once, in dependency order; a second run finds the project and changes nothing."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from fastapi import FastAPI

from backend.controllers.recipe_controller import RecipeController
from backend.core.features.automations import AUTOMATIONS
from backend.core.features.labeling import LABELING
from backend.core.platform.config import settings
from backend.core.platform.features import FEATURES
from backend.dependencies.data import get_data_jobs, get_dataset_store, get_labeling_service
from backend.seed import data, deployment, extras, history, models, people, project, studio, training, workshop
from backend.seed.client import running_app, seed_client
from backend.seed.context import SeedContext

logger = logging.getLogger(__name__)


@dataclass
class SeedReport:
    """What a run did: ``already_seeded`` when the demo project was there, else the records made per kind."""

    project_id: str
    already_seeded: bool
    created: dict[str, int] = field(default_factory=dict)
    deployment_id: str | None = None


async def seed_demo(deploy: bool = False, api: FastAPI | None = None) -> SeedReport:
    """Create the demo project and fill its areas. Safe to repeat. ``deploy`` also trains, deploys and monitors a
    model in Docker (``deployment.seed_deployment``); it can be added to a demo made without it.

    The activity areas (runs, models, people, ...) go through the API of ``api``, a running app (the server seeding
    itself on first start); without one the app's lifespan is started here for the duration of the seed."""
    async with running_app(start=api is None) as app:
        return await _seed(app, deploy)


async def _seed(api: FastAPI, deploy: bool) -> SeedReport:
    from backend.api.routes.model_studio import get_model_studio_controller

    identity = project.identity_store()
    user_id = await project.demo_user(identity)
    found = await project.existing_project(identity, user_id)
    datasets = get_dataset_store()
    graphs = get_model_studio_controller().store
    if found is not None:
        logger.info("Demo data already present in project %s", found["id"])
        report = SeedReport(project_id=str(found["id"]), already_seeded=True)
        if not await project.has_pipeline(report.project_id, history.FULL_PIPELINE):
            # A demo made before the activity areas existed: add them (a failure leaves what was made; see ISS-0224).
            existing = await project.context_of(found, datasets, graphs, user_id)
            await _activity(api, existing)
            report.created.update(existing.created)
        else:
            # A demo made before the extra rows existed: top it up (each part skips what is there).
            existing = await project.context_of(found, datasets, graphs, user_id)
            async with seed_client(api, existing.project_id) as client:
                await extras.seed_extras(client, existing)
            report.created.update(existing.created)
        if deploy and not await project.has_pipeline(report.project_id, project.DEPLOY_PIPELINE):
            await _deploy(await project.context_of(found, datasets, graphs, user_id), report)
        return report
    ctx = await project.create_project(identity, datasets, graphs, user_id)
    ctx.count("projects")
    ctx.count("datasets")
    ctx.count("pipelines")
    try:
        training.seed_recipe(ctx, RecipeController())
        await training.seed_sweep(ctx)
        if LABELING in FEATURES:
            await data.seed_labeling(ctx, get_labeling_service(datasets, get_data_jobs()))
        else:
            logger.info("No labeling task in the demo: the Labeling plugin is not installed")
        await data.seed_connection(ctx)
        if AUTOMATIONS in FEATURES:
            await studio.seed_automation(ctx)
        else:
            logger.info("No automations in the demo: the Automations plugin is not installed")
        await _activity(api, ctx)
    except Exception:
        # A half-made demo would make the next run think it is complete: remove the project so a rerun starts over.
        logger.exception("Seeding failed; removing the half-made demo project %s", ctx.project_id)
        await identity.delete_project(ctx.project_id)
        await people.remove_people(identity, ctx)
        raise
    logger.info("Demo data created in project %s under %s: %s", ctx.project_id, settings.RUNTIME_PATH, ctx.created)
    report = SeedReport(project_id=ctx.project_id, already_seeded=False, created=ctx.created)
    if deploy:
        await _deploy(ctx, report)
    return report


async def _activity(api: FastAPI, ctx: SeedContext) -> None:
    """The areas made through the API: people and secrets, a custom component, a data pipeline build, the run
    history, the model registry, a manual automation run and a bundle export."""
    async with seed_client(api, ctx.project_id) as client:
        await people.seed_people(client, ctx)
        await workshop.seed_custom_component(client, ctx)
        await workshop.seed_data_pipeline(client, ctx)
        runs = history.RunHistory()
        await history.seed_problem_runs(client, ctx, runs)
        await history.seed_full_run(client, ctx, runs)
        await models.seed_production_model(client, ctx, runs)
        await history.seed_base_runs(client, ctx, runs)
        await models.seed_candidate_versions(client, ctx, runs)
        if AUTOMATIONS in FEATURES:
            await workshop.seed_automation_run(client, ctx)
        await workshop.seed_bundle_export(client, ctx)
        await extras.seed_extras(client, ctx)


async def _deploy(ctx: SeedContext, report: SeedReport) -> None:
    """The Docker step. A failure leaves the rest of the demo in place; run again with ``deploy`` to retry."""
    report.deployment_id = await deployment.seed_deployment(ctx)
    report.created.update(ctx.created)
