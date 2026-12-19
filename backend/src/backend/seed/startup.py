"""Demo data on first start (``SEED_DEMO_ON_FIRST_START``, off by default): the API seeds an empty database itself.

"Empty" means the identity store has no project besides the shared default one, so an installation someone has
started using is never touched. The seed runs as a background task of the running app, through its own API, so the
server answers while the demo runs train (about a minute on a CPU).
"""

from __future__ import annotations

import logging

from fastapi import FastAPI
from sqlalchemy.exc import SQLAlchemyError

from backend.core.platform.config import settings
from backend.core.tenancy.identity.store import ANONYMOUS
from backend.core.tenancy.projects import DEFAULT_PROJECT
from backend.seed import project
from backend.seed.client import SeedApiError
from backend.seed.runner import seed_demo
from backend.seed.runs import SeedRunError

logger = logging.getLogger(__name__)


async def database_is_empty() -> bool:
    """Whether no project but the default one exists."""
    projects = await project.identity_store().projects_for(ANONYMOUS)  # an admin: sees every project
    return all(p["id"] == DEFAULT_PROJECT for p in projects)


async def seed_on_first_start(api: FastAPI) -> None:
    """Seed the demo when the setting is on and the database is empty; a failure is logged, the server keeps running."""
    if not settings.SEED_DEMO_ON_FIRST_START:
        return
    try:
        if not await database_is_empty():
            logger.info("SEED_DEMO_ON_FIRST_START: the database has projects already; no demo data added")
            return
        logger.info("SEED_DEMO_ON_FIRST_START: the database is empty; adding the demo project")
        report = await seed_demo(api=api)
        logger.info("Demo project %s seeded on first start: %s", report.project_id, report.created)
    except (SeedApiError, SeedRunError, SQLAlchemyError, OSError, ValueError) as exc:
        logger.error("Seeding the demo on first start failed: %s", exc)
