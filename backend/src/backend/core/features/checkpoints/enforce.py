"""Keeping a project within its checkpoint quota after a training step ends (ISS-0136).

Best effort: a failure is logged and never fails the step. Reads the project's recent runs from the run store (a second
connection to the same database, as the settings store does) and deletes the oldest checkpoints of finished steps."""

from __future__ import annotations

import asyncio
import logging

from sqlalchemy.exc import SQLAlchemyError

from backend.core.engines.ml.training.retention import DEFAULT_POLICY, RetentionPolicy
from backend.core.features.checkpoints.store import get_project_settings_store
from backend.core.features.checkpoints.sweep import enforce_quota
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.platform.database.base import default_url

logger = logging.getLogger(__name__)

QUOTA_RUN_SCAN = 200  # newest runs of the project whose checkpoints count toward the quota


async def project_policy(project_id: str) -> RetentionPolicy:
    """The project's retention policy; the default when it cannot be read."""
    try:
        return await get_project_settings_store().retention(project_id)
    except (SQLAlchemyError, OSError) as exc:
        logger.warning("Could not read the checkpoint retention policy; keeping the default: %s", exc)
        return DEFAULT_POLICY


async def enforce_project_quota(project_id: str) -> None:
    """Prune the project's oldest finished checkpoints when it is over its quota; a no-op without a quota."""
    settings_store = get_project_settings_store()
    try:
        quota = await settings_store.quota(project_id)
        if quota is None:
            return
        policy = await settings_store.retention(project_id)
        runs_store = RunStore(default_url())
        try:
            runs = await runs_store.list(limit=QUOTA_RUN_SCAN, project_id=project_id)
        finally:
            await runs_store.close()
        freed = await asyncio.to_thread(enforce_quota, runs, quota, policy)
    except (SQLAlchemyError, OSError) as exc:
        logger.warning("Could not enforce the checkpoint quota of project %s: %s", project_id, exc)
        return
    if freed["checkpoints"]:
        logger.info("Project %s was over its checkpoint quota: deleted %s", project_id, freed)
