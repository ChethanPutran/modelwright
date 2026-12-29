"""The automation scheduler: a loop started in the API lifespan that asks the automations plugin for one pass every
minute. The plugin is looked up on every pass, so installing or switching it off takes effect without a restart. While it
is not there nothing fires, and the log says so once when the project data holds enabled automations."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

from sqlalchemy.exc import SQLAlchemyError

from backend.core.features.automations.contract import AUTOMATIONS, AutomationService
from backend.core.features.automations.store import AutomationStore
from backend.core.platform.features import FEATURES, Feature

logger = logging.getLogger(__name__)

TICK_SECONDS = 60


async def scheduler_pass(
    store: AutomationStore, make_service: Callable[[Feature], AutomationService], warned: bool = False
) -> bool:
    """One pass; returns whether the missing plugin has been reported (``warned`` is the last pass's answer)."""
    feature = FEATURES.get(AUTOMATIONS)
    if feature is not None:
        await make_service(feature).tick()
        return False
    if not warned and (waiting := len(await store.list_automations(enabled_only=True))):
        logger.warning(
            "%d enabled automation(s) do not run: install or enable the Automations plugin on the Plugins screen",
            waiting,
        )
        return True
    return warned


async def run_scheduler(
    get_store: Callable[[], AutomationStore],
    make_service: Callable[[Feature], AutomationService],
    interval: float = TICK_SECONDS,
) -> None:
    """Pass after pass until cancelled (lifespan shutdown)."""
    logger.info("Automation scheduler started (every %ss)", interval)
    warned = False
    while True:
        try:
            warned = await scheduler_pass(get_store(), make_service, warned)
        except SQLAlchemyError as exc:
            logger.error("Automation scheduler pass failed: %s", exc)
        await asyncio.sleep(interval)
