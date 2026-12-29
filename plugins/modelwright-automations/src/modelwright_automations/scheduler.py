"""One pass of the automation scheduler: check every enabled automation's trigger and finish runs whose pipeline run
ended. A pass is a few database reads; file work (dataset counts and checks) runs in worker threads inside the platform,
so the event loop is not blocked. The core's loop (``core/features/automations/scheduler.py``) calls it."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from modelwright_automations.engine import Engine

logger = logging.getLogger(__name__)


async def tick(engine: Engine, now: datetime | None = None) -> int:
    """One pass: fire due automations and advance running ones; returns how many fired."""
    now = now or datetime.now(UTC)
    fired = 0
    for run in await engine.store.running():
        try:
            await engine.advance(run)
        except (LookupError, ValueError, RuntimeError, OSError) as exc:
            logger.warning("Automation run %s could not be advanced: %s", run["id"], exc)
    for automation in await engine.store.list_automations(enabled_only=True):
        try:
            firing = await engine.check(automation, now)
            await engine.store.mark(automation["id"], now, firing is not None)
            if firing is not None:
                await engine.fire(automation, firing)
                fired += 1
        except (LookupError, ValueError, RuntimeError, OSError) as exc:
            logger.warning("Automation %s could not be checked: %s", automation["id"], exc)
    return fired
