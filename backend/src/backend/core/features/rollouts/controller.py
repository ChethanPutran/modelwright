"""The rollout controller: run after every metrics collection (``MetricsCollector.after_tick``).

A rollout whose candidate is not up, is not being started by this process and began over ``START_GRACE`` ago was
cut off by a restart: it fails.
For each running or paused rollout whose candidate is up:

1. send the current split to the replicas again (a restarted replica forgets it);
2. running only: when the current stage has run ``rollback_after_minutes``, check the guardrails over that trailing
   window of the candidate's own buckets; a failing one rolls the rollout back automatically;
3. running only: when the stage's soak time is over and every measured guardrail passes (with enough requests), move to
   the next stage, or complete after the last one. ``Promote`` on the screen skips the wait.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

from backend.core.features.deployment.deployments import DeploymentNotFoundError
from backend.core.features.rollouts import guardrails
from backend.core.features.rollouts.engine import RolloutEngine, current_stage, minute_floor
from backend.core.features.rollouts.plans import DEFAULT_ROLLBACK_AFTER_MINUTES
from backend.core.features.rollouts.traffic import TrafficError

logger = logging.getLogger(__name__)

# A rollout still starting its candidate this long after it began is taken as cut off. Before that it may be started
# by another process on the same database (the demo seed next to the running API, a second API replica), whose
# in-process "starting" mark this process cannot see (ISS-0351).
START_GRACE = timedelta(minutes=30)


class RolloutController:
    """Advances, holds or rolls back active rollouts from the candidate's metrics."""

    def __init__(self, engine: RolloutEngine) -> None:
        self.engine = engine

    async def tick(self, now: datetime) -> None:
        """One pass over every active rollout."""
        for rollout in await self.engine.store.active():
            stage = current_stage(rollout)
            if stage is None or stage["started_at"] is None:
                began = rollout.get("started_at")
                recent = began is not None and now - began < START_GRACE
                if not recent and not self.engine.starting(rollout["rollout_id"]):
                    logger.warning("Rollout %s: its candidate start was interrupted", rollout["rollout_id"])
                    await self.engine.fail_interrupted(rollout, now)
                continue  # otherwise the candidate is still starting
            try:
                step = await self.engine.deployments.step(rollout["project_id"], rollout["deployment_id"])
            except DeploymentNotFoundError:
                logger.warning("Rollout %s: its deployment is gone", rollout["rollout_id"])
                continue
            version = rollout["candidate_version"]
            try:
                await self.engine.traffic.set_split(step, version, rollout["candidate_percent"])
            except TrafficError as exc:
                logger.warning("Rollout %s: could not refresh the split: %s", rollout["rollout_id"], exc)
            if rollout["status"] != "running":
                continue
            try:
                await self._decide(rollout, stage, now)
            except TrafficError as exc:
                logger.warning("Rollout %s: %s", rollout["rollout_id"], exc)

    async def _decide(self, rollout: dict[str, Any], stage: dict[str, Any], now: datetime) -> None:
        elapsed = now - stage["started_at"]
        version = rollout["candidate_version"]
        rules = rollout["guardrails"]
        after = timedelta(minutes=rollout["rollback_after_minutes"] or DEFAULT_ROLLBACK_AFTER_MINUTES)
        monitoring = self.engine.monitoring
        if elapsed >= after:
            recent = await monitoring.buckets(
                rollout["deployment_id"], minute_floor(max(stage["started_at"], now - after)), model_version=version
            )
            failing = [c for c in (guardrails.check(g, recent, version) for g in rules) if c["status"] == "failing"]
            if failing:
                reason = "; ".join(f"{c['label']} {c['detail']}" for c in failing)
                logger.warning("Rollout %s rolls back: %s", rollout["rollout_id"], reason)
                await self.engine.rollback(rollout, now, reason=reason)
                return
        if elapsed < timedelta(minutes=stage["soak_minutes"]):
            return
        soaked = await monitoring.buckets(
            rollout["deployment_id"], minute_floor(stage["started_at"]), model_version=version
        )
        checks = [guardrails.check(g, soaked, version) for g in rules if g["metric"] in guardrails.MEASURED]
        if all(c["status"] == "passing" for c in checks):
            await self.engine.advance(rollout, now)
