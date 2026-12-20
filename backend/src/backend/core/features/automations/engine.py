"""Evaluating automations: whether a trigger fires, whether the conditions hold, and running the actions.

A firing becomes an ``automation_runs`` row. ``run_pipeline`` starts a run and leaves the row ``running``; the
actions after it (promote, notify) run when that pipeline run ends (``advance``, called by the scheduler).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from backend.core.features.automations import cron
from backend.core.features.automations.platform import Platform
from backend.core.features.automations.steps import trigger_cron
from backend.core.features.automations.store import AutomationStore

logger = logging.getLogger(__name__)

ACTIVE = ("pending", "running", "paused", "queued")
FINISHED = ("completed", "failed", "cancelled")


@dataclass
class Firing:
    summary: str
    dataset_id: str | None = None


def _time(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    return None


class Engine:
    """Checks triggers, conditions and actions of automations over one platform and one store."""

    def __init__(self, store: AutomationStore, platform: Platform) -> None:
        self.store = store
        self.platform = platform

    # --- triggers ---------------------------------------------------------------------------------------------------

    async def check(self, automation: dict[str, Any], now: datetime) -> Firing | None:
        """Whether the trigger fires at ``now`` (since the last check)."""
        trigger = automation["trigger"]
        since = automation["last_checked_at"] or automation["created_at"]
        schedule = trigger_cron(trigger)
        if schedule is not None and not cron.due(schedule, since, now):
            return None
        if trigger["type"] == "schedule":
            return Firing(f"Scheduled · {cron.describe(schedule)}" if schedule else "Scheduled")
        if trigger["type"] == "run_completed":
            return await self._run_ended(automation["project_id"], trigger["config"], since, now)
        if trigger["type"] == "target_not_met":
            return await self._target_missed(automation, trigger["config"], since, now)
        if trigger["type"] == "drift":
            return await self._drifting(automation, trigger["config"], since)
        if trigger["type"] == "dependency_changed":
            return await self._inputs_changed(automation, trigger["config"])
        if trigger["type"] == "dataset_change":
            return await self._new_version(automation, trigger["config"])
        return None

    async def _run_ended(
        self, project_id: str, config: dict[str, Any], since: datetime, now: datetime
    ) -> Firing | None:
        wanted = config.get("outcome", "completed")
        for run in await self.platform.runs(project_id):
            ended = _time(run.get("ended_at"))
            if run.get("pipeline_id") != config["pipeline_id"] or ended is None or not since < ended <= now:
                continue
            if (wanted == "any" and run.get("status") in FINISHED) or run.get("status") == wanted:
                number = run.get("run_number")
                return Firing(f"Run #{number} {run.get('status')}" if number else f"A run {run.get('status')}")
        return None

    async def _target_missed(
        self, automation: dict[str, Any], config: dict[str, Any], since: datetime, now: datetime
    ) -> Firing | None:
        """A run of the pipeline finished since the last check and its training step ended without its target
        (``signals.target_met`` is false); stops once the automation has run ``max_runs`` times (the retrain budget)."""
        budget = int(config.get("max_runs", 3))
        if len(await self.store.runs(automation["id"], budget)) >= budget:
            return None
        for run in await self.platform.runs(automation["project_id"]):
            ended = _time(run.get("ended_at"))
            if run.get("pipeline_id") != config["pipeline_id"] or ended is None or not since < ended <= now:
                continue
            if run.get("status") != "completed":
                continue
            if any((s.get("signals") or {}).get("target_met") is False for s in run.get("steps") or []):
                number = run.get("run_number")
                return Firing(f"Run #{number} missed its target" if number else "A run missed its target")
        return None

    async def _drifting(self, automation: dict[str, Any], config: dict[str, Any], since: datetime) -> Firing | None:
        """A drift measurement of the deployment since the last check at or above the level."""
        wanted = {"critical"} if config.get("level", "critical") == "critical" else {"warning", "critical"}
        try:
            rows = await self.platform.drift(automation["project_id"], config["deployment_id"], since)
        except LookupError:
            return None  # the deployment is gone, or is not this project's
        worst = max((r for r in rows if r["status"] in wanted), key=lambda r: r["score"], default=None)
        if worst is None:
            return None
        return Firing(f"Drift {worst['status']} on {worst['input']} (score {worst['score']:.2f})")

    async def _inputs_changed(self, automation: dict[str, Any], config: dict[str, Any]) -> Firing | None:
        """The served model's inputs changed at or above the level, and not already reported for this set of inputs."""
        wanted = {"invalid"} if config.get("level", "invalid") == "invalid" else {"stale", "invalid"}
        try:
            found = await self.platform.model_status(automation["project_id"], config["deployment_id"])
        except LookupError:
            return None  # the deployment is gone, or is not this project's
        if found["status"] not in wanted:
            return None
        names = sorted(str(c["input"]).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1] for c in found["changes"])
        summary = f"Model inputs changed ({found['status']}): {', '.join(names) or 'an input'}"
        last = await self.store.runs(automation["id"], 1)
        if last and last[0]["trigger_summary"] == summary:
            return None  # reported already; it fires again when a different set of inputs changes
        return Firing(summary)

    async def _new_version(self, automation: dict[str, Any], config: dict[str, Any]) -> Firing | None:
        datasets = await self.platform.datasets(automation["project_id"])
        meta = next((d for d in datasets if d["id"] == config["dataset_id"]), None)
        if meta is None:
            return None
        versions = sorted((d for d in datasets if d.get("name") == meta.get("name")), key=lambda d: d["created_at"])
        since = (automation["last_fired_at"] or automation["created_at"]).timestamp()
        newest = versions[-1]
        if newest["created_at"] <= since:
            return None
        older = [v for v in versions if v["created_at"] <= since]
        before = await self.platform.item_count(older[-1]) if older else 0
        after = await self.platform.item_count(newest)
        if after is None or before is None:
            new_rows = None
        else:
            new_rows = after - before
        if new_rows is not None and new_rows < int(config.get("min_new_rows", 0)):
            return None
        text = f"{new_rows} new rows" if new_rows is not None else "a new version"
        return Firing(f"{text} ({newest.get('version')})", dataset_id=newest["id"])

    # --- conditions -------------------------------------------------------------------------------------------------

    async def failed_condition(self, automation: dict[str, Any], firing: Firing) -> str | None:
        """Why the conditions do not hold, or None when they all do."""
        project_id = automation["project_id"]
        for condition in automation["conditions"]:
            config = condition["config"]
            if condition["type"] == "no_active_run":
                runs = await self.platform.runs(project_id)
                active = [
                    r for r in runs if r.get("pipeline_id") == config["pipeline_id"] and r.get("status") in ACTIVE
                ]
                if active:
                    return "a run of the pipeline is already active"
            elif condition["type"] == "quality_checks_pass":
                dataset_id = config.get("dataset_id") or firing.dataset_id
                if dataset_id is None:
                    return "no dataset to check (set one on the condition)"
                datasets = await self.platform.datasets(project_id)
                meta = next((d for d in datasets if d["id"] == dataset_id), None)
                if meta is None:
                    return f"dataset {dataset_id} no longer exists"
                problems = await self.platform.quality_problems(meta)
                if problems:
                    return "quality checks found " + ", ".join(problems)
        return None

    # --- firing and actions -----------------------------------------------------------------------------------------

    async def fire(self, automation: dict[str, Any], firing: Firing) -> dict[str, Any]:
        """Record a run and do what the automation says; returns the run."""
        run = await self.store.add_run(automation["id"], firing.summary, "running", "Starting")
        start = time.monotonic()
        reason = await self.failed_condition(automation, firing)
        if reason is not None:
            return await self.store.update_run(
                run["id"], result="skipped", result_text=f"Skipped: {reason}", duration_seconds=0.0
            )
        actions = automation["actions"]
        index = next((i for i, a in enumerate(actions) if a["type"] == "run_pipeline"), None)
        if index is None:
            result, text = await self._finish(automation, None, actions)
            return await self.store.update_run(
                run["id"], result=result, result_text=text, duration_seconds=round(time.monotonic() - start, 3)
            )
        before, after = actions[:index], actions[index + 1 :]
        await self._finish(automation, None, before)
        try:
            execution_id = await self.platform.start_pipeline(
                automation["project_id"], actions[index]["config"]["pipeline_id"], automation["run_as"]
            )
        except (LookupError, ValueError, RuntimeError) as exc:
            logger.warning("Automation %s could not start its pipeline: %s", automation["id"], exc)
            return await self.store.update_run(run["id"], result="failed", result_text=f"Failed: {exc}")
        text = "Pipeline running" + (" · then " + ", ".join(a["type"] for a in after) if after else "")
        return await self.store.update_run(run["id"], execution_id=execution_id, result_text=text)

    async def advance(self, run: dict[str, Any]) -> dict[str, Any]:
        """A ``running`` run whose pipeline run ended: finish it with the actions after ``run_pipeline``."""
        automation = await self.store.automation(run["automation_id"])
        execution = await self.platform.run(run["execution_id"]) if run.get("execution_id") else None
        if automation is None or execution is None or execution.get("status") not in FINISHED:
            return run
        duration = (datetime.now(UTC) - run["started_at"]).total_seconds()
        if execution["status"] != "completed":
            error = execution.get("error") or execution["status"]
            return await self.store.update_run(
                run["id"], result="failed", result_text=f"Failed: {error}"[:2000], duration_seconds=duration
            )
        actions = automation["actions"]
        index = next((i for i, a in enumerate(actions) if a["type"] == "run_pipeline"), len(actions))
        result, text = await self._finish(automation, run["execution_id"], actions[index + 1 :])
        return await self.store.update_run(run["id"], result=result, result_text=text, duration_seconds=duration)

    async def _finish(
        self, automation: dict[str, Any], execution_id: str | None, actions: list[dict[str, Any]]
    ) -> tuple[str, str]:
        result, text = "succeeded", "Run succeeded" if execution_id else "Done"
        for action in actions:
            if action["type"] == "promote_if_better":
                if execution_id is None:
                    result, text = "failed", "Failed: promote needs a pipeline run before it"
                    continue
                config = action["config"]
                result, text = await self.platform.promote_if_better(
                    automation["project_id"], execution_id, config["model_name"], config.get("metric", "accuracy")
                )
        # notify actions need no work here: the run record is the notification (core/features/workspace/notifications).
        return result, text
