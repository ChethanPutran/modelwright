"""Automations of a project (d21 "Automations"): CRUD, the views the screen shows, Run Now and the run history."""

from __future__ import annotations

import base64
import binascii
from datetime import UTC, datetime
from typing import Any

from backend.core.features.automations import RUN_AS, AutomationError
from backend.core.features.automations.platform import Platform
from backend.core.features.automations.store import AutomationStore
from backend.core.features.workspace.people import actor_ref
from modelwright_automations import cron
from modelwright_automations.catalog import catalog
from modelwright_automations.engine import Engine, Firing
from modelwright_automations.scheduler import tick
from modelwright_automations.steps import clean, describe_trigger, render, trigger_cron
from modelwright_automations.templates import templates

NEXT_CHECKS = 3
MAX_NAME = 255
STATUS_TEXT = {
    "promoted": "promoted",
    "kept_for_review": "kept for review",
    "succeeded": "succeeded",
    "failed": "failed",
    "skipped": "skipped",
    "running": "running",
}


def _cursor(when: datetime) -> str:
    return base64.urlsafe_b64encode(when.isoformat().encode()).decode().rstrip("=")


def _from_cursor(cursor: str) -> datetime:
    try:
        return datetime.fromisoformat(base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)).decode())
    except (binascii.Error, UnicodeDecodeError, ValueError) as exc:
        raise AutomationError("Invalid cursor") from exc


class AutomationService:
    """Automations over one store and one platform."""

    def __init__(self, store: AutomationStore, platform: Platform) -> None:
        self.store = store
        self.platform = platform
        self.engine = Engine(store, platform)

    @staticmethod
    def catalog() -> dict[str, Any]:
        """Trigger, condition and action types with their fields."""
        return catalog()

    @staticmethod
    def templates() -> list[dict[str, Any]]:
        """Starting points: drafts of common automations."""
        return templates()

    async def tick(self, now: datetime | None = None) -> int:
        """One pass of the scheduler; returns how many automations fired."""
        return await tick(self.engine, now)

    @staticmethod
    def _fields(body: dict[str, Any]) -> dict[str, Any]:
        name = str(body.get("name") or "").strip()
        if not name or len(name) > MAX_NAME:
            raise AutomationError(f"An automation needs a name of 1 to {MAX_NAME} characters")
        actions = [clean("action", a) for a in body.get("actions") or []]
        if not actions:
            raise AutomationError("Add at least one action")
        types = [a["type"] for a in actions]
        if types.count("run_pipeline") > 1:
            raise AutomationError("An automation runs at most one pipeline")
        if "promote_if_better" in types and (
            "run_pipeline" not in types or types.index("promote_if_better") < types.index("run_pipeline")
        ):
            raise AutomationError("'Promote if better' needs a 'Run pipeline' action before it")
        return {
            "name": name,
            "enabled": bool(body.get("enabled")),
            "trigger": clean("trigger", body.get("trigger") or {}),
            "conditions": [clean("condition", c) for c in body.get("conditions") or []],
            "actions": actions,
        }

    async def _checked(self, project_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """The cleaned fields, with every pipeline and dataset they name looked up in the project (ISS-0271)."""
        fields = self._fields(body)
        names = await self._names(project_id)
        known = {"pipeline_id": names["pipelines"], "dataset_id": names["datasets"]}
        parts = [("trigger", fields["trigger"])]
        parts += [("condition", c) for c in fields["conditions"]]
        parts += [("action", a) for a in fields["actions"]]
        for part, item in parts:
            for key, options in known.items():
                value = (item.get("config") or {}).get(key)
                if value is not None and value not in options:
                    noun = key.removesuffix("_id")
                    raise AutomationError(f"The {part} names a {noun} that does not exist in this project: {value}")
        return fields

    async def _names(self, project_id: str) -> dict[str, dict[str, str]]:
        datasets = await self.platform.datasets(project_id)
        return {
            "pipelines": await self.platform.pipelines(project_id),
            "datasets": {d["id"]: f"{d.get('name')} ({d.get('version')})" for d in datasets},
        }

    async def view(self, automation: dict[str, Any], names: dict[str, dict[str, str]] | None = None) -> dict[str, Any]:
        """The Automation contract shape."""
        names = names or await self._names(automation["project_id"])
        schedule = trigger_cron(automation["trigger"])
        after = max(datetime.now(UTC), automation["last_checked_at"] or automation["created_at"])
        return {
            "id": automation["id"],
            "name": automation["name"],
            "enabled": automation["enabled"],
            "revision": automation["revision"],
            "created_by": actor_ref(automation["created_by_id"], automation["created_by_name"]),
            "run_as": automation["run_as"],
            "trigger": render("trigger", automation["trigger"], names),
            "conditions": [render("condition", c, names) for c in automation["conditions"]],
            "actions": [render("action", a, names) for a in automation["actions"]],
            "trigger_description": describe_trigger(automation["trigger"]),
            "next_checks": cron.next_times(schedule, after, NEXT_CHECKS) if schedule and automation["enabled"] else [],
        }

    async def summary(self, automation: dict[str, Any]) -> dict[str, Any]:
        """The AutomationSummary: the status line from the newest run."""
        runs = await self.store.runs(automation["id"], 1)
        if not automation["enabled"]:
            status, text = "paused", "Paused"
        elif not runs:
            status, text = "never_run", "Not run yet"
        else:
            last = runs[0]
            status = "failed" if last["result"] == "failed" else "fired" if last["result"] == "running" else "ok"
            text = f"Last run {last['started_at']:%d %b %H:%M} UTC · {STATUS_TEXT.get(last['result'], last['result'])}"
        return {
            "id": automation["id"],
            "name": automation["name"],
            "enabled": automation["enabled"],
            "revision": automation["revision"],
            "status": status,
            "status_text": text,
        }

    async def list(self, project_id: str) -> list[dict[str, Any]]:
        """AutomationSummary per automation of the project."""
        return [await self.summary(a) for a in await self.store.list_automations(project_id)]

    async def get(self, project_id: str, automation_id: str) -> dict[str, Any]:
        """One Automation."""
        return await self.view(await self.store.get(project_id, automation_id))

    async def create(self, project_id: str, body: dict[str, Any], actor: dict[str, Any] | None) -> dict[str, Any]:
        """Check and store a new automation; returns the Automation."""
        return await self.view(
            await self.store.create(project_id, await self._checked(project_id, body), RUN_AS, actor)
        )

    async def save(self, project_id: str, automation_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Replace an automation (``base_revision`` required); returns the Automation."""
        if body.get("base_revision") is None:
            raise AutomationError("base_revision is required: send the revision you edited")
        await self.store.get(project_id, automation_id)
        saved = await self.store.update(
            project_id, automation_id, await self._checked(project_id, body), body["base_revision"]
        )
        return await self.view(saved)

    async def toggle(self, project_id: str, automation_id: str, enabled: bool) -> dict[str, Any]:
        """Enable or pause; returns the AutomationSummary."""
        changes: dict[str, Any] = {"enabled": enabled}
        if enabled:  # schedules missed while paused do not fire on resume
            changes["last_checked_at"] = datetime.now(UTC)
        return await self.summary(await self.store.update(project_id, automation_id, changes, None))

    async def delete(self, project_id: str, automation_id: str) -> None:
        """Delete an automation and its history."""
        await self.store.delete(project_id, automation_id)

    async def run_now(self, project_id: str, automation_id: str) -> dict[str, Any]:
        """Evaluate the conditions and run the actions now, whatever the trigger; returns the AutomationRun."""
        automation = await self.store.get(project_id, automation_id)
        return await self.run_view(project_id, await self.engine.fire(automation, Firing("Run now")))

    async def run_view(self, project_id: str, run: dict[str, Any]) -> dict[str, Any]:
        """The AutomationRun contract shape (with the pipeline run's number)."""
        number = None
        if run.get("execution_id"):
            execution = await self.platform.run(run["execution_id"])
            number = (execution or {}).get("run_number")
        fields = ("id", "started_at", "trigger_summary", "execution_id", "result", "result_text", "duration_seconds")
        return {**{k: run[k] for k in fields}, "run_number": number}

    async def runs(self, project_id: str, automation_id: str, limit: int, cursor: str | None) -> dict[str, Any]:
        """A page of the run history, newest first."""
        await self.store.get(project_id, automation_id)
        rows = await self.store.runs(automation_id, limit + 1, _from_cursor(cursor) if cursor else None)
        items = [await self.run_view(project_id, r) for r in rows[:limit]]
        return {"items": items, "next_cursor": _cursor(rows[limit - 1]["started_at"]) if len(rows) > limit else None}
