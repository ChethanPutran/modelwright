"""Studio and home area of the demo: an automation from the example, disabled, on the demo pipeline."""

from __future__ import annotations

from backend.api.schemas.automations import AutomationWrite
from backend.core.features.automations.service import RUN_AS
from backend.core.features.automations.store import get_automation_store
from backend.seed.context import SeedContext


async def seed_automation(ctx: SeedContext) -> None:
    """The example automation pointed at the demo pipeline, disabled so the scheduler never fires it."""
    example = AutomationWrite.EXAMPLE
    actions = [
        {**a, "config": {**a["config"], "pipeline_id": ctx.pipeline_id}} if a["type"] == "run_pipeline" else a
        for a in example["actions"]
    ]
    fields = {
        "name": example["name"],
        "enabled": False,
        "trigger": example["trigger"],
        "conditions": example["conditions"],
        "actions": actions,
    }
    await get_automation_store().create(ctx.project_id, fields, RUN_AS, ctx.actor)
    ctx.count("automations")
