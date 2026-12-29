"""Extra rows so the lists of the demo are not single-row (ISS-0281), made through the API like the other activity.

The proposed screens' examples show several automations and several registered models. This adds two more
automations (disabled, so the scheduler never fires them), three more registry models that reuse the weights of
the demo model's versions (their descriptions say so: only one model is really trained) and a comment thread on the
demo graph. ``seed_extras`` is safe to repeat and also tops up a demo made before it existed.
"""

from __future__ import annotations

import logging
from typing import Any

from backend.core.features.automations import AUTOMATIONS
from backend.core.platform.features import FEATURES
from backend.seed.client import SeedClient
from backend.seed.context import MODEL_NAME, SeedContext
from backend.seed.models import MODEL_TASK

logger = logging.getLogger(__name__)

COMMENT_NODE = "head"  # the classifier head of the sample graph
COMMENT = "Validation accuracy is noisy on 12 images. Should we add dropout before the head?"
REPLY = "Agreed, but the demo set is tiny: try it in a sweep first."

# (model name, version of the demo model whose weights it reuses, stage)
ALIASES = (
    ("shapes-small", 3, "staging"),
    ("shapes-baseline", 2, "archived"),
    ("shapes-int8", 1, "staging"),
)

EXTRA_AUTOMATIONS: tuple[dict[str, Any], ...] = (
    {
        "name": "Retrain when the shapes dataset gets 500 new images",
        "trigger": {"type": "dataset_change", "config": {"min_new_rows": 500, "cron": "0 1 * * *"}},
        "conditions": [{"type": "no_active_run", "config": {}}, {"type": "quality_checks_pass", "config": {}}],
    },
    {
        "name": "Weekly retrain, Monday 03:00",
        "trigger": {"type": "schedule", "config": {"cron": "0 3 * * 1"}},
        "conditions": [{"type": "no_active_run", "config": {}}],
    },
)


async def _automations(client: SeedClient, ctx: SeedContext) -> None:
    have = {a["name"] for a in await client.get("/automations")}
    for extra in EXTRA_AUTOMATIONS:
        if extra["name"] in have:
            continue
        trigger = {**extra["trigger"], "config": dict(extra["trigger"]["config"])}
        if trigger["type"] == "dataset_change":
            trigger["config"]["dataset_id"] = ctx.dataset["id"]
        conditions = [
            {**c, "config": {**c["config"], "pipeline_id": ctx.pipeline_id}} if c["type"] == "no_active_run" else c
            for c in extra["conditions"]
        ]
        body = {
            "name": extra["name"],
            "enabled": False,
            "trigger": trigger,
            "conditions": conditions,
            "actions": [{"type": "run_pipeline", "config": {"pipeline_id": ctx.pipeline_id}}],
            "base_revision": None,
        }
        await client.post("/automations", body)
        ctx.count("automations")


async def _alias_models(client: SeedClient, ctx: SeedContext) -> None:
    have = {m["name"] for m in await client.get("/models")}
    if MODEL_NAME not in have:
        return  # the trained model is made by the activity areas first
    uris = {v["version"]: v["model_uri"] for v in (await client.get(f"/models/{MODEL_NAME}"))["versions"]}
    for name, version, stage in ALIASES:
        if name in have or version not in uris:
            continue
        note = f"Demo copy: reuses the weights of {MODEL_NAME} v{version} (only one model is trained)"
        await client.post("/models", {"name": name, "task": MODEL_TASK, "description": note})
        await client.post(f"/models/{name}/versions", {"model_uri": uris[version], "stage": stage, "description": note})
        ctx.count("registered_models")
        ctx.count("model_versions")


async def _comment(client: SeedClient, ctx: SeedContext) -> None:
    if ctx.graph_id is None:
        return
    path = f"/model-graphs/{ctx.graph_id}/comments"
    if (await client.get(path)).get("threads"):
        return
    created = await client.post(path, {"node_uid": COMMENT_NODE, "text": COMMENT})
    await client.post(f"{path}/{created['id']}/replies", {"text": REPLY})
    ctx.count("graph_comments")


async def seed_extras(client: SeedClient, ctx: SeedContext) -> None:
    """The extra automations, models and the comment thread; each part skips what is already there."""
    if AUTOMATIONS in FEATURES:  # the Automations plugin
        await _automations(client, ctx)
    await _alias_models(client, ctx)
    await _comment(client, ctx)
