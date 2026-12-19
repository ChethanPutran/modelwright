"""Build-side areas of the demo, made through the API: a custom component, a data pipeline with a preview and a build
(a cleaned dataset version with train/validation/test splits), a manual run of the demo automation and a project
bundle export.
"""

from __future__ import annotations

import logging
from typing import Any

from backend.api.schemas.custom_components import CustomComponentInput
from backend.seed.client import SeedApiError, SeedClient
from backend.seed.context import SeedContext
from backend.seed.history import RUN_TIMEOUT_SECONDS, wait_for_run

logger = logging.getLogger(__name__)

DATA_PIPELINE_NAME = "Shapes: clean and split"
CLEAN_DATASET = "shapes-clean"
PREVIEW_ROWS = 40
EXPORT_TIMEOUT_SECONDS = 120.0
EXPORT_DONE = {"ready", "failed"}
FORBIDDEN = 403


def _node(node_id: str, step: str, title: str, x: float, **settings_: Any) -> dict[str, Any]:
    return {"id": node_id, "step": step, "title": title, "settings": settings_, "position": {"x": x, "y": 0.0}}


def data_pipeline_document(dataset_id: str) -> dict[str, Any]:
    """Source → drop unreadable files → resize → split 70/15/15 → augment the train split → write a dataset."""
    gap = 240.0
    nodes = [
        _node("src", "image_folder", "Shapes images", 0, dataset_id=dataset_id),
        _node("clean", "remove_bad_files", "Drop unreadable files", gap),
        _node("resize", "resize_normalise", "Resize 32 × 32", 2 * gap, size=32),
        _node("split", "split", "Split 70/15/15", 3 * gap, train=0.7, validation=0.15, test=0.15),
        _node("aug", "augment", "Augment (train)", 4 * gap, copies=1),
        _node("out", "write_dataset", "Write shapes-clean", 5 * gap, dataset=CLEAN_DATASET),
    ]
    pairs = [
        ("src", "clean"),
        ("clean", "resize"),
        ("resize", "split"),
        ("split", "aug"),
        ("split", "out"),
        ("aug", "out"),
    ]
    return {"nodes": nodes, "edges": [{"source": s, "target": t} for s, t in pairs]}


async def seed_custom_component(client: SeedClient, ctx: SeedContext) -> None:
    """The example custom component as a draft, tested when this server runs custom code."""
    created = await client.post("/model-studio/custom-components", dict(CustomComponentInput.EXAMPLE))
    ctx.count("custom_components")
    try:
        await client.post(
            f"/model-studio/custom-components/{created['id']}/test", {"input_shapes": {"x": [2, 8, 16, 16]}}
        )
    except SeedApiError as exc:  # the server may refuse to run custom code (CUSTOM_CODE_EXECUTION): keep the draft
        logger.info("The demo component was not tested: %s", exc)


async def seed_data_pipeline(client: SeedClient, ctx: SeedContext) -> None:
    """Save the data pipeline, preview its augment step and build it once."""
    saved = await client.post(
        "/data-pipelines", {"name": DATA_PIPELINE_NAME, "document": data_pipeline_document(str(ctx.dataset["id"]))}
    )
    ctx.count("data_pipelines")
    await client.post(f"/data-pipelines/{saved['id']}/previews", {"node_id": "aug", "sample_rows": PREVIEW_ROWS})
    build = await client.post(f"/data-pipelines/{saved['id']}/builds")
    run = await wait_for_run(client, str(build["execution_id"]), RUN_TIMEOUT_SECONDS)
    if run["status"] != "completed":
        raise SeedApiError(f"The demo data pipeline build ended {run['status']}: {run.get('error')}")
    ctx.count("datasets")


async def seed_automation_run(client: SeedClient, ctx: SeedContext) -> None:
    """Run the demo automation once by hand (it stays disabled) and wait for the pipeline run it started."""
    automation = next(iter(await client.get("/automations")), None)
    if automation is None:
        return
    run = await client.post(f"/automations/{automation['id']}/runs")
    if run.get("execution_id"):
        await wait_for_run(client, str(run["execution_id"]), RUN_TIMEOUT_SECONDS)
    ctx.count("automation_runs")


async def seed_bundle_export(client: SeedClient, ctx: SeedContext) -> None:
    """Export the project as a bundle (every group the preview offers)."""
    preview = await client.get("/bundles/export-preview")
    groups = [g["kind"] for g in preview["groups"]]
    accepted = await client.post("/bundles/exports", {"file_name": None, "groups": groups, "items": []})
    await client.wait_for(
        f"/bundles/exports/{accepted['export_id']}", lambda e: e["status"] in EXPORT_DONE, EXPORT_TIMEOUT_SECONDS
    )
    ctx.count("bundle_exports")
