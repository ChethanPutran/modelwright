"""Model registry of the demo: the shapes model with a version per completed run, a model card and an ONNX export.

The production version (v1) is the longer run's model; the three runs of the demo pipeline follow as v2 (archived)
and v3, v4 (staging).

The versions point at the models the demo runs trained (``history``), so lineage, the evaluation of each version and
the comparison of two versions come from those runs. The export is a real export job of the production version.
"""

from __future__ import annotations

import logging

from backend.seed.client import SeedClient
from backend.seed.context import MODEL_NAME, SeedContext
from backend.seed.history import RunHistory

logger = logging.getLogger(__name__)

EXPORT_TIMEOUT_SECONDS = 300.0
JOB_DONE = {"completed", "failed", "cancelled"}
MODEL_TASK = "image_classification"
MODEL_DESCRIPTION = "Demo model: tells circles from squares in 32 × 32 generated images"
CARD = {
    "sections": {
        "summary": "Tells circles from squares in small generated images (demo model)",
        "intended_use": (
            "A demonstration of the platform: trained, evaluated, quantized and scored by the demo seed on a "
            "generated dataset. Use it to try the Models, Evaluation, Compare and Batch inference screens."
        ),
        "out_of_scope": [
            "Any real image: it has only seen one bright shape on a dark 32 × 32 background",
            "Shapes other than circles and squares",
        ],
        "limitations": (
            "Trained for a few epochs on 120 generated images, so its accuracy is modest and varies between runs."
        ),
        "ethical_considerations": "The data is generated; it contains no people or personal data.",
        "licence": "Demo data, no restrictions",
    },
    "training_data_notes": "shapes.zip v1: 60 circles and 60 squares generated with a fixed seed.",
}


async def _export(client: SeedClient, version: int) -> None:
    """ONNX export of ``version``; waits for its job. Left out when the server has no ONNX plugin."""
    path = f"/models/{MODEL_NAME}/versions/{version}"
    formats = {f["id"]: f for f in (await client.get(f"{path}/export-formats"))["formats"]}
    if formats["onnx"]["status"] != "supported":
        logger.warning("The demo has no ONNX export: %s", formats["onnx"]["reason"])
        return
    accepted = await client.post(f"{path}/exports", {"format": "onnx", "options": {}})
    job = await client.wait_for(
        f"/optimization/status/{accepted['job_id']}", lambda j: str(j.get("status")) in JOB_DONE, EXPORT_TIMEOUT_SECONDS
    )
    if job.get("status") != "completed":
        logger.warning("The demo's ONNX export ended %s: %s", job.get("status"), job.get("error"))


async def _ensure_model(client: SeedClient, ctx: SeedContext) -> None:
    if MODEL_NAME not in {m["name"] for m in await client.get("/models")}:
        await client.post("/models", {"name": MODEL_NAME, "task": MODEL_TASK, "description": MODEL_DESCRIPTION})
        ctx.count("registered_models")


async def _add_version(client: SeedClient, ctx: SeedContext, model_path: str, stage: str, note: str) -> int:
    version = await client.post(
        f"/models/{MODEL_NAME}/versions", {"model_uri": model_path, "stage": stage, "description": note}
    )
    ctx.count("model_versions")
    return int(version["version"])


async def seed_production_model(client: SeedClient, ctx: SeedContext, history: RunHistory) -> None:
    """The longer run's model as the production version, with its model card and an ONNX export."""
    if history.full is None:
        return
    await _ensure_model(client, ctx)
    number = await _add_version(
        client, ctx, history.model_paths[history.full], "production", "Train, quantize and score run (6 epochs)"
    )
    await client.put(f"/models/{MODEL_NAME}/versions/{number}/card", CARD)
    ctx.count("model_cards")
    await _export(client, number)
    ctx.count("exports")


async def seed_candidate_versions(client: SeedClient, ctx: SeedContext, history: RunHistory) -> None:
    """A version per run of the demo pipeline: the baseline archived, the two later runs in staging."""
    await _ensure_model(client, ctx)
    for i, execution_id in enumerate(history.completed):
        stage = "archived" if i == 0 else "staging"
        await _add_version(client, ctx, history.model_paths[execution_id], stage, f"Demo pipeline run {i + 1}")
