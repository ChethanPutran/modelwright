"""The data steps, by id, in the catalog's order: sources, transforms (image, text, then table), split, output."""

from __future__ import annotations

from backend.core.features.data_pipelines.steps import (
    combine,
    generator,
    image_steps,
    output,
    sources,
    split,
    synthetic,
    table_clean,
    table_steps,
    text_steps,
)
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult, catalog_entry

STEPS: dict[str, StepDef] = {
    step.id: step for module in (sources, generator, image_steps, text_steps, table_steps, table_clean, synthetic, combine, split, output) for step in module.STEPS
}


def step_catalog() -> list[dict[str, object]]:
    """``GET /data-pipelines/steps``: every step with its form fields; steps not built yet are disabled."""
    from backend.core.features.data_pipelines.frameworks import frameworks_for  # frameworks imports steps.base

    return [{**catalog_entry(step), "frameworks": frameworks_for(step)} for step in STEPS.values()]


__all__ = ["STEPS", "StepDef", "StepResult", "step_catalog"]
