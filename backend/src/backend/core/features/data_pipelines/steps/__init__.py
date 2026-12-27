"""The data steps, by id, in the catalog's order: sources, transforms (image, text, domain filter, then table), split, output.

Plugins of kind ``data_step`` add steps (``register_step``), listed after the built-in ones.
"""

from __future__ import annotations

from collections.abc import Callable

from backend.core.features.data_pipelines.steps import (
    caption,
    combine,
    generator,
    image_steps,
    join,
    output,
    preference_steps,
    sources,
    split,
    synthetic,
    table_clean,
    table_steps,
    text_steps,
    url_filter,
)
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult, catalog_entry

STEPS: dict[str, StepDef] = {
    step.id: step for module in (sources, generator, image_steps, caption, text_steps, preference_steps, url_filter, table_steps, table_clean, synthetic, combine, join, split, output) for step in module.STEPS
}


def register_step(step: StepDef) -> Callable[[], None]:
    """Add a step (a plugin's); returns the undo. A taken id is refused."""
    if step.id in STEPS:
        raise ValueError(f"data step {step.id!r} is already registered")
    STEPS[step.id] = step

    def undo() -> None:
        STEPS.pop(step.id, None)

    return undo


def step_catalog() -> list[dict[str, object]]:
    """``GET /data-pipelines/steps``: every step with its form fields; steps not built yet are disabled."""
    from backend.core.features.data_pipelines.frameworks import frameworks_for  # frameworks imports steps.base

    return [{**catalog_entry(step), "frameworks": frameworks_for(step)} for step in STEPS.values()]


__all__ = ["STEPS", "StepDef", "StepResult", "register_step", "step_catalog"]
