"""The getting-started checklist (d21 Onboarding): three steps, each done when the platform has what it asks for."""

from __future__ import annotations

from datetime import datetime
from typing import Any

STEPS: list[dict[str, Any]] = [
    {
        "id": "create_project",
        "title": "Create a project",
        "description": "A project keeps data, models and runs together.",
        "cta_label": "Create Project",
        "target": "new_project",
    },
    {
        "id": "add_data",
        "title": "Add data",
        "description": "Upload files, connect storage or import from Hugging Face.",
        "cta_label": "Add Data",
        "target": "data_sources",
    },
    {
        "id": "run_pipeline",
        "title": "Run a pipeline",
        "description": "Pick a template or build one on the canvas.",
        "cta_label": "Open Templates",
        "target": "templates",
    },
]


def checklist(
    has_own_project: bool,
    has_data: bool,
    has_run: bool,
    dismissed_at: datetime | None = None,
    tour_completed_at: datetime | None = None,
) -> dict[str, Any]:
    """The steps with done flags; ``tour_url`` is null because the UI has its own tour. ``dismissed_at``: when the
    user skipped the first-run page; ``tour_completed_at``: when they finished or skipped the tour."""
    done = {"create_project": has_own_project, "add_data": has_data, "run_pipeline": has_run}
    steps = [{**step, "number": i + 1, "done": done[step["id"]]} for i, step in enumerate(STEPS)]
    return {
        "steps": steps,
        "done": sum(done.values()),
        "total": len(steps),
        "tour_url": None,
        "dismissed": dismissed_at is not None,
        "dismissed_at": dismissed_at,
        "tour_completed": tour_completed_at is not None,
        "tour_completed_at": tour_completed_at,
    }
