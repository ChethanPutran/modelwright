"""What each screen shows when the project has nothing in it (d21 EmptyStates): title, help, buttons, CLI hint.

The copy lives here so the frontend renders what it is served; the button targets are the screens the UI routes.
"""

from __future__ import annotations

from typing import Any

NEW_PROJECT_LABEL = "new project"

EMPTY_STATES: list[dict[str, Any]] = [
    {
        "area": "runs",
        "title": "No runs yet",
        "description": "A run appears here each time you start a pipeline. You can watch its progress, logs and "
        "metrics live.",
        "actions": [
            {"label": "Open Pipeline Canvas", "target": "pipeline_canvas", "primary": True},
            {"label": "Start from a Template", "target": "templates", "primary": False},
        ],
        "cli_command": "mw run my-pipeline",  # modelwright-sdk (sdk/), ISS-0105
    },
    {
        "area": "datasets",
        "title": "No datasets yet",
        "description": "Upload files or a folder, or import a public dataset.",
        "actions": [
            {"label": "Upload…", "target": "dataset_upload", "primary": True},
            {"label": "Browse Sources", "target": "data_sources", "primary": False},
        ],
        "cli_command": "mw datasets",
    },
    {
        "area": "models",
        "title": "No models yet",
        "description": "A model is saved here when a training run finishes, or import one.",
        "actions": [
            {"label": "Import Model", "target": "model_import", "primary": True},
            {"label": "Learn More", "target": "training_recipes", "primary": False},
        ],
        "cli_command": "mw models",
    },
    {
        "area": "deployments",
        "title": "No deployments yet",
        "description": "Deploy a model as an API on this machine in one step.",
        "actions": [
            {"label": "Deploy a Model", "target": "deployments", "primary": True},
            {"label": "Batch Inference", "target": "batch_inference", "primary": False},
        ],
        "cli_command": "mw deployments",
    },
]


def project_empty_states(project_name: str, run_count: int) -> dict[str, Any]:
    return {
        "project_name": project_name,
        "project_label": NEW_PROJECT_LABEL if run_count == 0 else None,
        "areas": EMPTY_STATES,
    }
