"""Starting points for an automation (``GET /automations/templates``): the common ones, built only from the trigger,
condition and action types the catalog offers. A template is a draft: ``needs`` names what the user still picks
(a pipeline, a dataset, a model name) before it can be saved."""

from __future__ import annotations

from typing import Any

from backend.core.features.automations.catalog import DEFAULT_CRON


def _step(type_id: str, **config: Any) -> dict[str, Any]:
    return {"type": type_id, "config": config}


TEMPLATES: list[dict[str, Any]] = [
    {
        "id": "nightly_run",
        "name": "Run a pipeline every night",
        "description": "Starts a run of a pipeline at 02:00 UTC each day, for example a nightly evaluation or a data refresh.",
        "trigger": _step("schedule", cron="0 2 * * *"),
        "conditions": [],
        "actions": [_step("run_pipeline")],
        "needs": ["The pipeline to run"],
    },
    {
        "id": "retrain_on_new_data",
        "name": "Retrain when a dataset grows",
        "description": "Watches a dataset; when a new version with enough new rows arrives and its quality checks pass, "
        "runs the training pipeline and promotes the model if it beats production.",
        "trigger": _step("dataset_change", min_new_rows=500, cron=DEFAULT_CRON),
        "conditions": [_step("quality_checks_pass")],
        "actions": [_step("run_pipeline"), _step("promote_if_better", metric="accuracy")],
        "needs": ["The dataset to watch", "The training pipeline", "The registered model name"],
    },
    {
        "id": "retrain_on_drift",
        "name": "Retrain when a deployment drifts",
        "description": "Checks a deployment's drift every day; when it reaches the level, retrains once at a time and "
        "tells the project.",
        "trigger": _step("drift", level="critical", cron=DEFAULT_CRON),
        "conditions": [_step("no_active_run")],
        "actions": [_step("run_pipeline"), _step("notify")],
        "needs": ["The deployment to watch", "The pipeline to run (also for the condition)"],
    },
    {
        "id": "retry_missed_target",
        "name": "Try again when training misses its target",
        "description": "When a run ends without reaching its training target, starts another run (each takes the "
        "recipe's current revision), at most three times.",
        "trigger": _step("target_not_met", max_runs=3),
        "conditions": [],
        "actions": [_step("run_pipeline")],
        "needs": ["The pipeline (for the trigger and the action)"],
    },
    {
        "id": "notify_on_failure",
        "name": "Tell the project when a run fails",
        "description": "Adds a notification with a link to the run each time a run of the pipeline fails.",
        "trigger": _step("run_completed", outcome="failed"),
        "conditions": [],
        "actions": [_step("notify")],
        "needs": ["The pipeline to watch"],
    },
    {
        "id": "promote_after_run",
        "name": "Promote the better model after each run",
        "description": "After a run completes, registers its model and promotes it to production when its metric is at "
        "least as good as production's.",
        "trigger": _step("run_completed", outcome="completed"),
        "conditions": [],
        "actions": [_step("promote_if_better", metric="accuracy")],
        "needs": ["The pipeline to watch", "The registered model name"],
    },
]


def templates() -> list[dict[str, Any]]:
    """The templates, as fresh copies."""
    return [{**t, "conditions": list(t["conditions"]), "actions": list(t["actions"])} for t in TEMPLATES]
