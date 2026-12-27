"""Trigger, condition and action types of automations, with their form fields (stage-catalog field schema).

A type is ``disabled`` (listed, refused when saved) when the platform has nothing it could act on yet; the reason
is in its description and in ISSUES.md.
"""

from __future__ import annotations

from typing import Any

DEFAULT_CRON = "0 1 * * *"
OUTCOMES = ("completed", "failed", "any")
METRICS = ("accuracy", "f1", "loss", "perplexity")
LOWER_IS_BETTER = frozenset({"loss", "perplexity"})

_PIPELINE = {"key": "pipeline_id", "label": "Pipeline", "type": "select", "required": True}
_DATASET = {"key": "dataset_id", "label": "Dataset", "type": "select", "required": True}
_CRON = {"key": "cron", "label": "Check every", "type": "text", "default": DEFAULT_CRON, "help": "cron, UTC"}


def _spec(
    type_id: str, label: str, description: str, fields: list[dict[str, Any]], disabled: bool = False
) -> dict[str, Any]:
    return {"id": type_id, "label": label, "description": description, "fields": fields, "disabled": disabled}


TRIGGERS = [
    _spec("schedule", "Schedule", "Fires on a cron schedule (UTC).", [_CRON]),
    _spec(
        "run_completed",
        "Run finished",
        "Fires when a run of a pipeline ends.",
        [
            _PIPELINE,
            {
                "key": "outcome",
                "label": "When it",
                "type": "select",
                "default": "completed",
                "options": [{"value": o, "label": o.capitalize()} for o in OUTCOMES],
            },
        ],
    ),
    _spec(
        "target_not_met",
        "Training target missed",
        "Fires when a run of a pipeline ends without its training step reaching its target (stop_when). Pair it "
        "with Run pipeline on the same pipeline: each run takes the recipe's current revision. It stops after the "
        "budget of runs.",
        [_PIPELINE, {"key": "max_runs", "label": "Runs at most", "type": "number", "default": 3}],
    ),
    _spec(
        "dependency_changed",
        "Model inputs changed",
        "Fires when an input of the model a deployment serves (its dataset, tokenizer or normalization) changed since "
        "the model was made: 'Invalid' only when the change is breaking, 'Stale' for any change. It fires once for "
        "each set of changed inputs. Pair it with Run pipeline to retrain on the recipe's current revision.",
        [
            {"key": "deployment_id", "label": "Deployment", "type": "select", "required": True},
            {
                "key": "level",
                "label": "At least",
                "type": "select",
                "default": "invalid",
                "options": [{"value": "stale", "label": "Stale"}, {"value": "invalid", "label": "Invalid"}],
            },
            _CRON,
        ],
    ),
    _spec(
        "drift",
        "Deployment drift",
        "Fires when a deployment's input or prediction drift reaches the level since the last check (the drift the "
        "Monitoring screen shows). Pair it with Run pipeline to retrain on the recipe's current revision; add the "
        "condition 'No run is already active' so runs do not pile up.",
        [
            {"key": "deployment_id", "label": "Deployment", "type": "select", "required": True},
            {
                "key": "level",
                "label": "At least",
                "type": "select",
                "default": "critical",
                "options": [{"value": "warning", "label": "Warning"}, {"value": "critical", "label": "Critical"}],
            },
            _CRON,
        ],
    ),
    _spec(
        "dataset_change",
        "New dataset version",
        "Fires when a newer version of a dataset is uploaded with at least this many new rows or files.",
        [_DATASET, {"key": "min_new_rows", "label": "New rows at least", "type": "number", "default": 0}, _CRON],
    ),
    _spec(
        "metric",
        "Metric",
        "Not available yet: deployments do not record live metrics (ISS-0180).",
        [],
        disabled=True,
    ),
    _spec(
        "webhook",
        "Webhook",
        "Not available yet: there is no authenticated inbound endpoint for automations (ISS-0180).",
        [],
        disabled=True,
    ),
]

CONDITIONS = [
    _spec("no_active_run", "No run of a pipeline is already active", "", [_PIPELINE]),
    _spec(
        "quality_checks_pass",
        "Quality checks pass",
        "Every exact quality check of the dataset (duplicates, unreadable or empty records) finds nothing.",
        [{**_DATASET, "required": False, "help": "default: the trigger's dataset"}],
    ),
    _spec(
        "labelled_share",
        "Labelled share of new rows",
        "Not available yet: datasets do not record which rows are labelled (ISS-0180).",
        [],
        disabled=True,
    ),
]

ACTIONS = [
    _spec("run_pipeline", "Run pipeline", "Starts a run of a saved pipeline as the project.", [_PIPELINE]),
    _spec(
        "promote_if_better",
        "Promote if better than production",
        "After the run, registers its model as a new version and promotes it to production when its metric is at "
        "least as good as production's on its evaluation. Otherwise the version is kept for review.",
        [
            {"key": "model_name", "label": "Registered model", "type": "text", "required": True},
            {
                "key": "metric",
                "label": "Metric",
                "type": "select",
                "default": "accuracy",
                "options": [{"value": m, "label": m} for m in METRICS],
            },
        ],
    ),
    _spec(
        "notify",
        "Notify",
        "Adds a notification for the project with the outcome and a link to the run (in the app; email and chat "
        "channels are not available yet, ISS-0180).",
        [],
    ),
]

KINDS = {"trigger": TRIGGERS, "condition": CONDITIONS, "action": ACTIONS}


def catalog() -> dict[str, list[dict[str, Any]]]:
    """The AutomationCatalog."""
    return {"triggers": TRIGGERS, "conditions": CONDITIONS, "actions": ACTIONS}


def spec(kind: str, type_id: str) -> dict[str, Any] | None:
    """One type of ``kind`` (trigger, condition, action), or None."""
    return next((s for s in KINDS[kind] if s["id"] == type_id), None)
