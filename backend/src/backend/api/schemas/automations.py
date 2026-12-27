"""Request and response models of the automation routes (d21 "Automations", ISS-0109)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract
from backend.api.schemas.common import ActorRef


class AutomationStep(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "type": "quality_checks_pass",
        "config": {},
        "summary": "Quality checks pass on new rows",
    }
    type_: str = Field(description="id from the catalog", alias="type")
    config: dict[str, Any]
    summary: str | None = Field(None, description="read-only, rendered by the backend")
    detail: str | None = Field(None, description="read-only second line under the summary (actions)")
    config_labels: dict[str, str] | None = Field(
        None, description="read-only display text of config values, by key (a dataset's name, a cron in words)"
    )


class AutomationTypeSpec(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "webhook",
        "label": "Webhook",
        "description": "Fires on an authenticated POST.",
        "fields": [],
        "disabled": True,
    }
    id: str
    label: str
    description: str
    fields_: list[dict[str, Any]] = Field(
        description="stage-catalog field schema; besides its types, 'probability' is a 0..1 chance drawn as a switch"
        " (off = 0) with its value",
        alias="fields",
    )
    disabled: bool


class AutomationCatalog(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "triggers": [
            {
                "id": "schedule",
                "label": "Schedule",
                "description": "Fires on a cron schedule.",
                "fields": [{"key": "cron", "label": "Check every", "type": "text", "default": "0 1 * * *"}],
                "disabled": False,
            },
            {
                "id": "dataset_change",
                "label": "Dataset change",
                "description": "",
                "fields": [
                    {"key": "dataset_id", "label": "Dataset", "type": "select"},
                    {"key": "min_new_rows", "label": "New rows at least", "type": "number", "default": 500},
                    {"key": "cron", "label": "Check every", "type": "text", "default": "0 1 * * *"},
                ],
                "disabled": False,
            },
            {
                "id": "metric",
                "label": "Metric",
                "description": "Fires when a deployment metric crosses a threshold.",
                "fields": [],
                "disabled": False,
            },
            {
                "id": "webhook",
                "label": "Webhook",
                "description": "Fires on an authenticated POST.",
                "fields": [],
                "disabled": False,
            },
        ],
        "conditions": [
            {
                "id": "no_active_run",
                "label": "No run of a pipeline is already active",
                "description": "",
                "fields": [{"key": "pipeline_id", "label": "Pipeline", "type": "select"}],
                "disabled": False,
            },
            {
                "id": "labelled_share",
                "label": "Labelled share of new rows",
                "description": "",
                "fields": [{"key": "min_share", "label": "At least", "type": "number", "default": 0.9}],
                "disabled": False,
            },
            {
                "id": "quality_checks_pass",
                "label": "Quality checks pass on new rows",
                "description": "",
                "fields": [],
                "disabled": False,
            },
        ],
        "actions": [
            {
                "id": "run_pipeline",
                "label": "Run pipeline",
                "description": "",
                "fields": [{"key": "pipeline_id", "label": "Pipeline", "type": "select"}],
                "disabled": False,
            },
            {
                "id": "notify",
                "label": "Notify",
                "description": "",
                "fields": [{"key": "channel", "label": "Channel", "type": "text"}],
                "disabled": False,
            },
            {
                "id": "promote_if_better",
                "label": "Promote if accuracy ≥ current",
                "description": "Promotion only happens when the new model is at least as accurate as production on the same test split. Otherwise the run is kept for review.",
                "fields": [],
                "disabled": False,
            },
        ],
    }
    triggers: list[AutomationTypeSpec]
    conditions: list[AutomationTypeSpec]
    actions: list[AutomationTypeSpec]


class Automation(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "au_1",
        "name": "Retrain when fundus dataset gets ≥500 new images",
        "enabled": True,
        "revision": 3,
        "created_by": {"user_id": "u_1", "name": "Chethan", "initials": "CH"},
        "run_as": "project service account",
        "trigger": {
            "type": "dataset_change",
            "config": {"dataset_id": "ds_fundus_2025", "min_new_rows": 500, "cron": "0 1 * * *"},
            "summary": "fundus-2025 (raw uploads) · ≥500 new rows",
            "config_labels": {"dataset_id": "fundus-2025 (raw uploads)", "cron": "day at 01:00 · cron 0 1 * * *"},
        },
        "conditions": [
            {
                "type": "no_active_run",
                "config": {"pipeline_id": "pl_5d2e"},
                "summary": "No run of retina-finetune is already active",
            },
            {"type": "labelled_share", "config": {"min_share": 0.9}, "summary": "Labelled share of new rows ≥ 90%"},
            {"type": "quality_checks_pass", "config": {}, "summary": "Quality checks pass on new rows"},
        ],
        "actions": [
            {
                "type": "run_pipeline",
                "config": {"pipeline_id": "pl_5d2e", "dataset": "newest"},
                "summary": "Run pipeline retina-finetune",
                "detail": "on the newest dataset version",
            },
            {
                "type": "notify",
                "config": {"channel": "#ml-team"},
                "summary": "Notify #ml-team",
                "detail": "with metrics and a link to the run",
            },
            {
                "type": "promote_if_better",
                "config": {"metric": "accuracy"},
                "summary": "Promote if accuracy ≥ current",
                "detail": "creates retina-classifier v4, keeps v3",
            },
        ],
        "trigger_description": "day at 01:00 · cron 0 1 * * *",
        "next_checks": ["2025-12-19T01:00:00+05:30", "2025-12-20T01:00:00+05:30", "2025-12-21T01:00:00+05:30"],
    }
    id: str
    name: str
    enabled: bool
    revision: int
    created_by: ActorRef | None = Field(None)
    run_as: str = Field(description="e.g. 'project service account'")
    trigger: AutomationStep
    conditions: list[AutomationStep]
    actions: list[AutomationStep]
    trigger_description: str = Field(description="e.g. 'day at 01:00 · cron 0 1 * * *'")
    next_checks: list[datetime]


class AutomationSummary(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "au_1",
        "name": "Retrain when fundus dataset gets ≥500 new images",
        "enabled": True,
        "revision": 4,
        "status": "ok",
        "status_text": "Last run Mon · promoted v3",
    }
    id: str
    name: str
    enabled: bool
    revision: int = Field(description="as in Automation; the switch raises it, so an open editor can follow")
    status: Literal["ok", "failed", "fired", "paused", "never_run"]
    status_text: str = Field(description="e.g. 'Last run Mon · promoted v3'")


class AutomationToggle(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"enabled": False}
    enabled: bool


class AutomationWrite(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "name": "Nightly evaluation on test split 02:00",
        "enabled": True,
        "trigger": {"type": "schedule", "config": {"cron": "0 2 * * *"}},
        "conditions": [],
        "actions": [{"type": "run_pipeline", "config": {"pipeline_id": "pl_eval"}}],
        "base_revision": None,
    }
    name: str
    enabled: bool
    trigger: AutomationStep = Field(description="(summary ignored)")
    conditions: list[AutomationStep]
    actions: list[AutomationStep]
    base_revision: int | None = Field(None, description="required on PUT")


class AutomationRun(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "atr_19",
        "started_at": "2025-12-15T01:00:00+05:30",
        "trigger_summary": "612 new images",
        "execution_id": "e11...",
        "run_number": 11,
        "result": "promoted",
        "result_text": "Promoted v3",
        "duration_seconds": 4440,
    }
    id: str
    started_at: datetime
    trigger_summary: str = Field(description="e.g. '612 new images'")
    execution_id: str | None = Field(None)
    run_number: int | None = Field(None)
    result: Literal["running", "promoted", "kept_for_review", "succeeded", "failed", "skipped"]
    result_text: str = Field(description="e.g. 'Kept for review (−0.4 pts)'")
    duration_seconds: float | None = Field(None)


AutomationStep.model_rebuild()
AutomationTypeSpec.model_rebuild()
AutomationCatalog.model_rebuild()
Automation.model_rebuild()
AutomationSummary.model_rebuild()
AutomationToggle.model_rebuild()
AutomationWrite.model_rebuild()
AutomationRun.model_rebuild()

# The automations list and run history as the design shows them.
AUTOMATIONS_EXAMPLE: list[dict[str, Any]] = [
    AutomationSummary.EXAMPLE,
    {
        "id": "au_2",
        "name": "Nightly evaluation on test split 02:00",
        "enabled": True,
        "status": "ok",
        "status_text": "Last run today 02:00 · passed",
    },
    {
        "id": "au_3",
        "name": "Re-run sweep weekly",
        "enabled": False,
        "status": "paused",
        "status_text": "Paused by Asha",
    },
    {
        "id": "au_4",
        "name": "Roll back if error rate >2% for 10 min",
        "enabled": True,
        "status": "fired",
        "status_text": "Fired 2 Dec · rolled back v2.1",
    },
]

AUTOMATION_RUNS_EXAMPLE: list[dict[str, Any]] = [
    AutomationRun.EXAMPLE,
    {
        "id": "atr_14",
        "started_at": "2025-12-08T01:00:00+05:30",
        "trigger_summary": "540 new images",
        "execution_id": "e7...",
        "run_number": 7,
        "result": "kept_for_review",
        "result_text": "Kept for review (−0.4 pts)",
        "duration_seconds": 3720,
    },
    {
        "id": "atr_9",
        "started_at": "2025-12-02T01:00:00+05:30",
        "trigger_summary": "505 new images",
        "execution_id": "e4...",
        "run_number": 4,
        "result": "failed",
        "result_text": "Failed: worker lost",
        "duration_seconds": 1080,
    },
    {
        "id": "atr_3",
        "started_at": "2025-11-24T01:00:00+05:30",
        "trigger_summary": "731 new images",
        "execution_id": "e2...",
        "run_number": 2,
        "result": "promoted",
        "result_text": "Promoted v2",
        "duration_seconds": 3480,
    },
]


class AutomationTemplate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "example_template",
        "name": "Example automation",
        "description": "What it does and when.",
        "trigger": {"type": "schedule", "config": {"cron": "0 3 * * *"}},
        "conditions": [],
        "actions": [{"type": "notify", "config": {}}],
        "needs": ["What the user still picks"],
    }
    id: str
    name: str
    description: str
    trigger: AutomationStep
    conditions: list[AutomationStep]
    actions: list[AutomationStep]
    needs: list[str] = Field(description="what the user still picks before saving (a pipeline, a dataset, a model name)")
