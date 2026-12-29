"""Checking automation steps against the catalog, and the read-only texts the screen shows (summary, detail,
config_labels)."""

from __future__ import annotations

from typing import Any

from backend.core.features.automations import AutomationError
from modelwright_automations import cron
from modelwright_automations.catalog import DEFAULT_CRON, OUTCOMES, spec


def clean(kind: str, step: dict[str, Any]) -> dict[str, Any]:
    """``{type, config}`` of a step with the catalog defaults filled in; AutomationError for anything invalid."""
    found = spec(kind, str(step.get("type")))
    if found is None:
        raise AutomationError(f"Unknown {kind} type {step.get('type')!r}; see GET /automations/catalog")
    if found["disabled"]:
        raise AutomationError(f"The {kind} '{found['label']}' is not available: {found['description']}")
    given = dict(step.get("config") or {})
    known = {f["key"] for f in found["fields"]}
    extra = sorted(set(given) - known)
    if extra:
        raise AutomationError(f"{found['label']} has no setting(s) {', '.join(extra)}")
    config: dict[str, Any] = {}
    for f in found["fields"]:
        value = given.get(f["key"], f.get("default"))
        if value in (None, "") and f.get("required"):
            raise AutomationError(f"{found['label']}: set {f['label']}")
        if value not in (None, ""):
            config[f["key"]] = value
    if "cron" in config:
        try:
            cron.parse(str(config["cron"]))
        except cron.CronError as exc:
            raise AutomationError(str(exc)) from exc
    if config.get("outcome") not in (None, *OUTCOMES):
        raise AutomationError(f"outcome is one of {', '.join(OUTCOMES)}")
    if "min_new_rows" in config and (not isinstance(config["min_new_rows"], int) or config["min_new_rows"] < 0):
        raise AutomationError("New rows at least must be a whole number ≥ 0")
    return {"type": found["id"], "config": config}


def trigger_cron(trigger: dict[str, Any]) -> cron.Cron | None:
    """The cron a trigger is checked on (schedule, dataset change), else None (checked continuously)."""
    if trigger["type"] in ("schedule", "dataset_change"):
        return cron.parse(str(trigger["config"].get("cron") or DEFAULT_CRON))
    return None


def describe_trigger(trigger: dict[str, Any]) -> str:
    """'day at 01:00 UTC · cron 0 1 * * *', or how a continuous trigger is checked."""
    when = trigger_cron(trigger)
    return cron.describe(when) if when is not None else "checked every minute"


def render(kind: str, step: dict[str, Any], names: dict[str, dict[str, str]]) -> dict[str, Any]:
    """The AutomationStep with summary, detail and config_labels; ``names`` maps pipeline and dataset ids."""
    config = step["config"]
    pipeline = names["pipelines"].get(str(config.get("pipeline_id")), config.get("pipeline_id"))
    dataset = names["datasets"].get(str(config.get("dataset_id")), config.get("dataset_id"))
    labels: dict[str, str] = {}
    if "pipeline_id" in config:
        labels["pipeline_id"] = str(pipeline)
    if "dataset_id" in config:
        labels["dataset_id"] = str(dataset)
    if "cron" in config:
        labels["cron"] = cron.describe(cron.parse(str(config["cron"])))
    summary, detail = _texts(step["type"], config, pipeline, dataset)
    return {"type": step["type"], "config": config, "summary": summary, "detail": detail, "config_labels": labels}


def _texts(type_id: str, config: dict[str, Any], pipeline: Any, dataset: Any) -> tuple[str, str | None]:
    texts: dict[str, tuple[str, str | None]] = {
        "schedule": (f"On schedule · {cron.describe(cron.parse(str(config.get('cron', DEFAULT_CRON))))}", None),
        "run_completed": (
            f"A run of {pipeline} {'ends' if config.get('outcome') == 'any' else config.get('outcome')}",
            None,
        ),
        "dataset_change": (f"{dataset} · ≥{config.get('min_new_rows', 0)} new rows", None),
        "no_active_run": (f"No run of {pipeline} is already active", None),
        "quality_checks_pass": (f"Quality checks pass on {dataset or 'the dataset'}", None),
        "run_pipeline": (f"Run pipeline {pipeline}", "as the project's automation account"),
        "promote_if_better": (
            f"Promote if {config.get('metric', 'accuracy')} ≥ production",
            f"registers the run's model as a new version of {config.get('model_name')}",
        ),
        "notify": ("Notify the project", "in-app notification with the outcome and a link to the run"),
    }
    return texts.get(type_id, (type_id, None))
