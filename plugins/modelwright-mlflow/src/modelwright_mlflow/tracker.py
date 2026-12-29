"""Copies a finished run to the MLflow server or folder in ``MLFLOW_TRACKING_URI``.

One experiment per project; one MLflow run per pipeline run, with one nested run per step that started. Files stay where
the platform keeps them: a step's output paths are tags.
"""

from __future__ import annotations

import math
import os
import re
import threading
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from backend.core.platform.config import settings

if TYPE_CHECKING:
    from mlflow import MlflowClient

EXPERIMENT_PREFIX = "modelwright/"
STATUS = {"completed": "FINISHED", "failed": "FAILED"}  # anything else (stopped, skipped) is KILLED
MAX_TEXT = 5000  # MLflow refuses longer parameters (6000) and tags (8000)
PARAMS_PER_CALL, METRICS_PER_CALL = 100, 1000  # MLflow's limits for one request
# Read by MLflow when it is imported or calls a server; a value set by the operator wins. It must not report usage to its
# makers, and a server that is down must not hold a thread for long.
ENVIRONMENT = {
    "MLFLOW_DISABLE_TELEMETRY": "true",
    "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "2",
    "MLFLOW_HTTP_REQUEST_TIMEOUT": "30",
}
_NOT_IN_NAMES = re.compile(r"[^\w\-. /]")
_lock = threading.Lock()  # runs that end together must not create the experiment twice


def log_run(run: dict[str, Any]) -> None:
    """Copy one finished run (an entry of the run history)."""
    with _lock:
        client, artifacts = _client(settings.MLFLOW_TRACKING_URI)
        experiment = _experiment(client, str(run.get("project_id") or "default"), artifacts)
        number = f" #{run['run_number']}" if run.get("run_number") else ""
        parent = _create(client, experiment, f"{run.get('pipeline_name') or 'Pipeline'}{number}", run, _run_tags(run))
        for step in run.get("steps") or []:
            if step.get("started_at"):
                _log_step(client, experiment, parent, step)
        client.set_terminated(parent, _status(run), _millis(run.get("ended_at")))


def _client(uri: str) -> tuple[MlflowClient, str | None]:
    """The client, and where MLflow keeps files when the platform chooses it (a local folder)."""
    for name, value in ENVIRONMENT.items():
        os.environ.setdefault(name, value)
    from mlflow import MlflowClient  # slow to import: only when a run ends

    if "://" in uri or uri.startswith("databricks"):
        return MlflowClient(tracking_uri=uri), None
    # MLflow no longer writes its plain-file format: a folder holds an SQLite database.
    folder = Path(uri).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    return MlflowClient(tracking_uri=f"sqlite:///{folder / 'mlflow.db'}"), (folder / "artifacts").as_uri()


def _experiment(client: MlflowClient, project_id: str, artifacts: str | None) -> str:
    name = f"{EXPERIMENT_PREFIX}{project_id}"
    found = client.get_experiment_by_name(name)
    if found is None:
        return str(client.create_experiment(name, artifact_location=artifacts))
    if found.lifecycle_stage == "deleted":
        client.restore_experiment(found.experiment_id)
    return str(found.experiment_id)


def _create(client: MlflowClient, experiment: str, name: str, entry: dict[str, Any], tags: dict[str, str]) -> str:
    created = client.create_run(experiment, start_time=_millis(entry.get("started_at")), tags=tags, run_name=name)
    return str(created.info.run_id)


def _log_step(client: MlflowClient, experiment: str, parent: str, step: dict[str, Any]) -> None:
    from mlflow.entities import Param

    tags = {"mlflow.parentRunId": parent, **_step_tags(step)}
    run_id = _create(client, experiment, str(step.get("name") or step["node_id"]), step, tags)
    params = [Param(name, value[:MAX_TEXT]) for name, value in _flat(step.get("settings") or {})]
    for start in range(0, len(params), PARAMS_PER_CALL):
        client.log_batch(run_id, params=params[start : start + PARAMS_PER_CALL])
    metrics = _metrics(step)
    for start in range(0, len(metrics), METRICS_PER_CALL):
        client.log_batch(run_id, metrics=metrics[start : start + METRICS_PER_CALL])
    client.set_terminated(run_id, _status(step), _millis(step.get("ended_at")))


def _metrics(step: dict[str, Any]) -> list[Any]:
    """The curves of the step and the figures it ended with. A figure that also has a curve is named ``final_…``: it is
    the kept model's, which is not always the curve's last point."""
    from mlflow.entities import Metric

    at = _millis(step.get("ended_at")) or _millis(step.get("started_at")) or 0
    found, curves = [], set()
    for point in step.get("metric_series") or []:
        for name, value in _numbers({k: v for k, v in point.items() if k != "step"}):
            curves.add(name)
            found.append(Metric(name, value, at, int(point.get("step") or 0)))
    figures = {**(step.get("metrics") or {}), "train_seconds": step.get("train_seconds")}
    for name, value in _numbers(figures):
        found.append(Metric(f"final_{name}" if name in curves else name, value, at, 0))
    return found


def _run_tags(run: dict[str, Any]) -> dict[str, str]:
    environment = run.get("environment") or {}
    return _tags(
        {
            "execution_id": run.get("execution_id"),
            "pipeline_id": run.get("pipeline_id"),
            "project_id": run.get("project_id"),
            "status": run.get("status"),
            "rerun_of": run.get("rerun_of"),
            "error": run.get("error"),
            "code_version": environment.get("code_version"),
        }
    )


def _step_tags(step: dict[str, Any]) -> dict[str, str]:
    return _tags(
        {
            "step_id": step.get("node_id"),
            "step_type": step.get("type"),
            "status": step.get("status"),
            "fingerprint": step.get("fingerprint"),
            "error": step.get("error"),
            **{f"output.{name}": path for name, path in (step.get("outputs") or {}).items()},
        }
    )


def _tags(values: dict[str, Any]) -> dict[str, str]:
    return {f"modelwright.{_name(k)}": str(v)[:MAX_TEXT] for k, v in values.items() if v not in (None, "")}


def _flat(values: dict[str, Any], prefix: str = "") -> Iterator[tuple[str, str]]:
    """Settings as (name, text), nested ones as ``outer.inner``; empty ones are left out."""
    for key, value in values.items():
        name = f"{prefix}{_name(key)}"
        if isinstance(value, dict):
            yield from _flat(value, f"{name}.")
        elif value not in (None, "", []):
            yield name, str(value)


def _numbers(values: dict[str, Any], prefix: str = "") -> Iterator[tuple[str, float]]:
    for key, value in values.items():
        name = f"{prefix}{_name(key)}"
        if isinstance(value, dict):
            yield from _numbers(value, f"{name}.")
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            yield name, float(value)


def _name(key: Any) -> str:
    return _NOT_IN_NAMES.sub("_", str(key))[:200]


def _status(entry: dict[str, Any]) -> str:
    return STATUS.get(str(entry.get("status")), "KILLED")


def _millis(moment: str | None) -> int | None:
    return int(datetime.fromisoformat(moment).timestamp() * 1000) if moment else None
