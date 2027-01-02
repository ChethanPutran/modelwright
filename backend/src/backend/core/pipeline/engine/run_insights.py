"""Views of one stored or live run for the run screens (d21 "Runs", "Lineage", "FailedRun", "Checkpoints").

Every function takes a run snapshot (the dict ``/pipelines/executions`` lists, from the orchestrator or the run store)
plus what the caller read from the stores, and returns plain dicts in the shape of the screen contracts. Nothing here
invents a value: what the platform does not record (machine, starter, determinism flags) is null or left out, and
``docs/design/ISSUES.md`` says so (ISS-0090..ISS-0093). Input content hashes (``step["input_hashes"]``) and the run
environment (``snapshot["environment"]``) are recorded since ISS-0093.

Plain module: no FastAPI imports; the only file access is reading checkpoint folders and checking that paths exist.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.common.enums import NodeType
from backend.core.engines.ml.runtime.graph_runtime import is_graph_model
from backend.core.engines.ml.training.retention import RetentionPolicy, read_ledger
from backend.core.pipeline.engine.metric_series import METRIC_SERIES_KEY
from backend.core.platform.environment import RunEnvironment, describe_environment, short_commit

logger = logging.getLogger(__name__)

# A snapshot step's ``type`` is its node type (orchestrator ``_node_summary``); the job-type spellings are kept for
# snapshots written before ISS-0193 was found.
TRAINING_STEP_TYPES = (NodeType.MODEL_TRAINING.value, NodeType.MODEL_FINETUNING.value, "training", "finetuning")
# Run states of the executor/run store as the run screens name them.
RUN_STATUS = {
    "created": "pending",
    "validating": "pending",
    "scheduled": "pending",
    "pending": "pending",
    "running": "running",
    "paused": "paused",
    "completed": "completed",
    "failed": "failed",
    "cancelled": "cancelled",
    "interrupted": "interrupted",
}
STEP_STATUS = {"retrying": "running", "queued": "pending", "interrupted": "cancelled"}
METRIC_LABELS = {
    "val_accuracy": "Val accuracy",
    "val_r2": "Val R²",
    "val_loss": "Val loss",
    "val_perplexity": "Val perplexity",
    "train_loss": "Train loss",
}
# Metrics where lower is better; the others (accuracy, R²) are better higher.
LOWER_IS_BETTER = {"val_loss", "val_perplexity", "train_loss"}
LOG_EXCERPT_LINES = 12
FULL_PROGRESS = 100.0  # step progress is a percentage
ERROR_TYPE_RE = re.compile(r"\b((?:[A-Za-z_][\w]*\.)*[A-Z]\w*(?:Error|Exception|Interrupt))\b")
HF_CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)$")
GRAPH_CHECKPOINT_FILE = "checkpoint.pt"
# What a Hugging Face Trainer checkpoint folder holds, by the file that shows it.
CHECKPOINT_PARTS = {
    "weights": ("model.safetensors", "pytorch_model.bin", "adapter_model.safetensors"),
    "optimizer": ("optimizer.pt",),
    "scheduler": ("scheduler.pt",),
    "rng": ("rng_state.pth",),
}
# Settings summarised in the failed step's one-line note, in this order.
SETTINGS_NOTE_KEYS = (
    ("learning_rate", "lr"),
    ("batch_size", "batch"),
    ("num_epochs", "epochs"),
    ("max_steps", "max steps"),
    ("strategy", "strategy"),
    ("lora_r", "LoRA rank"),
    ("mixed_precision", "precision"),
)
BUNDLE_MAX_ARTIFACT_BYTES = 4 * 1024**3


def _time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _series(step: dict[str, Any]) -> list[dict[str, Any]]:
    return [p for p in step.get(METRIC_SERIES_KEY) or [] if isinstance(p, dict)]


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def run_status(raw: Any) -> str:
    return RUN_STATUS.get(str(raw or ""), "pending")


def step_status(raw: Any) -> str:
    text = str(raw or "pending")
    return STEP_STATUS.get(text, text)


def find_step(snapshot: dict[str, Any], node_id: str) -> dict[str, Any] | None:
    return next((s for s in snapshot.get("steps") or [] if isinstance(s, dict) and s.get("node_id") == node_id), None)


def training_step(snapshot: dict[str, Any], node_id: str | None = None) -> dict[str, Any] | None:
    """The run's training step ``node_id``, or its last training step."""
    steps = [s for s in snapshot.get("steps") or [] if isinstance(s, dict) and s.get("type") in TRAINING_STEP_TYPES]
    if node_id:
        return next((s for s in steps if s.get("node_id") == node_id), None)
    return steps[-1] if steps else None


def has_training_step(snapshot: dict[str, Any]) -> bool:
    return training_step(snapshot) is not None


def previous_run(snapshot: dict[str, Any], runs: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The newest run of the same pipeline that started before this one."""
    started = _time(snapshot.get("started_at"))
    if started is None:
        return None
    earlier = [
        r
        for r in runs
        if r.get("execution_id") != snapshot.get("execution_id")
        and r.get("pipeline_name") == snapshot.get("pipeline_name")
        and (t := _time(r.get("started_at"))) is not None
        and t < started
    ]
    return max(earlier, key=lambda r: _time(r.get("started_at")) or started, default=None)


def _step_epoch(step: dict[str, Any]) -> tuple[int | None, int | None]:
    """The epoch the step has reached (from its chart points) and the epochs it was set to run."""
    epochs = [e for p in _series(step) if (e := _number(p.get("epoch"))) is not None]
    total = _number((step.get("settings") or {}).get("num_epochs"))
    return (int(epochs[-1]) if epochs else None), (int(total) if total is not None else None)


def _eta_seconds(step: dict[str, Any], now: datetime) -> int | None:
    """Time left of a running step, extrapolated from its progress so far."""
    progress = _number(step.get("progress"))
    started = _time(step.get("started_at"))
    if step_status(step.get("status")) != "running" or not progress or progress >= FULL_PROGRESS or started is None:
        return None
    elapsed = (now - started).total_seconds()
    return max(0, round(elapsed * (FULL_PROGRESS - progress) / progress)) if elapsed > 0 else None


def run_step(step: dict[str, Any], now: datetime) -> dict[str, Any]:
    epoch, total = _step_epoch(step)
    return {
        "node_id": str(step.get("node_id") or ""),
        "name": str(step.get("name") or step.get("node_id") or ""),
        "type": str(step.get("type") or ""),
        "status": step_status(step.get("status")),
        "started_at": step.get("started_at"),
        "ended_at": step.get("ended_at"),
        "progress": _number(step.get("progress")),
        "message": step.get("message"),
        "error": step.get("error"),
        "settings": step.get("settings") or {},
        "config_hash": step.get("config_hash"),
        "fingerprint": step.get("fingerprint"),
        "outputs": {k: v for k, v in (step.get("outputs") or {}).items() if isinstance(v, str)},
        "depends_on": [str(d) for d in step.get("depends_on") or []],
        "epoch": epoch,
        "epochs_total": total,
        "eta_seconds": _eta_seconds(step, now),
        "memory_used_gb": memory_used_gb(step),
        "memory_reserved_gb": _number(step.get("memory_reserved_gb")),
        "ran_on": ran_on(step),
        "repeat": step.get("repeat"),
    }


def ran_on(step: dict[str, Any]) -> str | None:
    """Where the step ran (D23 §11): its compute unit, else its machine; None when not recorded."""
    placed = step.get("placement") or {}
    found = placed.get("unit_id") or placed.get("machine_id")
    return str(found) if found else None


def memory_used_gb(step: dict[str, Any]) -> float | None:
    """The step's measured peak (ISS-0091): GPU memory when it ran with GPUs, else the RAM of its process."""
    peak = step.get("resource_peak") or {}
    with_gpus = bool((step.get("placement") or {}).get("gpu_count"))
    value = _number(peak.get("gpu_memory_gb")) if with_gpus else None
    return value if value is not None else _number(peak.get("ram_gb"))


def _seed(snapshot: dict[str, Any]) -> int | None:
    step = training_step(snapshot)
    seed = (step or {}).get("settings", {}).get("seed") if step else None
    return seed if isinstance(seed, int) and not isinstance(seed, bool) else None


def run_detail(
    snapshot: dict[str, Any],
    previous: dict[str, Any] | None,
    origin: dict[str, Any] | None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """``RunDetail``: the snapshot with the run's number, previous run, origin and per-step epoch and ETA."""
    now = now or datetime.now(UTC)
    return {
        "execution_id": str(snapshot.get("execution_id")),
        "number": int(snapshot.get("run_number") or 0),
        "pipeline_name": str(snapshot.get("pipeline_name") or ""),
        "project_id": str(snapshot.get("project_id") or ""),
        "status": run_status(snapshot.get("status")),
        "started_at": snapshot.get("started_at"),
        "ended_at": snapshot.get("ended_at"),
        "started_by": None,  # the run does not record an authenticated starter (ISS-0090)
        "error": snapshot.get("error"),
        "control": snapshot.get("control"),
        "seed": _seed(snapshot),
        "code_commit": None,  # not recorded (ISS-0090)
        "previous_execution_id": previous.get("execution_id") if previous else None,
        "previous_number": previous.get("run_number") if previous else None,
        "origin": origin or {"kind": "pipeline"},
        "pipeline_revision": snapshot.get("pipeline_revision"),
        "recipe_binding": snapshot.get("recipe_binding"),
        "definition_hash": snapshot.get("definition_hash"),
        "machine": ", ".join(sorted({p for s in snapshot.get("steps") or [] if isinstance(s, dict) if (p := ran_on(s))}))
        or None,
        "steps": [run_step(s, now) for s in snapshot.get("steps") or [] if isinstance(s, dict)],
    }


# ---------------------------------------------------------------- failure analysis


def failed_step(snapshot: dict[str, Any]) -> dict[str, Any] | None:
    """The run's first failed step."""
    return next(
        (s for s in snapshot.get("steps") or [] if isinstance(s, dict) and step_status(s.get("status")) == "failed"),
        None,
    )


def error_type(error: str, log_lines: list[dict[str, Any]]) -> str:
    """The exception class named in the error or its log lines (newest first); 'Error' when none is named."""
    for text in [error, *(str(e.get("message") or "") for e in reversed(log_lines))]:
        match = ERROR_TYPE_RE.search(text or "")
        if match:
            return match.group(1)
    return "Error"


def _settings_note(step: dict[str, Any]) -> str | None:
    settings = step.get("settings") or {}
    parts = [f"{label} {settings[key]}" for key, label in SETTINGS_NOTE_KEYS if settings.get(key) not in (None, "")]
    return "Settings: " + " · ".join(parts) if parts else None


def _failure_run(snapshot: dict[str, Any]) -> dict[str, Any]:
    return {
        "number": int(snapshot.get("run_number") or 0),
        "pipeline_name": str(snapshot.get("pipeline_name") or ""),
        "started_at": snapshot.get("started_at"),
        "ended_at": snapshot.get("ended_at"),
        "machine": None,
        "steps": [
            {
                "node_id": str(s.get("node_id") or ""),
                "name": str(s.get("name") or s.get("node_id") or ""),
                "status": step_status(s.get("status")),
                "note": s.get("summary") if step_status(s.get("status")) == "completed" else None,
            }
            for s in snapshot.get("steps") or []
            if isinstance(s, dict)
        ],
    }


def _failed_at(step: dict[str, Any]) -> dict[str, Any]:
    points = _series(step)
    last = points[-1] if points else {}
    epoch, step_no = _number(last.get("epoch")), _number(last.get("step"))
    started, ended = _time(step.get("started_at")), _time(step.get("ended_at"))
    elapsed = (ended - started).total_seconds() if started and ended else 0
    return {
        "epoch": int(epoch) if epoch is not None else None,
        "step": int(step_no) if step_no is not None else None,
        "elapsed_seconds": max(0, round(elapsed)),
    }


def failure_analysis(snapshot: dict[str, Any], step: dict[str, Any], log_lines: list[dict[str, Any]]) -> dict[str, Any]:
    """``FailureAnalysis`` of a failed step from what the run recorded: its error, the step's last log lines and
    chart point, and the run's step strip. No cause is guessed and no machine snapshot exists (ISS-0092)."""
    error = str(step.get("error") or snapshot.get("error") or "The step failed without an error message")
    first_line = error.strip().splitlines()[0] if error.strip() else error
    fixes: list[dict[str, Any]] = []
    if (step.get("outputs") or {}).get("checkpoint"):
        fixes.append(
            {
                "id": "resume",
                "title": "Resume from the kept checkpoint",
                "description": "The step kept a checkpoint; a new run can continue from it (resume_from).",
                "action": "open_checkpoints",
                "rerun": None,
                "primary": False,
            }
        )
    fixes.append(  # a plain retry always exists: steps that finished are reused (ISS-0256)
        {
            "id": "retry",
            "title": "Retry the run",
            "description": "Start a new run; steps that finished are reused and the failed step runs again.",
            "action": "rerun",
            "rerun": {"overrides": {}, "deterministic": False, "resume_from": None, "reuse_completed_steps": True},
            "primary": True,
            "button_label": "Retry",
        }
    )
    return {
        "node_id": str(step.get("node_id") or ""),
        "error_type": error_type(error, log_lines),
        "title": first_line[:200],
        "message": error,
        "explanation": None,
        "failed_at": _failed_at(step),
        "log_excerpt": log_lines[-LOG_EXCERPT_LINES:],
        "machine": [],
        "suggested_fixes": fixes,
        "settings_note": _settings_note(step),
        "run": _failure_run(snapshot),
    }


# ---------------------------------------------------------------- reproducibility record and comparison


def _local_paths(step: dict[str, Any]) -> list[str]:
    """Literal input paths of a step (``*_path`` settings that are not stage references)."""
    return [
        v.strip()
        for k, v in (step.get("settings") or {}).items()
        if k.endswith("_path") and isinstance(v, str) and v.strip() and not v.startswith("@stage:") and "/" in v
    ]


def produced_paths(snapshot: dict[str, Any]) -> set[str]:
    return {
        v
        for s in snapshot.get("steps") or []
        if isinstance(s, dict)
        for v in (s.get("outputs") or {}).values()
        if isinstance(v, str)
    }


def input_hashes(snapshot: dict[str, Any]) -> dict[str, str]:
    """{input path: sha256} over the run's steps, from the hashes taken when each step started (ISS-0093)."""
    hashes: dict[str, str] = {}
    for step in snapshot.get("steps") or []:
        if not isinstance(step, dict) or not isinstance(step.get("input_hashes"), dict):
            continue
        for entry in step["input_hashes"].values():
            if isinstance(entry, dict) and isinstance(entry.get("path"), str) and isinstance(entry.get("sha256"), str):
                hashes.setdefault(entry["path"], entry["sha256"])
    return hashes


def run_environment(snapshot: dict[str, Any]) -> RunEnvironment | None:
    """The environment the run recorded when it started; None for runs from before ISS-0093."""
    environment = snapshot.get("environment")
    if not isinstance(environment, dict):
        return None
    try:
        return RunEnvironment.model_validate(environment)
    except ValueError:
        logger.warning("Run %s has an unreadable environment record", snapshot.get("execution_id"))
        return None


def record_inputs(snapshot: dict[str, Any], dataset_of: Callable[[str], dict[str, Any] | None]) -> list[dict[str, Any]]:
    """What the run read from outside itself: uploaded datasets (``dataset_of(path)`` names them), other paths, and
    Model Studio graphs, with the content hash taken when the step read each path (null when it was not hashed: a
    hub model name, or a run from before ISS-0093). The platform commit comes last when the run recorded one."""
    produced, seen, inputs = produced_paths(snapshot), set(), []
    hashes = input_hashes(snapshot)
    for step in snapshot.get("steps") or []:
        if not isinstance(step, dict):
            continue
        settings = step.get("settings") or {}
        graph = settings.get("model_graph")
        if isinstance(graph, str) and graph.startswith("mg_") and graph not in seen:
            seen.add(graph)
            revision = settings.get("graph_revision")
            ref = f"{graph}@{revision}" if revision else graph
            inputs.append({"kind": "model_graph", "label": ref, "ref": ref, "sha256": None})
        hashed = [h["path"] for h in (step.get("input_hashes") or {}).values() if isinstance(h, dict) and h.get("path")]
        for path in [*_local_paths(step), *hashed]:
            if path in produced or path in seen:
                continue
            seen.add(path)
            dataset = dataset_of(path)
            if dataset is not None:
                version = dataset.get("version")
                label = f"{dataset.get('name')}@{version}" if version else str(dataset.get("name"))
                ref = f"{dataset.get('id')}@{version}" if version else str(dataset.get("id"))
                inputs.append({"kind": "dataset", "label": label, "ref": ref, "sha256": hashes.get(path)})
            else:
                label = Path(path).name or path
                inputs.append({"kind": "path", "label": label, "ref": path, "sha256": hashes.get(path)})
    environment = run_environment(snapshot)
    if environment is not None and environment.code_version and environment.code_version_source != "package":
        label = short_commit(environment.code_version, environment.code_version_source) or environment.code_version
        inputs.append({"kind": "code_commit", "label": label, "ref": environment.code_version, "sha256": None})
    return inputs


def _software(environment: RunEnvironment | None) -> list[dict[str, str]]:
    """``RunRecordValue`` rows: Python, the recorded packages that are installed, the CUDA build."""
    if environment is None:
        return []
    rows = [{"name": "python", "label": "Python", "value": environment.python}]
    rows += [{"name": name, "label": name, "value": v} for name, v in environment.packages.items() if v]
    if environment.cuda_version:
        rows.append({"name": "cuda", "label": "CUDA", "value": environment.cuda_version})
    if environment.code_version_source == "package" and environment.code_version:
        rows.append({"name": "platform", "label": "platform", "value": environment.code_version})
    return rows


def _pinned_check(inputs: list[dict[str, Any]]) -> dict[str, str]:
    """Every path and dataset input has a content hash; graphs are pinned by their revision, the commit by itself."""
    hashable = [i for i in inputs if i["kind"] in ("path", "dataset")]
    unpinned = [i for i in hashable if not i["sha256"]]
    unrevised = [i for i in inputs if i["kind"] == "model_graph" and "@" not in i["ref"]]
    if not unpinned and not unrevised:
        return {
            "id": "inputs_pinned",
            "title": "All inputs pinned",
            "detail": f"{len(hashable)} input(s) by sha256"
            + (", graphs by revision" if any(i["kind"] == "model_graph" for i in inputs) else ""),
            "status": "good",
        }
    names = [i["label"] for i in [*unpinned, *unrevised]]
    return {
        "id": "inputs_pinned",
        "title": "Some inputs are not pinned",
        "detail": f"{len(names)} without a content hash or revision, e.g. {names[0]}; a change would not be noticed",
        "status": "warning",
    }


def run_record(
    snapshot: dict[str, Any],
    dataset_of: Callable[[str], dict[str, Any] | None],
    path_exists: Callable[[str], bool],
    history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """``RunRecord`` with the checks the platform can make: inputs pinned by content hash, inputs and outputs still on
    disk, seed recorded. Software and hardware come from the run's environment record; determinism flags are not
    recorded (null)."""
    inputs = record_inputs(snapshot, dataset_of)
    environment = run_environment(snapshot)
    seed = _seed(snapshot)
    local = [i["ref"] for i in inputs if i["kind"] == "path"]
    for step in snapshot.get("steps") or []:
        if isinstance(step, dict):
            local += [p for p in _local_paths(step) if p not in local]
    outputs = sorted(p for p in produced_paths(snapshot) if p.startswith("/"))
    missing = [p for p in [*local, *outputs] if not path_exists(p)]
    checks = [
        _pinned_check(inputs),
        {
            "id": "artifacts_stored",
            "title": "Artifacts still stored" if not missing else "Some artifacts are gone",
            "detail": (
                f"{len(local)} input and {len(outputs)} output path(s) present"
                if not missing
                else f"{len(missing)} missing, e.g. {missing[0]}"
            ),
            "status": "good" if not missing else "failed",
        },
        {
            "id": "seed_recorded",
            "title": "Seed recorded" if seed is not None else "No seed recorded",
            "detail": f"training seed {seed}" if seed is not None else "the run has no training step with a seed",
            "status": "good" if seed is not None else "warning",
        },
        {
            "id": "environment_recorded",
            "title": "Environment recorded" if environment is not None else "No environment recorded",
            "detail": describe_environment(environment)
            if environment is not None
            else "the run started before environments were recorded",
            "status": "good" if environment is not None else "warning",
        },
    ]
    return {
        "execution_id": str(snapshot.get("execution_id")),
        "run_number": int(snapshot.get("run_number") or 0),
        "inputs": inputs,
        "seeds": [{"name": "global", "label": "global", "value": str(seed)}] if seed is not None else [],
        "deterministic": snapshot.get("deterministic") if snapshot.get("rerun_of") else None,
        "cudnn_benchmark": None,
        "hardware": _hardware(environment),
        "software": _software(environment),
        "started_by": None,
        "started_at": snapshot.get("started_at"),
        "checks": checks,
        "reruns": [  # runs started by POST .../rerun of this one, newest first (ISS-0256)
            {"execution_id": str(r["execution_id"]), "run_number": int(r.get("run_number") or 0),
             "started_at": r.get("started_at")}
            for r in history or []
            if r.get("rerun_of") == snapshot.get("execution_id") and r.get("started_at")
        ],
    }


def _hardware(environment: RunEnvironment | None) -> str | None:
    if environment is None:
        return None
    if environment.device != "cuda":
        return "CPU"
    count = max(environment.gpu_count, 1)
    cuda = f" · CUDA {environment.cuda_version}" if environment.cuda_version else ""
    return f"{count}× {environment.gpu_name or 'GPU'}{cuda}"


def final_metrics(snapshot: dict[str, Any]) -> dict[str, float]:
    """The last charted value of each metric, over the run's steps (a later step's value wins)."""
    out: dict[str, float] = {}
    for step in snapshot.get("steps") or []:
        if not isinstance(step, dict):
            continue
        for point in _series(step):
            for name in METRIC_LABELS:
                value = _number(point.get(name))
                if value is not None:
                    out[name] = value
    return out


def compare_runs(snapshot: dict[str, Any], other: dict[str, Any], tolerance: float) -> dict[str, Any]:
    """``RunComparison`` of the runs' final metrics; matched when every metric both runs have is within tolerance."""
    mine, theirs = final_metrics(snapshot), final_metrics(other)
    rows = []
    for name, label in METRIC_LABELS.items():
        if name not in mine and name not in theirs:
            continue
        a, b = mine.get(name), theirs.get(name)
        rows.append(
            {
                "name": name,
                "label": label,
                "value": a,
                "other_value": b,
                "diff": round(b - a, 6) if a is not None and b is not None else None,
            }
        )
    diffs = [d for r in rows if isinstance(d := r["diff"], float)]
    return {
        "execution_id": str(snapshot.get("execution_id")),
        "other_execution_id": str(other.get("execution_id")),
        "run_number": int(snapshot.get("run_number") or 0),
        "other_run_number": int(other.get("run_number") or 0),
        "metrics": rows,
        "tolerance": tolerance,
        "matched": bool(diffs) and all(abs(d) <= tolerance for d in diffs),
    }


# ---------------------------------------------------------------- checkpoints


def _output_dir(step: dict[str, Any]) -> Path | None:
    outputs, settings = step.get("outputs") or {}, step.get("settings") or {}
    for value in (outputs.get("model_path"), outputs.get("output_path"), settings.get("output_model_path")):
        if isinstance(value, str) and value.strip():
            return Path(value)
    checkpoint = outputs.get("checkpoint")
    if isinstance(checkpoint, str) and checkpoint:
        path = Path(checkpoint)
        return path.parent.parent if HF_CHECKPOINT_RE.match(path.name) else path.parent
    return None


def picture_steps(snapshot: dict[str, Any], node_id: str | None = None) -> list[tuple[dict[str, Any], Path]]:
    """The run's training steps (or just ``node_id``) with the folder each writes its model to."""
    steps = [s for s in snapshot.get("steps") or [] if isinstance(s, dict) and s.get("type") in TRAINING_STEP_TYPES]
    chosen = [s for s in steps if node_id is None or s.get("node_id") == node_id]
    return [(s, folder) for s in chosen if (folder := _output_dir(s)) is not None]


def _folder_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _parts(path: Path) -> list[str]:
    if path.is_file():
        return ["weights", "optimizer"]  # the graph trainer's checkpoint.pt holds the model and optimizer state
    return [part for part, names in CHECKPOINT_PARTS.items() if any((path / n).exists() for n in names)]


def _hf_state(path: Path) -> dict[str, Any]:
    try:
        state: dict[str, Any] = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return state


def _metrics_at(step_no: float, points: list[dict[str, Any]]) -> dict[str, float]:
    """The latest value of each metric charted at or before ``step_no``."""
    out: dict[str, float] = {}
    for point in points:
        at = _number(point.get("step"))
        if at is None or at > step_no:
            continue
        for name in METRIC_LABELS:
            value = _number(point.get(name))
            if value is not None:
                out[name] = value
    return out


def _epoch_at(step_no: float, points: list[dict[str, Any]]) -> float | None:
    """The epoch of the series point charted at ``step_no`` (None when none was)."""
    for point in points:
        if _number(point.get("step")) == step_no:
            return _number(point.get("epoch"))
    return None


def _created(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()


def scan_checkpoints(step: dict[str, Any]) -> list[dict[str, Any]]:
    """Checkpoints of a training step that are on disk, newest first.

    The LM trainer keeps ``checkpoints/checkpoint-<step>`` folders while it trains (``save_total_limit``) and keeps
    them after the step only when it was stopped; the graph trainer keeps one ``checkpoint.pt`` when stopped (or kept
    by ``keep_last``), and with a best-k policy a copy of each in ``checkpoints/checkpoint-<step>/checkpoint.pt``. Pruned
    checkpoints are not recorded anywhere, so only present ones are listed (ISS-0094)."""
    root = _output_dir(step)
    points = _series(step)
    found: list[dict[str, Any]] = []
    if root is None:
        return found
    folder = root / "checkpoints"
    candidates = [p for p in folder.iterdir() if HF_CHECKPOINT_RE.match(p.name)] if folder.is_dir() else []
    for path in candidates:
        match = HF_CHECKPOINT_RE.match(path.name)
        if match is None:
            continue
        number = int(match.group(1))
        # A graph run's best-k copy (checkpoint-<step>/checkpoint.pt) has no trainer state: its epoch is the series'.
        graph_copy = (path / GRAPH_CHECKPOINT_FILE).is_file()
        state = {} if graph_copy else _hf_state(path)
        epoch = _number(state.get("epoch")) if not graph_copy else _epoch_at(number, points)
        found.append(
            {
                "id": f"ck_{number}",
                "epoch": int(epoch) if epoch is not None else None,
                "step": number,
                "metrics": _metrics_at(number, points),
                "size_bytes": _folder_size(path),
                "state": "kept",
                "is_best": False,
                "is_last": False,
                "uri": str(path),
                # A graph's copy is exported with the step's finished model folder, so it needs one (ISS-0137).
                "promotable": is_graph_model(root) if graph_copy else True,
                "created_at": _created(path),
                "includes": _parts(path),
            }
        )
    graph_file = root / GRAPH_CHECKPOINT_FILE
    if graph_file.is_file():
        last = points[-1] if points else {}
        epoch, at = _number(last.get("epoch")), _number(last.get("step"))
        found.append(
            {
                "id": "ck_graph",
                "epoch": int(epoch) if epoch is not None else None,
                "step": int(at) if at is not None else 0,
                "metrics": _metrics_at(at, points) if at is not None else {},
                "size_bytes": graph_file.stat().st_size,
                "state": "kept",
                "is_best": False,
                "is_last": False,
                "uri": str(graph_file),
                "promotable": is_graph_model(root),  # exported with the step's finished model folder (ISS-0137)
                "created_at": _created(graph_file),
                "includes": _parts(graph_file),
            }
        )
    found.sort(key=lambda c: c["step"], reverse=True)
    return found


def _best_metric(points: list[dict[str, Any]]) -> str:
    """The metric checkpoints are ranked by: the first of accuracy, R², validation loss, perplexity the step charted."""
    for name in ("val_accuracy", "val_r2", "val_loss", "val_perplexity"):
        if any(_number(p.get(name)) is not None for p in points):
            return name
    return "val_loss"


def checkpoint_list(
    snapshot: dict[str, Any],
    step: dict[str, Any],
    policy: RetentionPolicy | None = None,
    project_used_bytes: int | None = None,
    project_quota_bytes: int | None = None,
) -> dict[str, Any]:
    """``CheckpointList`` of one training step: the checkpoints on disk ranked by the step's validation metric.

    With the project's retention ``policy`` active, checkpoints are ranked by its metric, the policy is the one shown
    and the checkpoints it pruned (``checkpoints/retention.json``) are listed as pruned. Without one, the retention
    block describes what the trainers do by default (keep the last ``save_total_limit`` while training, keep them
    after the step only when it was stopped). ``project_used_bytes`` is the project-wide usage the caller added up (ISS-0136); ``project_quota_bytes`` is the project's quota."""
    points = _series(step)
    active = policy is not None and policy.is_active
    metric = policy.metric if policy is not None and active else _best_metric(points)
    mode = policy.mode if policy is not None and active else ("min" if metric in LOWER_IS_BETTER else "max")
    items = scan_checkpoints(step)
    ranked = [c for c in items if metric in c["metrics"]]
    best = (min if mode == "min" else max)(ranked, key=lambda c: c["metrics"][metric], default=None)
    if best is not None:
        best["is_best"] = True
    if items:
        items[0]["is_last"] = True
    includes = sorted({part for c in items for part in c.pop("includes")})
    sizes = sorted(c["size_bytes"] for c in items)
    kept_bytes = sum(sizes)
    ledger = read_ledger(_output_dir(step))
    pruned = [
        {
            "id": p["id"],
            "epoch": p.get("epoch"),
            "step": p["step"],
            "metrics": p.get("metrics") or {},
            "size_bytes": None,
            "state": "pruned",
            "is_best": False,
            "is_last": False,
            "uri": None,
            "promotable": False,
            "created_at": p.get("created_at") or p.get("pruned_at"),
        }
        for p in ledger
    ]
    limit = (step.get("settings") or {}).get("save_total_limit")
    status = step_status(step.get("status"))
    summary = [str(snapshot.get("pipeline_name") or ""), status, f"{len(items)} checkpoint(s) on disk"]
    if step.get("summary"):
        summary.append(str(step["summary"]))
    if active and policy is not None:
        policy_label = policy.label()
    elif isinstance(limit, int):
        policy_label = f"last {limit} while training; kept after the step only when it is stopped"
    else:
        policy_label = "kept after the step only when it is stopped"
    shown = (
        policy.to_dict()
        if active and policy is not None
        else {"keep_best": 0, "metric": metric, "mode": mode, "keep_last": True}
    )
    return {
        "execution_id": str(snapshot.get("execution_id")),
        "run_number": int(snapshot.get("run_number") or 0),
        "node_id": str(step.get("node_id") or ""),
        "summary": " · ".join(part for part in summary if part),
        "metric": metric,
        "metric_name": METRIC_LABELS.get(metric, metric).replace("Val ", "Validation "),
        "metric_labels": dict(METRIC_LABELS),
        "metric_history": [[_number(p.get("epoch")) or p["step"], p[metric]] for p in points if _number(p.get(metric)) is not None],
        "best_checkpoint_id": best["id"] if best else None,
        "items": sorted([*items, *pruned], key=lambda c: c["step"], reverse=True),
        "retention": {
            "policy": {**shown, "quota_bytes": project_quota_bytes},
            "kept": len(items),
            "kept_bytes": kept_bytes,
            "pruned": len(pruned),
            "freed_bytes": sum(int(p.get("size_bytes") or 0) for p in ledger),
            "typical_size_bytes": sizes[len(sizes) // 2] if sizes else None,
            "includes": includes,
            "policy_label": policy_label,
        },
        "storage_used_bytes": kept_bytes,
        "project_quota_bytes": project_quota_bytes,
        "project_used_bytes": project_used_bytes,
        "promote_target": None,  # the screen picks the registry model; there is no default per run
    }


# ---------------------------------------------------------------- audit bundle


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_audit_bundle(documents: dict[str, Any], log_text: str, artifact_paths: list[str] | None = None) -> Path:
    """A temporary zip with each document as JSON, the run log, the given artifact files or folders, and
    ``hashes.json`` (sha256 of every member). The caller deletes it. Raises ``ValueError`` when the artifacts are over
    ``BUNDLE_MAX_ARTIFACT_BYTES``."""
    files: list[tuple[Path, str]] = []
    for raw in artifact_paths or []:
        root = Path(raw)
        if root.is_file():
            files.append((root, f"artifacts/{root.name}"))
        elif root.is_dir():
            files += [
                (f, f"artifacts/{root.name}/{f.relative_to(root)}") for f in sorted(root.rglob("*")) if f.is_file()
            ]
    total = sum(f.stat().st_size for f, _ in files)
    if total > BUNDLE_MAX_ARTIFACT_BYTES:
        raise ValueError(
            f"The run's artifacts are {total / 1024**3:.1f} GB; bundles hold at most "
            f"{BUNDLE_MAX_ARTIFACT_BYTES / 1024**3:.0f} GB. Export without artifacts."
        )
    handle, name = tempfile.mkstemp(prefix="audit-", suffix=".zip")
    os.close(handle)
    target = Path(name)
    hashes: dict[str, str] = {}
    try:
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
            for doc_name, content in documents.items():
                data = json.dumps(content, indent=2, default=str).encode("utf-8")
                archive.writestr(f"{doc_name}.json", data)
                hashes[f"{doc_name}.json"] = _sha256(data)
            log_bytes = log_text.encode("utf-8")
            archive.writestr("logs.txt", log_bytes)
            hashes["logs.txt"] = _sha256(log_bytes)
            for path, arcname in files:
                digest = hashlib.sha256()
                with path.open("rb") as handle_in:
                    while chunk := handle_in.read(1 << 20):
                        digest.update(chunk)
                hashes[arcname] = digest.hexdigest()
                archive.write(path, arcname=arcname)
            archive.writestr("hashes.json", json.dumps(hashes, indent=2))
    except OSError:
        target.unlink(missing_ok=True)
        raise
    logger.info("Wrote audit bundle %s (%d members)", target, len(hashes) + 1)
    return target
