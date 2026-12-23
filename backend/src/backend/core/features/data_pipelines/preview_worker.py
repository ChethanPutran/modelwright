"""Runs a data-pipeline preview in a child process with a hard time limit (ISS-0159).

The preview's own checkpoint stops it between rows after ``PreviewJob.time_limit`` (``PREVIEW_TIME_LIMIT_SECONDS``, or
``PREVIEW_MODEL_TIME_LIMIT_SECONDS`` when a generator calls a model); a step stuck inside one call (a slow or hostile
file decode) never reaches that check, so the parent kills the child once ``time_limit + PREVIEW_KILL_GRACE_SECONDS``
have passed. The child is started with ``spawn`` (a fork of
the threaded API process could inherit held locks); it rebuilds the dataset store and the few settings the preview's
path checks read from a ``PreviewJob``, and sends back ``("ok", result)`` or ``("error", kind, message, node_id,
field)`` over a pipe.
"""

from __future__ import annotations

import logging
import multiprocessing
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

from backend.core.features.data_pipelines.config import PREVIEW_KILL_GRACE_SECONDS, PREVIEW_TIME_LIMIT_SECONDS
from backend.core.features.data_pipelines.graph import DocumentError
from backend.core.features.data_pipelines.rows import PreviewTimeout, StepError

logger = logging.getLogger(__name__)

# Settings the child needs for the preview's path checks (core/pipeline/engine/artifact_resolver.check_input_path);
# copied because tests and the Settings screen change them in the running process.
PREVIEW_SETTINGS = (
    "RUNTIME_PATH",
    "INPUT_PATH_ROOTS",
    "INPUT_PATH_CHECK",
    "DATA_STORAGE_PATH",
    "MODEL_STORAGE_PATH",
    "DATA_GENERATION_LLM_URLS",  # an LLM generator's base URL is checked in the child
    "PLUGINS_ENABLED",  # the child loads the enabled plugins: a pipeline's framework may come from one
    "PLUGINS_ALLOW_DIRECTORY",
)
JOIN_SECONDS = 5.0
# Errors rebuilt with their type in the parent; anything else becomes PreviewWorkerError with its message.
_KNOWN_ERRORS: dict[str, type[Exception]] = {
    "PreviewTimeout": PreviewTimeout,
    "StepError": StepError,
    "DocumentError": DocumentError,
}


class PreviewWorkerError(RuntimeError):
    """The preview process failed or exited without an answer."""


@dataclass(frozen=True)
class PreviewJob:
    """Everything a preview process needs, picklable."""

    document: dict[str, Any]
    node_id: str
    project_id: str
    sample_rows: int
    datasets_root: str
    datasets_max_bytes: int
    files_dir: str
    preview_id: str
    now: datetime
    settings: dict[str, Any]
    columns_only: bool = False  # answer with the columns reaching ``node_id`` instead of a preview
    generators: dict[str, dict[str, Any]] = field(default_factory=dict)  # looked-up generators (D25)
    # Secrets the generators reference, read by the parent through the project's secret store (and the reasons of
    # those it could not read); the values cross the pipe to the child only.
    secrets: dict[str, str] = field(default_factory=dict, repr=False)
    secret_errors: dict[str, str] = field(default_factory=dict)
    time_limit: float = PREVIEW_TIME_LIMIT_SECONDS  # longer for generators that call a model


def _child(conn: Connection, job: PreviewJob) -> None:
    """The child process: run the preview and send the outcome."""
    from backend.core.engines.datasets.store import DatasetStore
    from backend.core.features.data_pipelines.context import make_context
    from backend.core.features.data_pipelines.preview import build_preview, deadline_checkpoint
    from backend.core.features.plugins import ensure_plugins_loaded
    from backend.core.platform.config import settings

    for name, value in job.settings.items():
        setattr(settings, name, value)
    try:
        ensure_plugins_loaded()  # a fresh interpreter: plugin frameworks (Polars, Spark) are registered again
        datasets = DatasetStore(Path(job.datasets_root), job.datasets_max_bytes)
        # Files a step generates (images of a generator step) live only as long as this process: a preview saves the
        # samples it shows into its own folder.
        work = tempfile.TemporaryDirectory(prefix="mw-preview-")
        ctx = make_context(
            job.project_id,
            datasets,
            deadline_checkpoint(job.time_limit),
            job.sample_rows,
            generators=job.generators,
            work_dir=Path(work.name),
            secrets=job.secrets,
            secret_errors=job.secret_errors,
            columns_only=job.columns_only,
        )
        if job.columns_only:
            from backend.core.features.data_pipelines.columns import input_columns

            result = input_columns(job.document, job.node_id, ctx)
        else:
            result = build_preview(job.document, job.node_id, ctx, Path(job.files_dir), job.preview_id, job.now)
        conn.send(("ok", result))
    except Exception as exc:  # the process boundary: every error goes back to the parent
        logger.exception("Preview %s failed", job.preview_id)
        conn.send(("error", type(exc).__name__, str(exc), getattr(exc, "node_id", None), getattr(exc, "field", None)))
    finally:
        conn.close()
        if "work" in locals():
            work.cleanup()


def _error(kind: str, message: str, node_id: str | None, field: str | None) -> Exception:
    cls = _KNOWN_ERRORS.get(kind)
    if cls is PreviewTimeout:
        return PreviewTimeout(message)
    if cls is StepError:
        return StepError(message, node_id, field)
    if cls is DocumentError:
        return DocumentError(message, node_id, field)
    return PreviewWorkerError(f"The preview failed: {message}")


def run_preview(job: PreviewJob, hard_limit_seconds: float | None = None) -> dict[str, Any]:
    """Run ``job`` in a child process (blocking; call it from a thread). Kills the child and raises PreviewTimeout
    once ``hard_limit_seconds`` (default: the preview time limit plus a grace for start-up) have passed."""
    limit = job.time_limit + PREVIEW_KILL_GRACE_SECONDS if hard_limit_seconds is None else hard_limit_seconds
    spawn = multiprocessing.get_context("spawn")
    receiver, sender = spawn.Pipe(duplex=False)
    process = spawn.Process(target=_child, args=(sender, job), name=f"preview-{job.preview_id}", daemon=True)
    process.start()
    sender.close()
    try:
        if not receiver.poll(limit):
            process.kill()
            process.join(JOIN_SECONDS)
            logger.warning("Killed preview %s after %.0f s", job.preview_id, limit)
            raise PreviewTimeout(
                f"The preview took longer than {limit:g} s and was stopped; preview fewer rows or an earlier step"
            )
        try:
            answer = receiver.recv()
        except EOFError as exc:
            process.join(JOIN_SECONDS)
            raise PreviewWorkerError(f"The preview process exited without an answer (code {process.exitcode})") from exc
    finally:
        receiver.close()
        if process.is_alive():
            process.join(JOIN_SECONDS)
            if process.is_alive():
                process.kill()
                process.join(JOIN_SECONDS)
    if answer[0] == "ok":
        result: dict[str, Any] = answer[1]
        return result
    raise _error(*answer[1:])
