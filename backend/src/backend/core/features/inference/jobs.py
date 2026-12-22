"""Batch inference jobs as the Batch inference screen sees them: steps from the run store plus their predictions file.

A job is a batch inference step (its id is the job id). Counts, the class histogram and low-confidence rows are read
from ``predictions.jsonl`` as it is written, so they work while the job runs; throughput and totals come from the
step's ``summary.json`` once it has finished, or from the running job's progress report.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.core.engines.ml.inference.batch import PREDICTIONS_FILE
from backend.core.features.registry.model_files import describe_model, model_uri_of
from backend.core.features.registry.store import RegistryStore
from backend.core.pipeline.engine.run_store import RunStore, artifact_label
from backend.core.platform.config import settings
from backend.core.tenancy.projects import project_output_path

logger = logging.getLogger(__name__)

BATCH_STEP = "batch_inference"
# A prediction whose top score is below this counts as low confidence on the summary.
LOW_CONFIDENCE_THRESHOLD = 0.6
JOB_SCAN_LIMIT = 1000
MAX_NAME_CHARS = 120
MAX_ERROR_SUMMARY_CHARS = 120
STEP_STATUS = {
    "pending": "pending",
    "running": "running",
    "retrying": "running",
    "completed": "completed",
    "failed": "failed",
    "cancelled": "cancelled",
    "skipped": "cancelled",
}
UNITS = {"image_folder": "images", "image_text": "images", "tabular": "rows", "text": "prompts"}


class BatchJobNotFoundError(LookupError):
    """No batch inference job with that id in the project."""


class BatchJobNameError(ValueError):
    """A job name that is empty or too long."""


class BatchJobActiveError(ValueError):
    """The job is still running or queued: stop it before deleting it."""


def predictions_path(step: dict[str, Any]) -> Path:
    """Where the step writes predictions: its recorded output, its setting, or the handler's default folder."""
    recorded = (step.get("outputs") or {}).get("output_path")
    if recorded:
        return Path(recorded)
    configured = (step.get("settings") or {}).get("output_path")
    if configured:
        return Path(configured).resolve() / PREDICTIONS_FILE
    job_id = str(step.get("job_id"))
    folder = project_output_path(settings.DATA_STORAGE_PATH, "predictions", step.get("project_id"), job_id)
    legacy = Path(settings.DATA_STORAGE_PATH) / "predictions" / job_id  # written before project folders (ISS-0416)
    if not folder.exists() and legacy.exists():
        folder = legacy
    return folder.resolve() / PREDICTIONS_FILE


def _parse(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _status(step: dict[str, Any], live: dict[str, Any] | None) -> str:
    if live is not None and live.get("control") == "paused":
        return "paused"
    status = STEP_STATUS.get(str(step.get("status")), "pending")
    if status in ("pending", "running") and step.get("run_status") == "interrupted":
        return "interrupted"
    return status


def _scan(path: Path) -> dict[str, Any]:
    """Rows written, class counts and low-confidence rows of a predictions file (partial while the job runs)."""
    rows, low = 0, 0
    classes: Counter[str] = Counter()
    if path.is_file():
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                try:
                    row = json.loads(line)
                except ValueError:  # the last line may be half written
                    continue
                rows += 1
                if "label" in row:
                    classes[str(row["label"])] += 1
                    if float(row.get("score") or 0) < LOW_CONFIDENCE_THRESHOLD:
                        low += 1
    return {"rows": rows, "classes": classes, "low_confidence": low}


def _summary_file(path: Path) -> dict[str, Any]:
    try:
        data = json.loads((path.parent / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _prediction(row: dict[str, Any]) -> dict[str, Any]:
    key = row.get("file") if row.get("file") is not None else row.get("row")
    top = row.get("top")
    return {
        "key": str(key),
        "predicted": row.get("label") if "label" in row else row.get("value"),
        "confidence": float(row["score"]) if isinstance(row.get("score"), (int, float)) else None,
        "top_k": [{str(t["label"]): float(t["score"])} for t in top] if isinstance(top, list) else None,
        "completion": row.get("completion") if row.get("completion") is not None else row.get("caption"),
    }


def _read_page(
    path: Path, offset: int, limit: int, max_confidence: float | None
) -> tuple[list[dict[str, Any]], int | None]:
    """Rows from line ``offset`` on; the cursor is the next line to read (None at the end of the file)."""
    items: list[dict[str, Any]] = []
    if not path.is_file():
        return items, None
    line_no = 0
    with path.open(encoding="utf-8") as lines:
        for line_no, line in enumerate(lines):
            if line_no < offset:
                continue
            if len(items) >= limit:
                return items, line_no
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if max_confidence is not None and not (
                isinstance(row.get("score"), (int, float)) and row["score"] < max_confidence
            ):
                continue
            items.append(_prediction(row))
    return items, None


class BatchJobs:
    """The project's batch inference jobs, their live summary and their predictions."""

    def __init__(self, run_store: RunStore, registry: RegistryStore) -> None:
        self.run_store = run_store
        self.registry = registry

    async def _steps(self, project_id: str, job_id: str | None = None) -> list[dict[str, Any]]:
        steps = await self.run_store.steps(
            [BATCH_STEP], project_id, job_id=job_id, limit=JOB_SCAN_LIMIT, include_removed=False
        )
        return [s for s in steps if s.get("job_id")]

    async def _step(self, project_id: str, job_id: str) -> dict[str, Any]:
        steps = await self._steps(project_id, job_id)
        if not steps:
            raise BatchJobNotFoundError(f"Batch inference job {job_id} not found")
        return steps[0]

    async def delete(self, project_id: str, job_id: str, live: dict[str, Any] | None) -> None:
        """Remove a finished job from the list (its run stays in the history, its predictions on disk); idempotent
        for a removed job, refused while the job is queued or running (ISS-0266)."""
        steps = await self.run_store.steps([BATCH_STEP], project_id, job_id=job_id, limit=1)
        if not steps or not steps[0].get("job_id"):
            raise BatchJobNotFoundError(f"Batch inference job {job_id} not found")
        if await self.run_store.is_job_removed(job_id):
            return
        if _status(steps[0], live) in ("pending", "running", "paused"):
            raise BatchJobActiveError("The job is still running; stop its run first, then delete it")
        await self.run_store.mark_job_removed(job_id, project_id, BATCH_STEP)

    async def rename(self, project_id: str, job_id: str, name: str) -> str:
        """Name the job (shown on the Batch screen instead of ``batch-<id>``); returns the stored name."""
        name = " ".join(name.split())
        if not name or len(name) > MAX_NAME_CHARS:
            raise BatchJobNameError(f"A job name is 1-{MAX_NAME_CHARS} characters")
        await self._step(project_id, job_id)
        await self.run_store.set_job_name(job_id, project_id, name)
        return name

    async def _item(self, step: dict[str, Any], live: dict[str, Any] | None, name: str | None) -> dict[str, Any]:
        scan = await asyncio.to_thread(_scan, predictions_path(step))
        error = str(step.get("error") or "").strip().splitlines()
        status = _status(step, live)
        return {
            "job_id": str(step["job_id"]),
            "name": name or f"batch-{str(step['job_id'])[:4]}",
            "dataset_name": artifact_label(str((step.get("settings") or {}).get("dataset_path") or "")),
            "status": status,
            "progress": 100.0 if status == "completed" else float(step.get("progress") or 0),
            "rows_written": scan["rows"],
            "error_summary": error[0][:MAX_ERROR_SUMMARY_CHARS] if error and status == "failed" else None,
            "created_at": step.get("started_at") or step.get("run_started_at"),
        }

    async def item(self, project_id: str, job_id: str, live: dict[str, Any] | None) -> dict[str, Any]:
        """The list entry of one job."""
        step = await self._step(project_id, job_id)
        return await self._item(step, live, (await self.run_store.job_names([job_id])).get(job_id))

    async def list_jobs(
        self, project_id: str, offset: int, limit: int, live: dict[str, dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], int | None]:
        steps = await self._steps(project_id)
        page = steps[offset : offset + limit]
        names = await self.run_store.job_names([str(s["job_id"]) for s in page])
        items = [await self._item(s, live.get(str(s["job_id"])), names.get(str(s["job_id"]))) for s in page]
        more = offset + limit < len(steps)
        return items, (offset + limit if more else None)

    async def summary(self, project_id: str, job_id: str, live: dict[str, Any] | None) -> dict[str, Any]:
        step = await self._step(project_id, job_id)
        path = predictions_path(step)
        scan = await asyncio.to_thread(_scan, path)
        done = await asyncio.to_thread(_summary_file, path)
        model_uri = model_uri_of(step)
        facts = await asyncio.to_thread(describe_model, model_uri) if model_uri else {}
        versions = await self.registry.versions_by_uri(project_id, model_uri) if model_uri else []
        status = _status(step, live)
        dataset = str((step.get("settings") or {}).get("dataset_path") or "")
        processed = scan["rows"]
        progress_metrics = ((live or {}).get("metrics") or {}) if live else {}
        total = done.get("rows_available") or progress_metrics.get("rows_available")
        rate = done.get("rows_per_second")
        started = _parse(step.get("started_at"))
        if rate is None and status == "running" and started and processed:
            seconds = (datetime.now(UTC) - started).total_seconds()
            rate = round(processed / seconds, 2) if seconds > 0 else None
        eta = round((int(total) - processed) / rate, 1) if status == "running" and total and rate else None
        classes = list(facts.get("classes") or [])
        counts = scan["classes"]
        ordered = [c for c in classes if c in counts] + sorted(c for c in counts if c not in classes)
        classifier = bool(counts)
        return {
            "job_id": str(step["job_id"]),
            "name": (await self.run_store.job_names([str(step["job_id"])])).get(str(step["job_id"]))
            or f"batch-{str(step['job_id'])[:4]}",
            "status": status,
            "model_uri": model_uri,
            "model_name": versions[0]["model_name"] if versions else None,
            "model_version": versions[0]["version"] if versions else None,
            "dataset_uri": dataset,
            "dataset_name": artifact_label(dataset) if dataset else "",
            "batch_size": int((step.get("settings") or {}).get("batch_size") or 0),
            "runtime_label": facts.get("optimization"),
            "unit": UNITS.get(str(facts.get("input_kind")), "rows"),
            "processed": processed,
            "total": int(total) if total is not None else None,
            "progress": 100.0 if status == "completed" else float(step.get("progress") or 0),
            "rows_per_second": rate,
            "eta_seconds": eta,
            # An unreadable input fails the job (core/engines/ml/inference/batch.py) rather than being skipped (ISS-0115).
            "failed_inputs": 0,
            "failed_reason": None,
            "class_counts": [{"label": c, "short_label": None, "count": counts[c]} for c in ordered],
            "low_confidence_threshold": LOW_CONFIDENCE_THRESHOLD if classifier else None,
            "low_confidence_rows": scan["low_confidence"],
            "predictions_uri": str(path) if path.is_file() else None,
            "error": step.get("error"),
            "created_at": step.get("started_at") or step.get("run_started_at"),
            "execution_id": step.get("execution_id"),
            "node_id": step.get("node_id"),
        }

    async def predictions(
        self, project_id: str, job_id: str, offset: int, limit: int, max_confidence: float | None
    ) -> tuple[list[dict[str, Any]], int | None]:
        step = await self._step(project_id, job_id)
        return await asyncio.to_thread(_read_page, predictions_path(step), offset, limit, max_confidence)
