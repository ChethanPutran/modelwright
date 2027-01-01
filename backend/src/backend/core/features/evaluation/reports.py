"""Evaluation reports: the reports the evaluation stage and plugins' policy evaluations wrote, indexed through the run store (d21 Evaluation).

The evaluation handler writes ``<DATA_STORAGE_PATH>/evaluations/<job id>.json`` and, for classifiers, every wrong
prediction in ``<job id>.mistakes.jsonl`` beside it. A report's id is its evaluation job id; the run store's step rows
say which project and run it belongs to. Nothing here computes metrics: it reads what the stage measured and shapes
it for the screen (tiles, per-class table, confusion matrix, insights, mistakes).
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
from pathlib import Path
from typing import Any

from backend.core.engines.ml.evaluation import policy_report
from backend.core.engines.ml.evaluation.metrics import (
    DEFAULT_DECIMALS,
    HEADLINE_METRICS,
    HIGHER_IS_BETTER,
    METRIC_DECIMALS,
    METRIC_LABELS,
    TILE_METRICS,
)
from backend.core.features.evaluation.text_outputs import text_outputs, text_sample_count
from backend.core.features.registry.store import RegistryStore
from backend.core.pipeline.engine.plugin_stages import PLUGIN_STAGE_NODE_TYPE
from backend.core.pipeline.engine.run_store import RunStore, artifact_label

logger = logging.getLogger(__name__)

EVALUATION_STEP = "model_evaluation"
MISTAKES_SUFFIX = ".mistakes.jsonl"
MISTAKES_PREVIEW = 4
REPORT_SCAN_LIMIT = 1000
THUMBNAIL_MAX_SIDE = 512
PREVIOUS_VERSION = "previous_version"

# Tasks a report names; any other report is a language model's.
TASKS = ("classification", "regression", "text_generation", "ranking", "detection", "segmentation", "image_generation", "benchmark", policy_report.TASK)

LEAKAGE_NOT_RUN = {
    "status": "not_run",
    "method": "the leakage check runs for classifiers of image folders and tables, and for language models; this report has none",
    "duplicates": 0,
}


class ReportNotFoundError(LookupError):
    """No evaluation report with that id in the project (or its file is gone)."""


def mistakes_path(report_path: Path) -> Path:
    return report_path.with_name(report_path.stem + MISTAKES_SUFFIX)


def write_mistakes(report_path: Path, mistakes: list[dict[str, Any]]) -> None:
    """Store a report's wrong predictions, one JSON line each, most confident first."""
    with mistakes_path(report_path).open("w", encoding="utf-8") as out:
        for mistake in mistakes:
            out.write(json.dumps(mistake, ensure_ascii=False) + "\n")


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Could not read evaluation report %s: %s", path, exc)
        return None
    return data if isinstance(data, dict) else None


def _read_mistakes(report_path: Path) -> list[dict[str, Any]]:
    path = mistakes_path(report_path)
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def task_of(report: dict[str, Any]) -> str:
    """The report's ``task`` (graph reports and scored predictions carry one); ``language_model`` otherwise."""
    task = report.get("task")
    return str(task) if task in TASKS else "language_model"


def _label(metric: str) -> str:
    return METRIC_LABELS.get(metric) or policy_report.METRIC_LABELS.get(metric, metric)


def _report_file(step: dict[str, Any]) -> Path | None:
    """Where the step's report is: an evaluation step names it, a plugin's stage gives it as an artifact."""
    key = policy_report.REPORT_KIND if step.get("type") == PLUGIN_STAGE_NODE_TYPE else "report_path"
    path = (step.get("outputs") or {}).get(key)
    return Path(path) if isinstance(path, str) and path else None


def headline(report: dict[str, Any]) -> dict[str, float]:
    metrics = report.get("metrics") or {}
    task = task_of(report)
    names = ("success_rate", "mean_return") if task == policy_report.TASK else HEADLINE_METRICS[task]
    return {name: float(metrics[name]) for name in names if isinstance(metrics.get(name), (int, float))}


def _samples(report: dict[str, Any]) -> tuple[int, str]:
    if task_of(report) == "language_model":
        return text_sample_count(report)
    metrics = report.get("metrics") or {}
    if task_of(report) == policy_report.TASK:
        return int(metrics.get("evaluated_samples") or 0), "episodes"
    # Evaluations from before the evaluator saved the unit: a folder held images.
    unit = report.get("sample_unit") or ("images" if Path(str(report.get("dataset_path") or "")).is_dir() else "rows")
    return int(metrics.get("evaluated_samples") or 0), unit


def _created_at(step: dict[str, Any]) -> str | None:
    return step.get("ended_at") or step.get("started_at") or step.get("run_started_at")


def _insights(report: dict[str, Any]) -> list[str]:
    """The class the model finds hardest and what it takes it for, from the per-class table and the matrix."""
    per_class = report.get("per_class") or {}
    matrix = (report.get("confusion_matrix") or {}).get("matrix") or []
    labels = (report.get("confusion_matrix") or {}).get("labels") or []
    present = [(name, row) for name, row in per_class.items() if row.get("support")]
    if not present or len(matrix) != len(labels):
        return []
    name, row = min(present, key=lambda item: float(item[1].get("recall", 0)))
    if float(row.get("recall", 1)) >= 1 or name not in labels:
        return []
    i = labels.index(name)
    confused = max((j for j in range(len(labels)) if j != i), key=lambda j: matrix[i][j], default=None)
    note = f"Lowest recall: {name} ({float(row['recall']):.2f})"
    if confused is not None and matrix[i][confused]:
        note += f", mostly predicted as {labels[confused]}"
    return [note + "."]


class EvaluationReports:
    """Reads the project's evaluation reports for the Evaluation, Models and Model card screens."""

    def __init__(self, run_store: RunStore, registry: RegistryStore) -> None:
        self.run_store = run_store
        self.registry = registry

    async def _steps(self, project_id: str, job_id: str | None = None) -> list[dict[str, Any]]:
        types = [EVALUATION_STEP, PLUGIN_STAGE_NODE_TYPE]
        steps = await self.run_store.steps(types, project_id, job_id=job_id, limit=REPORT_SCAN_LIMIT)
        return [s for s in steps if s.get("status") == "completed" and _report_file(s)]

    async def _load(self, step: dict[str, Any]) -> dict[str, Any] | None:
        path = _report_file(step)
        report = await asyncio.to_thread(_read_json, path) if path else None
        if report is not None and step.get("type") == PLUGIN_STAGE_NODE_TYPE and task_of(report) != policy_report.TASK:
            return None  # a report of the plugin's own, for its Runs view only
        return report

    async def _summary(self, project_id: str, step: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
        model_uri = str(report.get("model_path") or "")
        versions = await self.registry.versions_by_uri(project_id, model_uri) if model_uri else []
        samples, unit = _samples(report)
        dataset_uri = str(report.get("dataset_path") or "")
        figures = headline(report)
        return {
            "report_id": str(step.get("job_id")),
            "model_uri": model_uri,
            "model_name": versions[0]["model_name"] if versions else None,
            "model_version": versions[0]["version"] if versions else None,
            "dataset_uri": dataset_uri,
            "dataset_name": artifact_label(dataset_uri) if dataset_uri else str(report.get("environment_label") or ""),
            "split": report.get("split") if report.get("split") in ("test", "validation") else "all",
            "samples": samples,
            "sample_unit": unit,
            "task": task_of(report),
            "headline": figures,
            "headline_labels": {name: _label(name) for name in figures},
            "execution_id": step["execution_id"],
            "node_id": step.get("node_id"),
            "run_number": step.get("run_number"),
            "created_at": _created_at(step),
        }

    async def list_reports(self, project_id: str, model_uri: str | None = None) -> list[dict[str, Any]]:
        """Summaries of the project's reports, newest first; ``model_uri`` keeps one model's."""
        found = []
        for step in await self._steps(project_id):
            report = await self._load(step)
            if report is None or (model_uri and report.get("model_path") != model_uri):
                continue
            found.append(await self._summary(project_id, step, report))
        found.sort(key=lambda r: r["created_at"] or "", reverse=True)
        return found

    async def latest_for_model(self, project_id: str, model_uri: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
        """(summary, report JSON) of the newest report on ``model_uri``, or None."""
        best: tuple[dict[str, Any], dict[str, Any]] | None = None
        for step in await self._steps(project_id):
            report = await self._load(step)
            if report is None or report.get("model_path") != model_uri:
                continue
            summary = await self._summary(project_id, step, report)
            if best is None or (summary["created_at"] or "") > (best[0]["created_at"] or ""):
                best = (summary, report)
        return best

    async def _find(self, project_id: str, report_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        steps = await self._steps(project_id, job_id=report_id)
        report = await self._load(steps[0]) if steps else None
        if report is None:
            raise ReportNotFoundError(f"Evaluation report {report_id} not found")
        return steps[0], report

    async def _baseline(
        self, project_id: str, summary: dict[str, Any], compare_to: str
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        if compare_to != PREVIOUS_VERSION:
            step, report = await self._find(project_id, compare_to)
            return await self._summary(project_id, step, report), report
        if summary["task"] == policy_report.TASK:  # the policy evaluated before it in the same environment
            for other in await self.list_reports(project_id):
                same = other["task"] == policy_report.TASK and other["dataset_name"] == summary["dataset_name"]
                if same and (other["created_at"] or "") < (summary["created_at"] or ""):
                    step, report = await self._find(project_id, other["report_id"])
                    return other, report
            return None
        name, version = summary["model_name"], summary["model_version"]
        if name is None or version is None:
            return None
        model = await self.registry.get_model(project_id, name)
        older = [v for v in model["versions"] if v["version"] < version]
        for previous in older:  # newest first: the nearest older version with a report
            found = await self.latest_for_model(project_id, previous["model_uri"])
            if found is not None:
                return found
        return None

    async def get(self, project_id: str, report_id: str, compare_to: str | None = None) -> dict[str, Any]:
        """The full report; with ``compare_to`` (a report id or 'previous_version') tiles carry deltas."""
        step, report = await self._find(project_id, report_id)
        summary = await self._summary(project_id, step, report)
        baseline = await self._baseline(project_id, summary, compare_to) if compare_to else None
        base_metrics = (baseline[1].get("metrics") or {}) if baseline else {}
        metrics = report.get("metrics") or {}
        tiles = []
        policy = summary["task"] == policy_report.TASK
        for key in policy_report.METRIC_LABELS if policy else TILE_METRICS[summary["task"]]:
            value = metrics.get(key)
            if not isinstance(value, (int, float)):
                continue
            base = base_metrics.get(key)
            tiles.append(
                {
                    "key": key,
                    "label": _label(key),
                    "value": float(value),
                    "delta": round(float(value) - float(base), 6) if isinstance(base, (int, float)) else None,
                    "higher_is_better": key in HIGHER_IS_BETTER | policy_report.HIGHER_IS_BETTER,
                    "decimals": (METRIC_DECIMALS | policy_report.METRIC_DECIMALS).get(key, DEFAULT_DECIMALS),
                }
            )
        per_class = [
            {
                "name": name,
                "support": int(row.get("support", 0)),
                "precision": float(row.get("precision", 0)),
                "recall": float(row.get("recall", 0)),
                "f1": float(row.get("f1", 0)),
            }
            for name, row in (report.get("per_class") or {}).items()
        ]
        matrix = report.get("confusion_matrix")
        path = _report_file(step)
        mistakes = await asyncio.to_thread(_read_mistakes, path) if path else []
        return {
            "summary": summary,
            "baseline": baseline[0] if baseline else None,
            "tiles": tiles,
            "per_class": per_class,
            "insights": _insights(report),
            "confusion_matrix": {"labels": matrix["labels"], "matrix": matrix["matrix"]} if matrix else None,
            "text_outputs": text_outputs(report) if summary["task"] == "language_model" else [],
            "slices": report.get("slices") or [],
            "mistakes_preview": [self._mistake(report_id, m) for m in mistakes[:MISTAKES_PREVIEW]],
            "mistakes_total": int(report.get("mistakes_total", len(mistakes))),
            "leakage_check": report.get("leakage_check") or LEAKAGE_NOT_RUN,
            "report_uri": str(path or ""),
        }

    @staticmethod
    def _mistake(report_id: str, mistake: dict[str, Any]) -> dict[str, Any]:
        image = f"/api/v1/evaluation/reports/{report_id}/samples/{mistake['sample_id']}/image"
        return {
            "sample_id": str(mistake["sample_id"]),
            "file": mistake.get("file"),
            "true_class": str(mistake["true_class"]),
            "predicted_class": str(mistake["predicted_class"]),
            "confidence": float(mistake["confidence"]),
            "image_url": image if mistake.get("file") else None,
        }

    async def mistakes(
        self,
        project_id: str,
        report_id: str,
        offset: int,
        limit: int,
        true_class: str | None = None,
        predicted_class: str | None = None,
    ) -> tuple[list[dict[str, Any]], int | None]:
        """One page of wrong predictions (most confident first) and the next offset, None on the last page."""
        step, _ = await self._find(project_id, report_id)
        path = _report_file(step)
        rows = await asyncio.to_thread(_read_mistakes, path) if path else []
        rows = [
            m
            for m in rows
            if (true_class is None or m["true_class"] == true_class)
            and (predicted_class is None or m["predicted_class"] == predicted_class)
        ]
        page = rows[offset : offset + limit]
        more = offset + limit < len(rows)
        return [self._mistake(report_id, m) for m in page], (offset + limit if more else None)

    async def sample_image(self, project_id: str, report_id: str, sample_id: str, size: int) -> bytes:
        """A JPEG thumbnail of a listed mistake's image; only files inside the report's dataset folder."""
        step, report = await self._find(project_id, report_id)
        path = _report_file(step)
        rows = await asyncio.to_thread(_read_mistakes, path) if path else []
        mistake = next((m for m in rows if str(m["sample_id"]) == sample_id and m.get("file")), None)
        if mistake is None:
            raise ReportNotFoundError(f"Report {report_id} lists no image for sample {sample_id}")
        return await asyncio.to_thread(
            _thumbnail, project_id, str(report.get("dataset_path") or ""), str(mistake["file"]), size
        )


def _thumbnail(project_id: str, dataset_path: str, file: str, size: int) -> bytes:
    from PIL import Image, UnidentifiedImageError

    from backend.core.pipeline.engine.artifact_resolver import (
        ArtifactResolutionError,
        check_input_path,
        check_input_project,
    )

    try:
        check_input_path(dataset_path, "dataset_path")
        check_input_project(dataset_path, "dataset_path", project_id)
    except ArtifactResolutionError as exc:
        raise ReportNotFoundError(str(exc)) from exc
    root = os.path.realpath(dataset_path)
    target = os.path.realpath(os.path.join(root, file))
    if not target.startswith(root + os.sep) or not os.path.isfile(target):
        raise ReportNotFoundError(f"{file} is not an image of the evaluated dataset")
    side = max(16, min(size, THUMBNAIL_MAX_SIDE))
    try:
        with Image.open(target) as img:
            img.thumbnail((side, side))
            out = io.BytesIO()
            img.convert("RGB").save(out, format="JPEG", quality=85)
    except (OSError, UnidentifiedImageError) as exc:
        raise ReportNotFoundError(f"{file} cannot be read as an image: {exc}") from exc
    return out.getvalue()
