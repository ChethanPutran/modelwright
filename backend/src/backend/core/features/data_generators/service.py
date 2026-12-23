"""Data generators of a project (D25): saved documents with revisions, previews, runs and their reports.

A generator is a saved definition of kind ``generator`` in the ``WorkspaceStore`` (revisions and optimistic concurrency
as for pipelines). Previews and runs reuse the data-pipeline machinery on a two-step document, a ``generator`` source
step and a ``write_dataset`` step: a preview runs in the preview process with its time limit and is kept in the
``data_previews`` cache; a run is a data-pipeline build job whose ``pipeline_id`` is the generator's id, so its
dataset records the generator as ``produced_by`` and the run history filters on it.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from backend.core.engines.data_generation import (
    DEFAULT_PREVIEW_ROWS,
    MAX_PREVIEW_ROWS,
    MAX_ROWS_PER_RUN,
    GeneratorError,
    parse,
)
from backend.core.engines.data_generation.config import MAX_EXCLUSIONS
from backend.core.engines.data_generation.keys import row_key
from backend.core.engines.data_generation.utility import MAX_UTILITY_ROWS, Task, evaluate_utility
from backend.core.engines.datasets.pipeline_build_config import DataPipelineBuildConfig
from backend.core.engines.datasets.store import DatasetError, DatasetStore, safe_filename
from backend.core.features.data_pipelines.config import PREVIEW_TTL_SECONDS
from backend.core.features.data_pipelines.generator_refs import generator_job_extras, latest_dataset_id
from backend.core.features.data_pipelines.preview import recorded_files
from backend.core.features.data_pipelines.preview_worker import PREVIEW_SETTINGS, PreviewJob, run_preview
from backend.core.features.data_pipelines.steps.generator import STEP_ID, generator_key, referenced_generators
from backend.core.features.data_pipelines.store import PreviewStore
from backend.core.features.data_pipelines.writer import MANIFEST
from backend.core.features.workspace.store import DATA, GENERATOR, WorkspaceStore
from backend.core.tenancy.projects import project_of

logger = logging.getLogger(__name__)

GENERATE_NODE = "generate"
WRITE_NODE = "write"
NAME_MAX = 120
MAX_SAMPLE_ROWS = 100
TABLE_FILES = ("data.csv", "data.jsonl", "data.parquet", "data.tsv")  # image folders are not spot-checked (D25 §8.12)
TABLE_SUFFIXES = {".csv", ".jsonl", ".parquet", ".tsv"}


class GeneratorNotFoundError(LookupError):
    """No such preview, preview file, run or report of this generator."""


def run_document(
    generator_id: str,
    revision: int,
    title: str,
    rows: int,
    dataset_name: str,
    output_format: str,
    max_cost: float | None = None,
) -> dict[str, Any]:
    """The data-pipeline document of one run (or, without the write step's use, one preview) of a generator."""
    return {
        "nodes": [
            {
                "id": GENERATE_NODE,
                "step": STEP_ID,
                "title": title,
                "settings": {
                    "generator_id": generator_id,
                    "revision": revision,
                    "mode": "generate",
                    "rows": rows,
                    **({"max_cost": max_cost} if max_cost else {}),
                },
                "position": {"x": 0, "y": 0},
            },
            {
                "id": WRITE_NODE,
                "step": "write_dataset",
                "title": "Write dataset",
                "settings": {"dataset": dataset_name, "format": output_format},
                "position": {"x": 240, "y": 0},
            },
        ],
        "edges": [{"source": GENERATE_NODE, "target": WRITE_NODE}],
    }


def _checked(name: str, document: dict[str, Any]) -> dict[str, Any]:
    """The document as stored (defaults filled in); GeneratorError naming the field when it is wrong."""
    if not name.strip():
        raise GeneratorError("A data generator needs a name", "name")
    if len(name.strip()) > NAME_MAX:
        raise GeneratorError(f"A name has at most {NAME_MAX} characters", "name")
    parsed = parse(document)
    stored = parsed.document.model_dump(mode="json")
    stored["settings"] = parsed.settings.model_dump(mode="json")
    stored["verifiers"] = [
        {"id": verifier.id, "settings": settings.model_dump(mode="json")} for verifier, settings in parsed.verifiers
    ]
    return stored


def _step(execution: dict[str, Any]) -> dict[str, Any]:
    steps = execution.get("steps") or []
    return steps[0] if steps and isinstance(steps[0], dict) else {}


def run_entry(execution: dict[str, Any]) -> dict[str, Any]:
    """``GeneratorRun`` of a run-history entry whose pipeline is the generator."""
    step = _step(execution)
    settings = step.get("settings") or {}
    document = settings.get("document") or {}
    node: dict[str, Any] = next((n for n in document.get("nodes") or [] if n.get("id") == GENERATE_NODE), {})
    results = settings.get("results") or {}
    return {
        "execution_id": str(execution.get("execution_id")),
        "run_number": execution.get("run_number"),
        "revision": int(settings.get("revision") or 0) or None,
        "status": str(execution.get("status") or step.get("status") or "unknown"),
        "progress": step.get("progress"),
        "message": step.get("message"),
        "error": step.get("error") or execution.get("error"),
        "rows_requested": (node.get("settings") or {}).get("rows"),
        "rows_kept": results.get("rows"),
        "dataset_id": results.get("dataset_id"),
        "dataset_name": results.get("dataset_name"),
        "dataset_version": results.get("dataset_version"),
        "started_at": execution.get("started_at"),
        "ended_at": execution.get("ended_at"),
        "cost": results.get("cost"),
    }


def load_frame(path: Path, max_rows: int) -> Any:
    """The table of a dataset (its folder or table file) as a pandas frame of at most ``max_rows`` rows (a seeded sample
    when it has more). GeneratorError when the dataset has no table."""
    from backend.core.engines.ml.modalities.tabular.data import read_table

    folder = path if path.is_dir() else path.parent
    file = path if path.is_file() else next((folder / n for n in TABLE_FILES if (folder / n).is_file()), None)
    if file is None and path.is_dir():  # an uploaded dataset: its first table file
        file = next((f for f in sorted(path.iterdir()) if f.suffix.lower() in TABLE_SUFFIXES and f.is_file()), None)
    if file is None:
        raise GeneratorError(
            "This dataset has no table (spot checks and utility work on tables, not image folders)", "dataset_id"
        )
    try:
        frame = read_table(file)
    except (OSError, ValueError) as exc:
        raise GeneratorError(f"{file.name} cannot be read as a table: {exc}", "dataset_id") from exc
    return frame.sample(n=max_rows, random_state=0) if len(frame) > max_rows else frame


def _json_value(value: Any) -> Any:
    """A table cell as JSON: numpy scalars as Python numbers, NaN as null."""
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and value != value:  # NaN
        return None
    return value


class DataGeneratorService:
    """The Generators screen's operations, per project."""

    def __init__(
        self,
        definitions: WorkspaceStore,
        previews: PreviewStore,
        datasets: DatasetStore,
        files_root: Path,
        reports_root: Path | None = None,
    ) -> None:
        self.definitions = definitions
        self.previews = previews
        self.datasets = datasets
        self.files_root = files_root
        # Utility results, one JSON per run: <reports_root>/<project>/<generator>/<execution>.json
        self.reports_root = reports_root if reports_root is not None else files_root.parent / "generator_reports"

    # --- documents ---------------------------------------------------------------------------------------------------

    async def list_generators(
        self, project_id: str, executions: list[dict[str, Any]], modality: str | None = None
    ) -> list[dict[str, Any]]:
        """``DataGeneratorSummary`` of each generator, most recently edited first, with its latest run."""
        out = []
        for saved in await self.definitions.list_definitions(project_id, kind=GENERATOR):
            document = saved["document"] or {}
            if modality and document.get("modality") != modality:
                continue
            runs = [e for e in executions if e.get("pipeline_id") == saved["id"]]
            out.append(
                {
                    "id": saved["id"],
                    "name": saved["name"],
                    "modality": document.get("modality"),
                    "kind": document.get("kind"),
                    "revision": saved["revision"],
                    "updated_at": saved["updated_at"],
                    "updated_by": saved.get("updated_by"),
                    "last_run": run_entry(runs[0]) if runs else None,
                }
            )
        return out

    async def get(self, project_id: str, generator_id: str) -> dict[str, Any]:
        """``DataGenerator``: the document and the data pipelines that use it."""
        saved = await self.definitions.get_definition(project_id, generator_id, kind=GENERATOR)
        return await self._view(project_id, saved)

    async def create(
        self, project_id: str, name: str, document: dict[str, Any], actor: dict[str, Any] | None
    ) -> dict[str, Any]:
        stored = _checked(name, document)
        saved = await self.definitions.create_definition(project_id, name.strip(), stored, actor, kind=GENERATOR)
        logger.info("Data generator %s (%s) created in project %s", saved["id"], stored["kind"], project_id)
        return await self._view(project_id, saved)

    async def update(
        self,
        project_id: str,
        generator_id: str,
        name: str,
        document: dict[str, Any],
        base_revision: int,
        actor: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Save a new revision (RevisionConflictError on a stale ``base_revision``); its previews are dropped."""
        await self.definitions.get_definition(project_id, generator_id, kind=GENERATOR)
        stored = _checked(name, document)
        saved = await self.definitions.update_definition(
            project_id, generator_id, name.strip(), stored, base_revision, actor, kind=GENERATOR
        )
        await self._drop_files(await self.previews.remove(pipeline_id=generator_id))
        return await self._view(project_id, saved)

    async def delete(self, project_id: str, generator_id: str) -> None:
        """Delete the generator and its previews; datasets it wrote are kept."""
        await self.definitions.delete_definition(project_id, generator_id, kind=GENERATOR)
        await self._drop_files(await self.previews.remove(pipeline_id=generator_id))
        logger.info("Data generator %s deleted from project %s", generator_id, project_id)

    async def revisions(self, project_id: str, generator_id: str) -> list[dict[str, Any]]:
        return await self.definitions.list_revisions(project_id, generator_id, kind=GENERATOR)

    async def used_by(self, project_id: str, generator_id: str) -> list[dict[str, Any]]:
        """The data pipelines with a generator step on this generator (and the revision each pins; 0 = latest)."""
        users = []
        for saved in await self.definitions.list_definitions(project_id, kind=DATA):
            pinned = [rev for gid, rev in referenced_generators(saved["document"] or {}) if gid == generator_id]
            if pinned:
                users.append({"kind": "data_pipeline", "id": saved["id"], "name": saved["name"], "revision": pinned[0]})
        return users

    async def _view(self, project_id: str, saved: dict[str, Any]) -> dict[str, Any]:
        latest = await asyncio.to_thread(latest_dataset_id, self.datasets, project_id, saved["id"])
        return {
            "id": saved["id"],
            "name": saved["name"],
            "revision": saved["revision"],
            "document": saved["document"],
            "created_at": saved["created_at"],
            "updated_at": saved["updated_at"],
            "updated_by": saved.get("updated_by"),
            "used_by": await self.used_by(project_id, saved["id"]),
            "latest_dataset_id": latest,
        }

    # --- previews ----------------------------------------------------------------------------------------------------

    async def preview(
        self, project_id: str, generator_id: str, document: dict[str, Any] | None, rows: int = DEFAULT_PREVIEW_ROWS
    ) -> dict[str, Any]:
        """``GeneratorPreview`` of ``rows`` rows of ``document`` (the editor's, saved or not; None = the saved one)."""
        if not 1 <= rows <= MAX_PREVIEW_ROWS:
            raise GeneratorError(f"A preview has 1 to {MAX_PREVIEW_ROWS} rows", "rows")
        saved = await self.definitions.get_definition(project_id, generator_id, kind=GENERATOR)
        stored = _checked(saved["name"], document if document is not None else saved["document"])
        now = datetime.now(UTC)
        await self._drop_files(await self.previews.remove(expired_before=now))
        preview_id = f"pv_{uuid.uuid4().hex[:12]}"
        files_dir = self.files_root / preview_id
        from backend.core.platform.config import settings

        entry = {"name": saved["name"], "revision": saved["revision"], "document": stored, "latest_dataset_id": None}
        job = PreviewJob(
            document=run_document(generator_id, 0, saved["name"], rows, saved["name"], stored["output"]["format"]),
            node_id=GENERATE_NODE,
            project_id=project_id,
            sample_rows=rows,
            datasets_root=str(self.datasets.root),
            datasets_max_bytes=self.datasets.max_bytes,
            files_dir=str(files_dir),
            preview_id=preview_id,
            now=now,
            settings={name: getattr(settings, name) for name in PREVIEW_SETTINGS},
            generators={generator_key(generator_id, 0): entry},
            **await generator_job_extras(
                project_id, {generator_key(generator_id, 0): entry}, f"preview of generator {saved['name']}"
            ),
        )
        try:
            result = await asyncio.to_thread(run_preview, job)
        except BaseException:
            shutil.rmtree(files_dir, ignore_errors=True)
            raise
        if any(d["severity"] == "error" for d in result["diagnostics"]):
            shutil.rmtree(files_dir, ignore_errors=True)  # not kept: nothing to show but the error
            return {**result, "funnel": None, "verifier_metrics": {}, "generation": None, "saved": document is None}
        metrics = (result.get("node_stats", {}).get(GENERATE_NODE) or {}).get("metrics") or {}
        result = {
            **result,
            "funnel": metrics.get("funnel"),
            "verifier_metrics": metrics.get("verifiers") or {},
            "generation": metrics.get("generation"),
            "saved": document is None or stored == saved["document"],
        }
        await self.previews.add(
            {
                "id": preview_id,
                "pipeline_id": generator_id,
                "pipeline_revision": saved["revision"],
                "node_id": GENERATE_NODE,
                "sampled_rows": result["sampled_rows"],
                "result": result,
                "files_dir": str(files_dir),
                "created_at": now,
                "expires_at": now + timedelta(seconds=PREVIEW_TTL_SECONDS),
            }
        )
        return result

    async def preview_file(self, project_id: str, generator_id: str, preview_id: str, file_name: str) -> Path:
        """The path of a file the preview recorded; anything else is GeneratorNotFoundError."""
        await self.definitions.get_definition(project_id, generator_id, kind=GENERATOR)
        record = await self.previews.get(generator_id, preview_id)
        if record is None or record["expires_at"] <= datetime.now(UTC):
            raise GeneratorNotFoundError(f"No preview {preview_id!r} of this generator (previews expire)")
        if file_name not in recorded_files(record["result"]):
            raise GeneratorNotFoundError(f"Preview {preview_id} has no file {file_name!r}")
        previews = os.path.realpath(self.files_root)
        folder = os.path.realpath(str(record["files_dir"]))
        target = os.path.realpath(os.path.join(folder, file_name))
        if (
            not folder.startswith(previews + os.sep)
            or not target.startswith(folder + os.sep)
            or not os.path.isfile(target)
        ):
            raise GeneratorNotFoundError(f"The file {file_name!r} of preview {preview_id} is gone")
        return Path(target)

    async def _drop_files(self, folders: list[str]) -> None:
        root = self.files_root.resolve()
        for folder in folders:
            path = Path(folder).resolve()
            if path.is_relative_to(root):  # never delete outside the previews folder
                await asyncio.to_thread(shutil.rmtree, path, True)

    # --- runs --------------------------------------------------------------------------------------------------------

    async def run_config(
        self,
        project_id: str,
        generator_id: str,
        rows: int | None,
        dataset_name: str | None,
        revision: int = 0,
        cost_cap: float | None = None,
    ) -> DataPipelineBuildConfig:
        """The build job of one run: ``rows`` rows of the saved ``revision`` (0 = the latest) into ``dataset_name``;
        ``cost_cap`` caps what a kind that calls a model may spend in this run."""
        if revision:
            saved = await self.definitions.get_revision(project_id, generator_id, revision, kind=GENERATOR)
        else:
            saved = await self.definitions.get_definition(project_id, generator_id, kind=GENERATOR)
        stored = _checked(saved["name"], saved["document"])
        count = rows or stored["output"]["default_rows"]
        if not 1 <= count <= MAX_ROWS_PER_RUN:
            raise GeneratorError(f"Rows must be between 1 and {MAX_ROWS_PER_RUN:,}", "rows")
        name = (dataset_name or stored["output"]["dataset_name"] or saved["name"]).strip()[:NAME_MAX]
        entry = {"name": saved["name"], "revision": saved["revision"], "document": stored, "latest_dataset_id": None}
        return DataPipelineBuildConfig(
            pipeline_id=generator_id,
            pipeline_name=saved["name"],
            producer_kind="data_generator",
            revision=saved["revision"],
            project_id=project_id,
            document=run_document(
                generator_id, saved["revision"], saved["name"], count, name, stored["output"]["format"], cost_cap
            ),
            generators={generator_key(generator_id, saved["revision"]): entry},
        )

    async def estimate(self, project_id: str, generator_id: str, rows: int | None) -> dict[str, Any]:
        """``GeneratorEstimate`` of a run of the saved generator: requests, tokens and the most it can cost.
        GeneratorError when its kind calls no model."""
        saved = await self.definitions.get_definition(project_id, generator_id, kind=GENERATOR)
        parsed = parse(saved["document"])
        if parsed.kind.estimate is None:
            raise GeneratorError(f"{parsed.kind.name} calls no model, so a run costs nothing", "kind")
        count = rows or parsed.document.output.default_rows
        if not 1 <= count <= MAX_ROWS_PER_RUN:
            raise GeneratorError(f"Rows must be between 1 and {MAX_ROWS_PER_RUN:,}", "rows")
        return {"rows": count, **parsed.kind.estimate(parsed.settings, count)}

    async def runs(self, project_id: str, generator_id: str, executions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """``GeneratorRun`` of each run of the generator in ``executions`` (the project's run history), newest first."""
        await self.definitions.get_definition(project_id, generator_id, kind=GENERATOR)
        return [run_entry(e) for e in executions if e.get("pipeline_id") == generator_id]

    async def _run_dataset(
        self, project_id: str, generator_id: str, execution_id: str, executions: list[dict[str, Any]]
    ) -> tuple[dict[str, Any], Path]:
        """The run (``GeneratorRun``) and the path of the dataset it wrote; GeneratorNotFoundError otherwise."""
        run = next(
            (r for r in await self.runs(project_id, generator_id, executions) if r["execution_id"] == execution_id),
            None,
        )
        if run is None:
            raise GeneratorNotFoundError(f"No run {execution_id!r} of this generator")
        if not run["dataset_id"]:
            raise GeneratorNotFoundError("This run wrote no dataset (it is running, stopped or failed)")
        try:
            meta = await asyncio.to_thread(self.datasets.get, run["dataset_id"])
        except (DatasetError, OSError, ValueError) as exc:
            raise GeneratorNotFoundError("The dataset of this run was deleted") from exc
        return run, Path(meta["path"])

    def _utility_path(self, project_id: str, generator_id: str, execution_id: str) -> Path:
        """Where the utility result of a run is kept; GeneratorNotFoundError if the ids would leave the reports folder
        (they are made safe first, and the resolved path is checked again at the sink)."""
        root = os.path.realpath(self.reports_root)
        parts = (safe_filename(project_id), safe_filename(generator_id), f"{safe_filename(execution_id)}.json")
        target = os.path.realpath(os.path.join(root, *parts))
        if not target.startswith(root + os.sep):
            raise GeneratorNotFoundError("No such run")
        return Path(target)

    async def report(
        self, project_id: str, generator_id: str, execution_id: str, executions: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """``GenerationReport`` of a finished run: what the dataset's manifest recorded of the generator step, the
        utility evaluation when one was run and the generator's exclusion count."""
        run, content = await self._run_dataset(project_id, generator_id, execution_id, executions)
        manifest_path = (content if content.is_dir() else content.parent) / MANIFEST
        try:
            manifest = json.loads(await asyncio.to_thread(manifest_path.read_text, encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise GeneratorNotFoundError("The dataset of this run has no manifest") from exc
        stats = (manifest.get("node_stats") or {}).get(GENERATE_NODE) or {}
        metrics = stats.get("metrics") or {}
        utility = None
        utility_path = self._utility_path(project_id, generator_id, execution_id)
        if utility_path.is_file():
            try:
                utility = json.loads(await asyncio.to_thread(utility_path.read_text, encoding="utf-8"))
            except (OSError, ValueError):
                logger.warning("Unreadable utility result %s; ignored", utility_path)
        saved = await self.definitions.get_definition(project_id, generator_id, kind=GENERATOR)
        return {
            **run,
            "kind": metrics.get("kind"),
            "seed": metrics.get("seed"),
            "funnel": metrics.get("funnel"),
            "verifier_metrics": metrics.get("verifiers") or {},
            "generation": metrics.get("generation"),
            "splits": manifest.get("splits") or {},
            "schema": manifest.get("schema") or [],
            "utility": utility,
            "exclusions": len((saved["document"] or {}).get("exclusions") or []),
        }

    # --- spot checks, exclusions and utility (D25 §8.12) -------------------------------------------------------------

    async def sample(
        self,
        project_id: str,
        generator_id: str,
        execution_id: str,
        executions: list[dict[str, Any]],
        rows: int,
        seed: int,
    ) -> dict[str, Any]:
        """``SpotCheckSample``: a seeded random sample of the run's rows with each row's key and whether the generator
        already excludes it."""
        if not 1 <= rows <= MAX_SAMPLE_ROWS:
            raise GeneratorError(f"A sample has 1 to {MAX_SAMPLE_ROWS} rows", "rows")
        _, content = await self._run_dataset(project_id, generator_id, execution_id, executions)
        saved = await self.definitions.get_definition(project_id, generator_id, kind=GENERATOR)
        document = saved["document"] or {}
        mark = ((document.get("output") or {}).get("mark_column")) or ""
        excluded = set(document.get("exclusions") or [])
        frame = await asyncio.to_thread(load_frame, content, MAX_ROWS_PER_RUN)
        picked = frame.sample(n=min(rows, len(frame)), random_state=seed) if len(frame) else frame
        out = []
        for _, record in picked.iterrows():
            fields = {str(k): _json_value(v) for k, v in record.items()}
            key = row_key(fields, skip=[mark] if mark else [])
            out.append({"key": key, "excluded": key in excluded, "fields": fields})
        return {"rows": out, "total": len(frame), "columns": [str(c) for c in frame.columns], "seed": seed}

    async def exclude(
        self,
        project_id: str,
        generator_id: str,
        keys: list[str],
        base_revision: int,
        remove: bool,
        actor: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Add ``keys`` to the generator's exclusion list (or remove them, or with no keys and ``remove`` clear it) as a
        new revision; RevisionConflictError when ``base_revision`` is stale."""
        saved = await self.definitions.get_definition(project_id, generator_id, kind=GENERATOR)
        document = dict(saved["document"] or {})
        current: list[str] = list(document.get("exclusions") or [])
        if remove:
            updated = [k for k in current if k not in set(keys)] if keys else []
        else:
            updated = current + [k for k in dict.fromkeys(keys) if k not in set(current)]
        if len(updated) > MAX_EXCLUSIONS:
            raise GeneratorError(f"A generator excludes at most {MAX_EXCLUSIONS:,} rows", "keys")
        document["exclusions"] = updated
        return await self.update(project_id, generator_id, saved["name"], document, base_revision, actor)

    async def utility(
        self,
        project_id: str,
        generator_id: str,
        execution_id: str,
        executions: list[dict[str, Any]],
        dataset_id: str,
        target: str,
        task: Task,
        test_share: float,
    ) -> dict[str, Any]:
        """``UtilityResult``: models trained on the run's rows, on the real dataset's rows and on both, scored on held-out
        real rows; saved so the run's report shows it."""
        run, content = await self._run_dataset(project_id, generator_id, execution_id, executions)
        try:
            meta = await asyncio.to_thread(self.datasets.get, dataset_id)
        except (DatasetError, OSError, ValueError) as exc:
            raise GeneratorError(f"No dataset {dataset_id!r} in this project", "dataset_id") from exc
        if project_of(meta) != project_id:
            raise GeneratorError(f"No dataset {dataset_id!r} in this project", "dataset_id")
        if dataset_id == run["dataset_id"]:
            raise GeneratorError("Choose a real dataset, not the one this run wrote", "dataset_id")
        saved = await self.definitions.get_definition(project_id, generator_id, kind=GENERATOR)
        mark = (((saved["document"] or {}).get("output") or {}).get("mark_column")) or ""
        synthetic = await asyncio.to_thread(load_frame, content, MAX_UTILITY_ROWS)
        real = await asyncio.to_thread(load_frame, Path(meta["path"]), MAX_UTILITY_ROWS * 2)
        skip = ["split", "image", "audio", "file", *([mark] if mark else [])]
        result = await asyncio.to_thread(evaluate_utility, synthetic, real, target, task, test_share, 0, skip)
        result |= {
            "dataset_id": dataset_id,
            "dataset_name": meta.get("name"),
            "evaluated_at": datetime.now(UTC).isoformat(),
        }
        path = self._utility_path(project_id, generator_id, execution_id)
        await asyncio.to_thread(_write_json, path, result)
        logger.info("Utility of run %s of generator %s evaluated against %s", execution_id, generator_id, dataset_id)
        return result


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)
