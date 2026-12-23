"""Data pipelines of a project: save and load documents, YAML, cached previews, and what a build runs.

Documents are saved pipelines of kind ``data`` (``WorkspaceStore``), so revisions and optimistic concurrency are the
saved-pipeline ones. Saving a new revision drops the cached previews of the old one. A preview runs in a child process
(``preview_worker``) that is killed when it exceeds its time limit, and is cached for ``PREVIEW_TTL_SECONDS``; the same request on the same revision is served from the
cache. A build is a job (``controllers/data_pipeline_controller.py``) on the revision returned by ``build_config``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from backend.core.engines.datasets.pipeline_build_config import DataPipelineBuildConfig
from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.data_pipelines import graph
from backend.core.features.data_pipelines.config import (
    COLUMN_SAMPLE_ROWS,
    PREVIEW_MODEL_TIME_LIMIT_SECONDS,
    PREVIEW_TTL_SECONDS,
)
from backend.core.features.data_pipelines.generator_refs import generator_job_extras, lookup_generators
from backend.core.features.data_pipelines.preview import recorded_files
from backend.core.features.data_pipelines.preview_worker import PREVIEW_SETTINGS, PreviewJob, run_preview
from backend.core.features.data_pipelines.store import PreviewStore
from backend.core.features.workspace.store import DATA, WorkspaceStore

logger = logging.getLogger(__name__)

# Private key of a cached result: the request it answered (left out of the API response).
_REQUEST_KEY = "_request"


class PreviewNotFoundError(LookupError):
    """No such preview (or file of it) for this pipeline, or it expired."""


def _summary(saved: dict[str, Any]) -> dict[str, Any]:
    output = graph.output_node(saved["document"])
    return {
        "id": saved["id"],
        "name": saved["name"],
        "output_dataset_name": str((output or {}).get("settings", {}).get("dataset") or ""),
        "revision": saved["revision"],
        "updated_at": saved["updated_at"],
    }


def _runs_model(document: dict[str, Any]) -> bool:
    """Whether a step of the pipeline runs a model on its rows (its preview gets the longer time limit)."""
    from backend.core.features.data_pipelines.steps import STEPS

    return any((step := STEPS.get(str(node.get("step")))) is not None and step.runs_model for node in document.get("nodes") or [])


def _public(result: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in result.items() if k != _REQUEST_KEY}


class DataPipelineService:
    """The data-pipeline screens' operations, per project."""

    def __init__(
        self, definitions: WorkspaceStore, previews: PreviewStore, datasets: DatasetStore, files_root: Path
    ) -> None:
        self.definitions = definitions
        self.previews = previews
        self.datasets = datasets
        self.files_root = files_root

    # --- documents ---------------------------------------------------------------------------------------------------

    async def list_pipelines(self, project_id: str) -> list[dict[str, Any]]:
        """``DataPipelineSummary`` of each data pipeline of the project, most recently edited first."""
        return [_summary(saved) for saved in await self.definitions.list_definitions(project_id, kind=DATA)]

    async def get(self, project_id: str, pipeline_id: str) -> dict[str, Any]:
        """``DataPipeline``: the document, per-step stats of the cached previews and the latest preview."""
        saved = await self.definitions.get_definition(project_id, pipeline_id, kind=DATA)
        return await self._view(saved)

    async def create(
        self, project_id: str, name: str, document: dict[str, Any], actor: dict[str, Any] | None
    ) -> dict[str, Any]:
        document = self._checked(name, document)
        saved = await self.definitions.create_definition(project_id, name.strip(), document, actor, kind=DATA)
        logger.info("Data pipeline %s (%s) created in project %s", saved["id"], saved["name"], project_id)
        return await self._view(saved)

    async def update(
        self,
        project_id: str,
        pipeline_id: str,
        name: str,
        document: dict[str, Any],
        base_revision: int,
        actor: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Save a new revision (RevisionConflictError on a stale ``base_revision``); old previews are dropped."""
        await self.definitions.get_definition(project_id, pipeline_id, kind=DATA)
        document = self._checked(name, document)
        saved = await self.definitions.update_definition(
            project_id, pipeline_id, name.strip(), document, base_revision, actor, kind=DATA
        )
        await self._drop_files(await self.previews.remove(pipeline_id=pipeline_id))
        return await self._view(saved)

    async def delete(self, project_id: str, pipeline_id: str) -> None:
        """Delete the pipeline and its previews; datasets it built are kept."""
        await self.definitions.delete_definition(project_id, pipeline_id, kind=DATA)
        await self._drop_files(await self.previews.remove(pipeline_id=pipeline_id))
        logger.info("Data pipeline %s deleted from project %s", pipeline_id, project_id)

    async def yaml(self, project_id: str, pipeline_id: str) -> str:
        saved = await self.definitions.get_definition(project_id, pipeline_id, kind=DATA)
        return graph.yaml_text(saved["name"], saved["document"])

    @staticmethod
    def _checked(name: str, document: dict[str, Any]) -> dict[str, Any]:
        if not name.strip():
            raise graph.DocumentError("A data pipeline needs a name")
        graph.check_document(document)
        return graph.with_summaries(document)

    async def _view(self, saved: dict[str, Any]) -> dict[str, Any]:
        live = await self.previews.live(saved["id"], saved["revision"], datetime.now(UTC))
        node_stats: dict[str, Any] = {}
        for preview in reversed(live):  # newest last, so it wins
            node_stats.update(preview["result"].get("node_stats") or {})
        return {
            "id": saved["id"],
            "name": saved["name"],
            "revision": saved["revision"],
            "document": saved["document"],
            "node_stats": node_stats,
            "latest_preview": _public(live[0]["result"]) if live else None,
            "updated_at": saved["updated_at"],
        }

    # --- previews ----------------------------------------------------------------------------------------------------

    async def preview(self, project_id: str, pipeline_id: str, node_id: str, sample_rows: int) -> dict[str, Any]:
        """``DataPreview`` at ``node_id`` on ``sample_rows`` source rows (from the cache when this revision has it)."""
        saved = await self.definitions.get_definition(project_id, pipeline_id, kind=DATA)
        if node_id not in graph.nodes_by_id(saved["document"]):
            raise graph.DocumentError(f"No step {node_id!r} in this pipeline", node_id)
        now = datetime.now(UTC)
        generators = await lookup_generators(self.definitions, self.datasets, project_id, saved["document"])
        # A generator step that follows the latest revision gives other rows once the generator is saved again.
        request = {
            "node_id": node_id,
            "sample_rows": sample_rows,
            **({"generators": {key: g["revision"] for key, g in generators.items()}} if generators else {}),
        }
        for cached in await self.previews.live(pipeline_id, saved["revision"], now):
            if cached["result"].get(_REQUEST_KEY) == request:
                return _public(cached["result"])
        await self._drop_files(await self.previews.remove(expired_before=now))
        preview_id = f"pv_{uuid.uuid4().hex[:12]}"
        files_dir = self.files_root / preview_id
        from backend.core.platform.config import settings

        extras = await generator_job_extras(project_id, generators, f"preview of {saved['name']}")
        if _runs_model(saved["document"]):
            extras["time_limit"] = PREVIEW_MODEL_TIME_LIMIT_SECONDS
        job = PreviewJob(
            document=saved["document"],
            node_id=node_id,
            project_id=project_id,
            sample_rows=sample_rows,
            datasets_root=str(self.datasets.root),
            datasets_max_bytes=self.datasets.max_bytes,
            files_dir=str(files_dir),
            preview_id=preview_id,
            now=now,
            settings={name: getattr(settings, name) for name in PREVIEW_SETTINGS},
            generators=generators,
            **extras,
        )
        try:
            result = await asyncio.to_thread(run_preview, job)
        except BaseException:
            shutil.rmtree(files_dir, ignore_errors=True)
            raise
        if any(d["severity"] == "error" for d in result["diagnostics"]):
            shutil.rmtree(files_dir, ignore_errors=True)  # not cached: fixing the input should not wait for the TTL
            return result
        await self.previews.add(
            {
                "id": preview_id,
                "pipeline_id": pipeline_id,
                "pipeline_revision": saved["revision"],
                "node_id": node_id,
                "sampled_rows": result["sampled_rows"],
                "result": {**result, _REQUEST_KEY: request},
                "files_dir": str(files_dir),
                "created_at": now,
                "expires_at": now + timedelta(seconds=PREVIEW_TTL_SECONDS),
            }
        )
        return result

    async def input_columns(self, project_id: str, document: dict[str, Any], node_id: str) -> dict[str, Any]:
        """``DataInputColumns``: the columns reaching ``node_id`` in ``document`` (the editor's, saved or not), found by
        running its upstream steps on ``COLUMN_SAMPLE_ROWS`` rows in the preview process."""
        from backend.core.platform.config import settings

        graph.check_document(document)
        job = PreviewJob(
            document=document,
            node_id=node_id,
            project_id=project_id,
            sample_rows=COLUMN_SAMPLE_ROWS,
            datasets_root=str(self.datasets.root),
            datasets_max_bytes=self.datasets.max_bytes,
            files_dir="",
            preview_id="columns",
            now=datetime.now(UTC),
            settings={name: getattr(settings, name) for name in PREVIEW_SETTINGS},
            columns_only=True,
            generators=await lookup_generators(self.definitions, self.datasets, project_id, document),
        )
        return await asyncio.to_thread(run_preview, job)

    async def output_columns(self, project_id: str, pipeline_id: str) -> dict[str, Any]:
        """``DataInputColumns`` of the dataset a saved pipeline writes: the columns reaching its 'Write dataset' step."""
        saved = await self.definitions.get_definition(project_id, pipeline_id, kind=DATA)
        output = graph.output_node(saved["document"])
        if output is None:
            return {"columns": [], "message": "This data pipeline has no 'Write dataset' step yet"}
        return await self.input_columns(project_id, saved["document"], str(output["id"]))

    async def preview_file(self, project_id: str, pipeline_id: str, preview_id: str, file_name: str) -> Path:
        """The path of a file the preview recorded; anything else is PreviewNotFoundError."""
        await self.definitions.get_definition(project_id, pipeline_id, kind=DATA)
        record = await self.previews.get(pipeline_id, preview_id)
        if record is None or record["expires_at"] <= datetime.now(UTC):
            raise PreviewNotFoundError(f"No preview {preview_id!r} of this pipeline (previews expire)")
        if file_name not in recorded_files(record["result"]):
            raise PreviewNotFoundError(f"Preview {preview_id} has no file {file_name!r}")
        previews = os.path.realpath(self.files_root)
        folder = os.path.realpath(str(record["files_dir"]))
        target = os.path.realpath(os.path.join(folder, file_name))
        # The name is one the preview recorded, but the path is checked anyway: it must stay in the preview's folder.
        if (
            not folder.startswith(previews + os.sep)
            or not target.startswith(folder + os.sep)
            or not os.path.isfile(target)
        ):
            raise PreviewNotFoundError(f"The file {file_name!r} of preview {preview_id} is gone")
        return Path(target)

    async def _drop_files(self, folders: list[str]) -> None:
        root = self.files_root.resolve()
        for folder in folders:
            path = Path(folder).resolve()
            if path.is_relative_to(root):  # never delete outside the previews folder
                await asyncio.to_thread(shutil.rmtree, path, True)

    # --- builds ------------------------------------------------------------------------------------------------------

    async def build_config(self, project_id: str, pipeline_id: str, revision: int = 0) -> DataPipelineBuildConfig:
        """The build job's config for the saved revision (``revision`` 0 = the latest); DocumentError when it cannot
        be built, DefinitionNotFoundError when there is no such pipeline or revision."""
        if revision:
            saved = await self.definitions.get_revision(project_id, pipeline_id, revision, kind=DATA)
        else:
            saved = await self.definitions.get_definition(project_id, pipeline_id, kind=DATA)
        graph.check_runnable(saved["document"])
        return DataPipelineBuildConfig(
            pipeline_id=pipeline_id,
            pipeline_name=saved["name"],
            revision=saved["revision"],
            project_id=project_id,
            document=saved["document"],
            generators=await lookup_generators(self.definitions, self.datasets, project_id, saved["document"]),
        )
