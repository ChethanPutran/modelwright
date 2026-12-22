"""Look up the data generators a data-pipeline document names (its generator steps, D25) before the graph runs.

Steps run in a thread or a child process and read no store, so the service fetches each named generator (the pinned
revision, or the latest for revision 0) and the newest dataset it wrote, and hands them to the run in
``RunContext.generators``. A generator that does not exist is left out; its step then says so.
"""

from __future__ import annotations

import asyncio
from typing import Any

from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.data_pipelines.steps.generator import generator_key, referenced_generators
from backend.core.features.workspace.store import GENERATOR, DefinitionNotFoundError, WorkspaceStore


def latest_dataset_id(datasets: DatasetStore, project_id: str, generator_id: str) -> str | None:
    """The newest dataset a run of the generator wrote (its builds record the generator as ``produced_by``)."""
    for meta in datasets.list(project_id):  # newest first
        if (meta.get("produced_by") or {}).get("pipeline_id") == generator_id:
            return str(meta["id"])
    return None


async def lookup_generators(
    definitions: WorkspaceStore,
    datasets: DatasetStore,
    project_id: str,
    document: dict[str, Any],
    overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """``{generator_key: {name, revision, document, latest_dataset_id}}`` for the generator steps of ``document``;
    ``overrides`` replaces entries (a generator's preview of its unsaved document)."""
    found: dict[str, dict[str, Any]] = dict(overrides or {})
    for generator_id, revision in referenced_generators(document):
        key = generator_key(generator_id, revision)
        if key in found:
            continue
        try:
            if revision:
                saved = await definitions.get_revision(project_id, generator_id, revision, kind=GENERATOR)
            else:
                saved = await definitions.get_definition(project_id, generator_id, kind=GENERATOR)
        except DefinitionNotFoundError:
            continue
        found[key] = {
            "name": saved["name"],
            "revision": saved["revision"],
            "document": saved["document"],
            "latest_dataset_id": await asyncio.to_thread(latest_dataset_id, datasets, project_id, generator_id),
        }
    return found
