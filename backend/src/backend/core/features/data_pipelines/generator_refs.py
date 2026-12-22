"""Look up the data generators a data-pipeline document names (its generator steps, D25) before the graph runs.

Steps run in a thread or a child process and read no store, so the service fetches each named generator (the pinned
revision, or the latest for revision 0) and the newest dataset it wrote, and hands them to the run in
``RunContext.generators``. A generator that does not exist is left out; its step then says so.
"""

from __future__ import annotations

import asyncio
from typing import Any

from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.data_pipelines.config import PREVIEW_MODEL_TIME_LIMIT_SECONDS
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


SECRET_STAGE = "data_pipeline"  # generator runs are data-pipeline builds: a key must be allowed for this stage


def referenced_secrets(generators: dict[str, dict[str, Any]]) -> list[str]:
    """Names of the project secrets (``secret://NAME``) the generators' documents reference."""
    from backend.core.tenancy.secrets.runtime import references
    from backend.core.tenancy.secrets.store import NAME_PATTERN

    names = {name for entry in generators.values() for name in references(entry.get("document") or {})}
    return sorted(name for name in names if NAME_PATTERN.match(name))


def calls_model(generators: dict[str, dict[str, Any]]) -> bool:
    """Whether a generator calls a model or fits one to a table (its preview waits longer)."""
    from backend.core.engines.data_generation import GENERATOR_KINDS

    return any(
        (kind := GENERATOR_KINDS.get(str((entry.get("document") or {}).get("kind")))) is not None and (kind.calls_model or kind.fits_model)
        for entry in generators.values()
    )


async def read_secrets(
    project_id: str, generators: dict[str, dict[str, Any]], reader: str
) -> tuple[dict[str, str], dict[str, str]]:
    """(values, reasons) of the secrets the generators reference, for a preview: each read goes through the secret
    store, which checks the stage and records the read or the denial. A build reads them through ``with_secrets``."""
    from backend.core.tenancy.secrets.store import SecretAccessError, get_secret_store

    values: dict[str, str] = {}
    reasons: dict[str, str] = {}
    names = referenced_secrets(generators)
    if not names:
        return values, reasons
    store = get_secret_store()
    for name in names:
        try:
            values[name] = await store.resolve(project_id, name, SECRET_STAGE, None, reader)
        except SecretAccessError as exc:
            reasons[name] = str(exc)
    return values, reasons


async def generator_job_extras(project_id: str, generators: dict[str, Any], reader: str) -> dict[str, Any]:
    """``PreviewJob`` fields for the generators of a preview: the secrets they reference (read now, each read logged)
    and a longer time limit when one calls a model."""
    if not generators:
        return {}
    secrets, reasons = await read_secrets(project_id, generators, reader)
    extras: dict[str, Any] = {"secrets": secrets, "secret_errors": reasons}
    if calls_model(generators):
        extras["time_limit"] = PREVIEW_MODEL_TIME_LIMIT_SECONDS
    return extras
