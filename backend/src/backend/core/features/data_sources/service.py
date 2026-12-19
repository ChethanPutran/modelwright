"""The data-sources service: the provider catalog, the project's storage connections with their live status, and
Hugging Face Hub search, details and import.

Hub calls go through an HTTP client made by ``http_factory`` (``PoliteHttpClient`` by default: public addresses
only, timeouts, rate limit). An import runs as a one-step orchestrator run (job type ``dataset_import``, ISS-0200:
the Jobs screen stops it, it runs on shared-memory workers, a restart fails it) and is recorded in
``dataset_imports``. An import of a gated or private dataset names a project secret holding a Hugging Face token
(``token_secret``): the request checks that the secret can be read, and the job reads it again where it runs (both
reads are logged); the token is sent only by that import's client and never stored in the job.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from typing import Any, Protocol

from backend.core.engines.datasets import explorer
from backend.core.engines.datasets.data_job_configs import HubImportConfig
from backend.core.engines.datasets.store import DatasetError, DatasetStore
from backend.core.features.data_sources import connections, hub, importer, providers
from backend.core.features.data_sources.models import DataSourceError, DataSourceNotFoundError
from backend.core.features.data_sources.store import DataSourceStore, aware
from backend.core.platform.job_progress import JobProgress, JobStarter

logger = logging.getLogger(__name__)


class HttpFactory(Protocol):
    """Makes the Hub HTTP client; ``token`` (a Hugging Face access token) is sent as a bearer token."""

    def __call__(self, token: str | None = None) -> AbstractAsyncContextManager[hub.HubHttp]: ...


# (project id, secret name, who reads it) -> value; raises PermissionError when the secret may not be read.
SecretReader = Callable[[str, str, str], Awaitable[str]]
HUB_TIMEOUT_S, HUB_REQUESTS_PER_S, HUB_CONCURRENCY = 30, 2.0, 2


def polite_http(token: str | None = None) -> AbstractAsyncContextManager[hub.HubHttp]:
    """The HTTP client of Hub calls: the scrapers' polite client (with the token of a gated dataset, if given)."""
    from backend.core.engines.data_collection.sources import PoliteHttpClient

    return PoliteHttpClient(
        timeout=HUB_TIMEOUT_S,
        requests_per_second=HUB_REQUESTS_PER_S,
        max_concurrency=HUB_CONCURRENCY,
        headers={"Authorization": f"Bearer {token}"} if token else None,
    )


async def read_secret(project_id: str, name: str, reader: str) -> str:
    """A connection's credentials from the secret store (the read is logged; the stage must be allowed)."""
    from backend.core.tenancy.secrets.store import get_secret_store

    return await get_secret_store().resolve(project_id, name, connections.SECRET_STAGE, None, reader)


class DataSourceService:
    def __init__(
        self,
        store: DataSourceStore,
        datasets: DatasetStore,
        jobs: JobStarter,
        http_factory: HttpFactory = polite_http,
        secrets: SecretReader = read_secret,
    ) -> None:
        self.store = store
        self.datasets = datasets
        self.jobs = jobs
        self.http_factory = http_factory
        self.secrets = secrets

    @staticmethod
    def providers() -> list[dict[str, Any]]:
        return providers.providers()

    # ---------------------------------------------------------------- connections

    async def _status(self, row: Any) -> connections.Check:
        credentials = None
        if row.provider_id == "s3" and row.secret_name:
            try:
                credentials = await self.secrets(row.project_id, row.secret_name, f"storage connection {row.uri}")
            except PermissionError as exc:
                return "error", f"The connection's secret cannot be read: {exc}", None
        return await asyncio.to_thread(connections.check, row, credentials)

    async def connections(self, project_id: str) -> list[dict[str, Any]]:
        """The project's connections, each checked now."""
        rows = await self.store.connections(project_id)
        statuses = await asyncio.gather(*(self._status(r) for r in rows))
        return [connections.view(r, s) for r, s in zip(rows, statuses, strict=True)]

    # ---------------------------------------------------------------- hub

    async def filters(self, provider_id: str, result_type: str, project_id: str) -> list[dict[str, Any]]:
        """Filter chips; those matching the kinds of data the project holds are suggested."""
        uploads = await asyncio.to_thread(self.datasets.list, project_id)
        modalities = {explorer.MODALITY.get(str(m.get("kind")), "other") for m in uploads}
        return providers.filters(provider_id, result_type, modalities)

    async def search(
        self,
        provider_id: str,
        project_id: str,
        q: str,
        result_type: str,
        sort: str,
        filters: list[str],
        limit: int,
        cursor: str | None,
    ) -> dict[str, Any]:
        """``HubSearchPage``; results the project imported carry ``imported``."""
        providers.hub(provider_id)
        unknown = sorted(set(filters) - providers.filter_ids(provider_id, result_type))
        if unknown:
            raise DataSourceError(f"Unknown filter(s): {', '.join(unknown)}; see GET .../filters")
        if cursor is not None and not cursor.isdigit():
            raise DataSourceError("Invalid cursor")
        offset = int(cursor or 0)
        async with self.http_factory() as http:
            items, more = await hub.search(http, q, result_type, sort, filters, offset, limit)
        if result_type == "datasets":
            done = await self.store.imported(project_id, provider_id, [i["ref"] for i in items])
            for item in items:
                row = done.get(item["ref"])
                if row is not None and row.dataset_id:
                    item["imported"] = {
                        "dataset_id": row.dataset_id,
                        "version": row.dataset_version or "v1",
                        "imported_at": aware(row.imported_at),
                    }
        return {"items": items, "query": q or None, "next_cursor": str(offset + limit) if more else None, "total": None}

    async def details(self, provider_id: str, ref: str) -> dict[str, Any]:
        providers.hub(provider_id)
        async with self.http_factory() as http:
            return await hub.details(http, ref)

    def _import_name(self, project_id: str, ref: str, dataset_id: str | None, name: str | None) -> str:
        if dataset_id:
            try:
                return str(explorer.family(self.datasets, dataset_id, project_id)[0]["name"])
            except DatasetError as exc:
                raise DataSourceNotFoundError(str(exc)) from exc
        return (name or "").strip() or ref.rsplit("/", 1)[-1]

    async def start_import(
        self, provider_id: str, project_id: str, body: dict[str, Any], user_id: str
    ) -> dict[str, Any]:
        """Start the import job of a Hub dataset; returns ``{job_id}``."""
        providers.hub(provider_id)
        ref = hub.check_ref(str(body["ref"]))
        config = body.get("config") or None
        splits = [str(s) for s in body.get("splits") or []]
        name = await asyncio.to_thread(self._import_name, project_id, ref, body.get("dataset_id"), body.get("name"))
        token: str | None = None
        if body.get("token_secret"):
            try:
                token = await self.secrets(project_id, str(body["token_secret"]), f"Hub import of {ref}")
            except PermissionError as exc:
                raise DataSourceError(f"The Hugging Face token cannot be read: {exc}") from exc
        job_id = str(uuid.uuid4())
        row = await self.store.start_import(project_id, provider_id, ref, config, splits, job_id)
        job_config = HubImportConfig(
            project_id=project_id,
            provider_id=provider_id,
            ref=ref,
            config=config,
            splits=splits,
            name=name,
            token_secret=str(body["token_secret"]) if token is not None else None,
            import_id=row.id,
        )
        try:
            started = await self.jobs.start_data_job(job_config, f"Import {ref}", project_id, user_id, job_id)
        except Exception:
            await self.store.finish_import(row.id, "failed", None, None)
            raise
        return {"job_id": job_id, "execution_id": started.get("execution_id")}


async def run_import(
    config: HubImportConfig,
    progress: JobProgress,
    datasets: DatasetStore,
    http_factory: HttpFactory = polite_http,
    secrets: SecretReader = read_secret,
) -> dict[str, Any]:
    """The work of a ``dataset_import`` job: read the token (if any), download and store the dataset; returns the
    new dataset's id and version with a summary."""
    token: str | None = None
    if config.token_secret:
        try:
            token = await secrets(config.project_id, config.token_secret, f"Hub import of {config.ref}")
        except PermissionError as exc:
            raise DataSourceError(f"The Hugging Face token cannot be read: {exc}") from exc
    async with http_factory(token) as http:
        meta = await importer.import_dataset(
            http, datasets, config.ref, config.config, config.splits, config.name, config.project_id, progress
        )
    return {
        "summary": f"Imported {config.ref} as {meta['name']} {meta.get('version')}",
        "dataset_id": meta["id"],
        "dataset_version": meta.get("version") or "",
    }
