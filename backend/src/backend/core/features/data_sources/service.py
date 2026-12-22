"""The data-sources service: the provider catalog, the project's storage connections with their live status, and
Hugging Face Hub search, details and import.

Kaggle, OpenML and torchvision go through ``connectors`` (a blocking SDK client made by ``connector_factory``; Kaggle's
credentials are a project secret named in ``token_secret``). Hub calls go through an HTTP client made by ``http_factory`` (``PoliteHttpClient`` by default: public addresses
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
from backend.core.features.data_sources import (
    connection_rules,
    connections,
    connectors,
    hub,
    importer,
    providers,
    storage_browser,
)
from backend.core.features.data_sources.models import (
    DataSourceError,
    DataSourceNotFoundError,
    HubUnreachableError,
    ProviderUnavailableError,
)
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


async def secret_exists(project_id: str, name: str) -> bool:
    """Whether the project has a secret called ``name`` (its value is not read)."""
    from backend.core.tenancy.secrets.store import SecretNotFoundError, get_secret_store

    try:
        await get_secret_store().get(project_id, name)
    except SecretNotFoundError:
        return False
    return True


# (provider id, connection URI, credentials) -> a source to browse or read
SourceFactory = Callable[[str, str, str | None], storage_browser.StorageSource]


class DataSourceService:
    def __init__(
        self,
        store: DataSourceStore,
        datasets: DatasetStore,
        jobs: JobStarter,
        http_factory: HttpFactory = polite_http,
        secrets: SecretReader = read_secret,
        secret_check: Callable[[str, str], Awaitable[bool]] = secret_exists,
        connector_factory: connectors.ConnectorFactory = connectors.make_connector,
        source_factory: SourceFactory = storage_browser.make_source,
    ) -> None:
        self.store = store
        self.datasets = datasets
        self.jobs = jobs
        self.http_factory = http_factory
        self.secrets = secrets
        self.secret_check = secret_check
        self.connector_factory = connector_factory
        self.source_factory = source_factory

    @staticmethod
    def providers() -> list[dict[str, Any]]:
        return providers.providers()

    # ---------------------------------------------------------------- connections

    async def _status(self, row: Any) -> connections.Check:
        credentials = None
        if row.provider_id in providers.SECRET_STORAGE and row.secret_name:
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

    async def _checked(self, project_id: str, provider_id: str, uri: str, access: str, secret: str | None) -> str:
        connection_rules.check_provider(provider_id)
        connection_rules.check_access(access)
        connection_rules.check_secret_use(provider_id, secret)
        if secret and not await self.secret_check(project_id, secret):
            raise DataSourceError(f"No secret {secret!r} in this project; add it on the Secrets screen first")
        return connection_rules.check_uri(provider_id, uri)

    async def _viewed(self, row: Any) -> dict[str, Any]:
        return connections.view(row, await self._status(row))

    async def add_connection(self, project_id: str, body: dict[str, Any], created_by: str) -> dict[str, Any]:
        """Record a connection (credentials by secret name only) and return it with its live status."""
        secret = body.get("secret_name") or None
        uri = await self._checked(project_id, body["provider_id"], body["uri"], body["access"], secret)
        row = await self.store.add_connection(project_id, body["provider_id"], uri, body["access"], secret, created_by)
        return await self._viewed(row)

    async def update_connection(self, project_id: str, connection_id: str, changes: dict[str, Any]) -> dict[str, Any]:
        """Apply the given fields (``secret_name`` null clears it); the result is checked as a whole."""
        row = await self.store.connection(project_id, connection_id)
        if row is None:
            raise DataSourceNotFoundError(f"No storage connection {connection_id!r} in this project")
        merged = {
            "provider_id": row.provider_id,
            "uri": row.uri,
            "access": row.access,
            "secret_name": row.secret_name,
            **changes,
        }
        merged["uri"] = await self._checked(
            project_id, merged["provider_id"], merged["uri"], merged["access"], merged["secret_name"]
        )
        updated = await self.store.update_connection(project_id, connection_id, merged)
        if updated is None:
            raise DataSourceNotFoundError(f"No storage connection {connection_id!r} in this project")
        return await self._viewed(updated)

    async def remove_connection(self, project_id: str, connection_id: str) -> None:
        if not await self.store.delete_connection(project_id, connection_id):
            raise DataSourceNotFoundError(f"No storage connection {connection_id!r} in this project")

    # ---------------------------------------------------------------- hub

    async def _connector(
        self, provider_id: str, project_id: str, token_secret: str | None, reader: str
    ) -> connectors.DatasetConnector:
        """The connector of a Kaggle, OpenML or torchvision request, with the credentials of ``token_secret``."""
        credentials = None
        if token_secret:
            try:
                credentials = await self.secrets(project_id, token_secret, reader)
            except PermissionError as exc:
                raise DataSourceError(f"The {provider_id} credentials (token) cannot be read: {exc}") from exc
        return await asyncio.to_thread(self.connector_factory, provider_id, credentials)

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
        token_secret: str | None = None,
    ) -> dict[str, Any]:
        """``HubSearchPage``; results the project imported carry ``imported``."""
        providers.hub(provider_id)
        unknown = sorted(set(filters) - providers.filter_ids(provider_id, result_type))
        if unknown:
            raise DataSourceError(f"Unknown filter(s): {', '.join(unknown)}; see GET .../filters")
        if cursor is not None and not cursor.isdigit():
            raise DataSourceError("Invalid cursor")
        offset = int(cursor or 0)
        if provider_id in providers.CONNECTOR_HUBS:
            if result_type != "datasets":
                raise DataSourceError(f"{provider_id} has datasets only")
            connector = await self._connector(provider_id, project_id, token_secret, f"{provider_id} search")
            found = await asyncio.to_thread(connector.search, q, offset + limit + 1)
            items, more = found[offset : offset + limit], len(found) > offset + limit
        else:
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

    async def details(
        self, provider_id: str, ref: str, project_id: str = "default", token_secret: str | None = None
    ) -> dict[str, Any]:
        providers.hub(provider_id)
        if provider_id in providers.CONNECTOR_HUBS:
            connector = await self._connector(provider_id, project_id, token_secret, f"{provider_id} details of {ref}")
            return await asyncio.to_thread(connector.details, ref)
        async with self.http_factory() as http:
            return await hub.details(http, ref)

    def _import_name(self, project_id: str, ref: str, dataset_id: str | None, name: str | None) -> str:
        if dataset_id:
            try:
                return str(explorer.family(self.datasets, dataset_id, project_id)[0]["name"])
            except DatasetError as exc:
                raise DataSourceNotFoundError(str(exc)) from exc
        return (name or "").strip() or ref.rsplit("/", 1)[-1]

    async def _check_caption_import(
        self, provider_id: str, ref: str, token: str | None, body: dict[str, Any]
    ) -> str | None:
        """The licence of a dataset about to be imported with captions; refuses one that is not clearly open unless the
        request accepts it (D24 §4). Hugging Face datasets only."""
        if provider_id != "huggingface":
            raise DataSourceError("Captions can be imported from Hugging Face datasets only")
        async with self.http_factory(token) as http:
            info = await hub.details(http, ref)
        license_id = info.get("license")
        verdict = hub.assessment(license_id, bool(info.get("gated")))
        if verdict["level"] != "good" and not body.get("accept_license"):
            raise DataSourceError(
                f"{verdict['text']} ({license_id or 'none stated'}). Read the dataset card, then import again "
                "with accept_license set to confirm you may use it"
            )
        return str(license_id) if license_id else None

    async def start_import(
        self, provider_id: str, project_id: str, body: dict[str, Any], user_id: str
    ) -> dict[str, Any]:
        """Start the import job of a Hub dataset; returns ``{job_id}``."""
        providers.hub(provider_id)
        if provider_id in providers.CONNECTOR_HUBS:
            ref = (await self._connector(provider_id, project_id, body.get("token_secret"), f"{provider_id} import")).check_ref(
                str(body["ref"])
            )
        else:
            ref = hub.check_ref(str(body["ref"]))
        config = body.get("config") or None
        splits = [str(s) for s in body.get("splits") or []]
        name = await asyncio.to_thread(self._import_name, project_id, ref, body.get("dataset_id"), body.get("name"))
        token: str | None = None
        if body.get("token_secret"):
            try:
                token = await self.secrets(project_id, str(body["token_secret"]), f"Hub import of {ref}")
            except PermissionError as exc:
                raise DataSourceError(f"The {provider_id} credentials (token) cannot be read: {exc}") from exc
        caption_column = str(body["caption_column"]) if body.get("caption_column") else None
        license_id = await self._check_caption_import(provider_id, ref, token, body) if caption_column else None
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
            caption_column=caption_column,
            license=license_id,
            import_id=row.id,
        )
        try:
            started = await self.jobs.start_data_job(job_config, f"Import {ref}", project_id, user_id, job_id)
        except Exception:
            await self.store.finish_import(row.id, "failed", None, None)
            raise
        return {"job_id": job_id, "execution_id": started.get("execution_id")}

    # ---------------------------------------------------------------- browsing a connection

    async def _connection(self, project_id: str, connection_id: str) -> Any:
        row = await self.store.connection(project_id, connection_id)
        if row is None:
            raise DataSourceNotFoundError(f"No storage connection {connection_id!r} in this project")
        return row

    async def browse(
        self, project_id: str, connection_id: str, path: str, cursor: str | None, limit: int
    ) -> dict[str, Any]:
        """One page of the folders and files at ``path`` (relative to the connection's root)."""
        row = await self._connection(project_id, connection_id)
        path = storage_browser.clean_path(path)
        credentials = await self._credentials(row, f"browse of {row.uri}")
        try:
            source = await asyncio.to_thread(self.source_factory, row.provider_id, row.uri, credentials)
            entries, more = await asyncio.to_thread(source.children, path, cursor, limit)
        except DataSourceError:
            raise
        except ValueError as exc:  # a connection URI that no longer parses
            raise DataSourceError(str(exc)) from exc
        except Exception as exc:  # the S3 client raises many types; report them as a failed listing
            logger.warning("Listing %s at %r failed: %s", row.uri, path, type(exc).__name__)
            raise HubUnreachableError(f"The storage could not be listed ({type(exc).__name__}): {exc}") from exc
        return {
            "connection_id": row.id,
            "root": row.uri,
            "path": path,
            "entries": [
                {"name": e.name, "path": e.path, "kind": e.kind, "size_bytes": e.size, "modified_at": e.modified}
                for e in entries
            ],
            "next_cursor": more,
        }

    async def _credentials(self, row: Any, reader: str) -> str | None:
        if not row.secret_name:
            return None
        try:
            return await self.secrets(row.project_id, row.secret_name, reader)
        except PermissionError as exc:
            raise DataSourceError(f"The connection's secret cannot be read: {exc}") from exc

    async def start_storage_import(
        self, project_id: str, connection_id: str, body: dict[str, Any], user_id: str
    ) -> dict[str, Any]:
        """Start the job that copies the picked files and folders of a connection into a dataset; returns
        ``{job_id}``. Paths are checked here; the listing, the size cap and the copy run in the job."""
        row = await self._connection(project_id, connection_id)
        if row.provider_id not in ("s3", "local", "hf_bucket"):
            raise ProviderUnavailableError(
                f"Importing from a {row.provider_id} connection is not available yet; S3, Hugging Face buckets and local folders are"
            )
        paths = list(dict.fromkeys(storage_browser.clean_path(str(p)) for p in body.get("paths") or []))
        if not paths:
            raise DataSourceError("Pick at least one file or folder")
        if any(not p for p in paths) and len(paths) > 1:
            paths = [""]  # the whole root already holds everything else
        name = await asyncio.to_thread(self._import_name, project_id, row.uri, body.get("dataset_id"), body.get("name"))
        await self._credentials(row, f"import from {row.uri}")  # fail now, not in the job, when it cannot be read
        job_id = str(uuid.uuid4())
        record = await self.store.start_import(project_id, row.provider_id, row.uri, None, [], job_id)
        job_config = HubImportConfig(
            project_id=project_id,
            provider_id=row.provider_id,
            ref=row.uri,
            name=name,
            token_secret=row.secret_name,
            import_id=record.id,
            connection_id=row.id,
            paths=paths,
        )
        try:
            started = await self.jobs.start_data_job(job_config, f"Import from {row.uri}", project_id, user_id, job_id)
        except Exception:
            await self.store.finish_import(record.id, "failed", None, None)
            raise
        return {"job_id": job_id, "execution_id": started.get("execution_id")}


async def run_import(
    config: HubImportConfig,
    progress: JobProgress,
    datasets: DatasetStore,
    http_factory: HttpFactory = polite_http,
    secrets: SecretReader = read_secret,
    connector_factory: connectors.ConnectorFactory = connectors.make_connector,
    source_factory: SourceFactory = storage_browser.make_source,
) -> dict[str, Any]:
    """The work of a ``dataset_import`` job: read the token (if any), download and store the dataset; returns the
    new dataset's id and version with a summary. With ``connection_id`` it copies the picked files of a storage
    connection instead."""
    token: str | None = None
    if config.token_secret:
        try:
            token = await secrets(config.project_id, config.token_secret, f"Hub import of {config.ref}")
        except PermissionError as exc:
            raise DataSourceError(f"The {config.provider_id} credentials (token) cannot be read: {exc}") from exc
    if config.connection_id:
        source = await asyncio.to_thread(source_factory, config.provider_id, config.ref, token)
        meta = await importer.import_from_storage(
            source, datasets, config.provider_id, config.ref, config.paths, config.name, config.project_id, progress
        )
        return {
            "summary": f"Imported {meta.get('files', 0)} file(s) from {config.ref} as {meta['name']} {meta.get('version')}",
            "dataset_id": meta["id"],
            "dataset_version": meta.get("version") or "",
        }
    if config.provider_id in providers.CONNECTOR_HUBS:
        connector = await asyncio.to_thread(connector_factory, config.provider_id, token)
        meta = await importer.import_with_connector(
            connector, datasets, config.provider_id, config.ref, config.name, config.project_id, progress
        )
    else:
        async with http_factory(token) as http:
            meta = await importer.import_dataset(
                http,
                datasets,
                config.ref,
                config.config,
                config.splits,
                config.name,
                config.project_id,
                progress,
                config.caption_column,
                config.license,
            )
    return {
        "summary": f"Imported {config.ref} as {meta['name']} {meta.get('version')}",
        "dataset_id": meta["id"],
        "dataset_version": meta.get("version") or "",
    }
