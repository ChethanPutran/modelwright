"""Handlers of the data jobs started from the data screens (ISS-0200): a Hub import, labeling suggestions and saving
labels as a dataset version.

They are internal job types: not in the builder's stage catalog, started by ``DataJobsController`` as one-step runs.
As orchestrator steps they show on the Jobs screen, are admitted by the scheduler's memory reservation, run on
shared-memory workers, and a server restart marks them interrupted like any step. Stop is cooperative (the work ends
at its next progress report and cleans up, on a worker too); the labeling jobs pause in their worker thread; a Hub
import refuses pause, since a held download would time out.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any, Protocol, TypeVar

from sqlalchemy.exc import SQLAlchemyError

from backend.common.job_models import BaseJob, DatasetImportJob, LabelingSuggestionsJob, LabelingVersionJob
from backend.core.engines.datasets.store import DatasetStore, default_dataset_store
from backend.core.features.data_sources import connections, connectors, storage_browser
from backend.core.features.data_sources import service as data_sources
from backend.core.features.data_sources.store import DataSourceStore
from backend.core.features.labeling import jobs as labeling_jobs
from backend.core.features.labeling.store import LabelingStore
from backend.core.pipeline.engine.handlers.base_handler import BaseHandler
from backend.core.platform.job_progress import JobProgress, JobStopped

logger = logging.getLogger(__name__)

J = TypeVar("J", bound=BaseJob)


class _Closable(Protocol):
    async def close(self) -> None: ...


async def _read_secret(project_id: str, name: str, reader: str) -> str:
    """A connection's credentials, read through a secret store of this job: a shared-memory worker runs each step in a
    new event loop, where the process's cached store (engine bound to another loop) cannot be used (ISS-0215). The
    worker needs the same database (``RUN_STORE_URL`` or the shared ``var/``) and key (``SECRETS_KEY`` or
    ``var/keys/secrets.key``) as the API."""
    from backend.core.platform.database.base import default_url
    from backend.core.tenancy.secrets.store import SecretStore

    store = SecretStore(default_url(), migrate=False)
    try:
        return await store.resolve(project_id, name, connections.SECRET_STAGE, None, reader)
    finally:
        await store.close()


# The Hub client and secret reader of imports; tests replace them (a fake Hub, a fake secret store).
hub_http: data_sources.HttpFactory = data_sources.polite_http
read_secret: data_sources.SecretReader = _read_secret
connector_factory: connectors.ConnectorFactory = connectors.make_connector
source_factory: data_sources.SourceFactory = storage_browser.make_source
# Where datasets are read and written (the uploads store); tests point it at their own.
dataset_store: Callable[[], DatasetStore] = default_dataset_store


@asynccontextmanager
async def _job_store[S: _Closable](make: Callable[..., S]) -> AsyncIterator[S]:
    """A store of the job's own on the run-store database: a shared-memory worker runs each step in a new event loop,
    where the process's cached store (its engine bound to another loop) cannot be used. The API's run store migrated
    the schema when it started, so it is not checked again."""
    from backend.core.platform.database.base import default_url

    store = make(default_url(), migrate=False)
    try:
        yield store
    finally:
        await store.close()


async def _finish_import(import_id: str, status: str, result: dict[str, Any]) -> None:
    """Record how the import ended on its ``dataset_imports`` row; a failure is logged, not raised over the job's own
    outcome (a restart's ``fail_unfinished`` then fails the row)."""
    try:
        async with _job_store(DataSourceStore) as imports:
            await imports.finish_import(
                import_id, status, result.get("dataset_id"), result.get("dataset_version") or None
            )
    except SQLAlchemyError:
        logger.exception("Could not record the end (%s) of Hub import %s", status, import_id)


async def _notify_import(job: Any, ref: str, ok: bool, text: str, result: dict[str, Any]) -> None:
    """Tell the person who started a Hub import how it ended (ISS-0293). Never raises: the job's own outcome stands."""
    from backend.core.features.collaboration import events
    from backend.core.features.collaboration.store import CollaborationStore
    from backend.core.platform.database.base import default_url

    user_id = getattr(job, "user_id", None)
    project_id = str(job.metadata.get("project_id") or "")
    if not user_id or not project_id:
        return
    dataset = (str(result["dataset_id"]), str(job.config.name)) if ok and result.get("dataset_id") else None
    store = CollaborationStore(default_url(), migrate=False)
    try:
        await events.deliver(
            store, project_id, [str(user_id)], events.import_ended(ref, project_id, not ok, text, dataset)
        )
    finally:
        await store.close()


class DataJobHandler(BaseHandler[J]):
    """Shared by the data job handlers: stop is cooperative, so it also ends work on a shared-memory worker."""

    cooperative_stop = True

    async def _run_work(
        self, job: J, work: Callable[[JobProgress], Awaitable[dict[str, Any]]], hold_on_pause: bool = True
    ) -> dict[str, Any]:
        """Run ``work`` with a progress handle on the step's controls; records the result on the job and its config."""
        await self._mark_started(job)
        report = self._reporter(job)
        progress = JobProgress(
            str(job.job_id), lambda p, m: report(p, m), self._control_for(job), hold_on_pause=hold_on_pause
        )
        try:
            result = await work(progress)
        except asyncio.CancelledError:
            progress.stop()  # its worker thread, if any, ends at its next report
            raise
        except JobStopped:
            logger.info("%s job %s was stopped", job.job_type.value, job.job_id)
            raise
        except Exception as exc:
            await self._mark_failed(job, str(exc) or type(exc).__name__)
            raise
        scalars = {k: v for k, v in result.items() if isinstance(v, int | float | str) and k != "summary"}
        job.metrics.update(scalars)  # the Jobs list shows them (the new dataset's id and version, item counts)
        config = getattr(job, "config", None)
        if config is not None and hasattr(config, "results"):
            config.results = scalars
        result = {**result, "success": True}
        job.result = result
        await self._mark_completed(job, result)
        return result


class DatasetImportHandler(DataJobHandler[DatasetImportJob]):
    can_pause = False

    async def execute(self, job: DatasetImportJob) -> dict[str, Any]:
        config = job.config
        status, result, error = "failed", {}, ""
        try:
            result = await self._run_work(
                job,
                lambda progress: data_sources.run_import(config, progress, dataset_store(), hub_http, read_secret, connector_factory, source_factory),
                hold_on_pause=False,
            )
            status = "completed"
            return result
        except (JobStopped, asyncio.CancelledError):
            status = "cancelled"
            raise
        except Exception as exc:
            error = str(exc) or type(exc).__name__
            raise
        finally:
            if config.import_id:
                await _finish_import(config.import_id, status, result)
            if status != "cancelled":
                await _notify_import(
                    job, config.ref, status == "completed", error or str(result.get("summary") or ""), result
                )


class LabelingSuggestionsHandler(DataJobHandler[LabelingSuggestionsJob]):
    async def execute(self, job: LabelingSuggestionsJob) -> dict[str, Any]:
        async with _job_store(LabelingStore) as store:
            return await self._run_work(
                job, lambda progress: labeling_jobs.score_items(job.config, store, dataset_store(), progress)
            )


class LabelingVersionHandler(DataJobHandler[LabelingVersionJob]):
    async def execute(self, job: LabelingVersionJob) -> dict[str, Any]:
        async with _job_store(LabelingStore) as store:
            return await self._run_work(
                job, lambda progress: labeling_jobs.save_labels(job.config, store, dataset_store(), progress)
            )
