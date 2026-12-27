"""Data collection stage: run the job's scrapers in parallel and save the documents they collect."""

import logging
from typing import Any

from backend.common.job_models import DataCollectionJob
from backend.core.engines.data_collection.collector import MultiSourceCollector, save_documents
from backend.core.engines.data_collection.images import write_manifest
from backend.core.pipeline.engine.control import controls, step_scope
from backend.core.pipeline.engine.handlers.base_handler import BaseHandler
from backend.core.platform.config import settings
from backend.core.tenancy.projects import job_project, project_output_path
from backend.core.tenancy.secrets.runtime import REFERENCE_PREFIX, step_secret

logger = logging.getLogger(__name__)

PREVIEW_DOCUMENTS = 10
PREVIEW_CHARS = 500


class DataCollectionHandler(BaseHandler[DataCollectionJob]):
    """
    Runs several scrapers at once for the job's topic and streams their live
    status (state, current activity, documents collected) to the UI as
    `collection_progress` WebSocket messages.
    """

    async def execute(self, job: DataCollectionJob) -> dict[str, Any]:
        await self._mark_started(job)
        config = job.config
        job_id = str(job.job_id)
        execution_id = str(job.execution_id) if job.execution_id else None
        node_id = job.node_id

        async def publish(snapshot: dict[str, Any]) -> None:
            job.progress = snapshot["progress"]
            job.metadata["collection_status"] = snapshot
            await self._broadcast({
                "type": "collection_progress",
                "job_id": job_id,
                "execution_id": execution_id,
                "node_id": node_id,
                "data": snapshot,
            })

        try:
            scope_exec, scope_node = step_scope(execution_id, node_id, job_id)

            def control(scraper_id: str | None) -> str | None:
                if scraper_id is None:
                    return controls.node_state(scope_exec, scope_node)
                return controls.scraper_state(scope_exec, scope_node, scraper_id)

            images_run = config.resolved_sources() == ["images"]
            dataset_dir = (
                project_output_path(settings.DATA_STORAGE_PATH, "raw", job_project(job), f"{job_id}_images").resolve()
                if images_run
                else None
            )
            if dataset_dir is not None:
                dataset_dir.mkdir(parents=True, exist_ok=True)
            token = step_secret(config.hub_token.removeprefix(REFERENCE_PREFIX)) if config.hub_token else ""
            collector = MultiSourceCollector(config, on_snapshot=publish, control=control, image_dir=dataset_dir, hub_token=token)
            result = await collector.run()

            if not result.documents:
                errors = "; ".join(
                    f"{s['source']}: {s['last_error'] or s['state']}" for s in result.per_source
                )
                raise RuntimeError(f"No documents collected for '{config.topic}' ({errors})")

            if dataset_dir is not None:
                # An image run's output is the image_text dataset folder (images/ + manifest.jsonl).
                write_manifest(result.documents, dataset_dir)
                output_path = dataset_dir
            else:
                output_path = project_output_path(
                    settings.DATA_STORAGE_PATH, "raw", job_project(job), f"{job_id}.json"
                ).resolve()
                save_documents(result.documents, output_path)

            result_payload = {
                "success": True,
                "count": len(result.documents),
                "output_path": str(output_path),
                "topic": config.topic,
                "source": ",".join(collector.sources),
                "sources": result.per_source,
                "total_characters": result.snapshot["total_characters"],
                "elapsed_seconds": result.snapshot["elapsed_seconds"],
                "documents": [
                    {
                        "id": d.id,
                        "source": d.source,
                        "title": d.metadata.get("title"),
                        "url": d.metadata.get("url"),
                        "characters": len(d.content),
                        "content": d.content[:PREVIEW_CHARS],
                    }
                    for d in result.documents[:PREVIEW_DOCUMENTS]
                ],
            }
            job.result = result_payload
            await self._mark_completed(job, result_payload)
            return result_payload

        except Exception as e:
            logger.error("Data collection failed: %s", e)
            await self._mark_failed(job, str(e))
            raise
