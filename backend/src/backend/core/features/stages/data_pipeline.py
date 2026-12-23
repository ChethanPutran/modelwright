"""Build a data pipeline revision into a new dataset version (core/features/data_pipelines/build.py)."""

import logging
from typing import Any

from backend.common.job_models import DataPipelineJob
from backend.core.engines.datasets.store import default_dataset_store
from backend.core.features.data_pipelines import build_dataset
from backend.core.features.data_pipelines.build import generation_cost
from backend.core.features.plugins import ensure_plugins_loaded
from backend.core.pipeline.engine.handlers.base_handler import BaseHandler

logger = logging.getLogger(__name__)


class DataPipelineHandler(BaseHandler[DataPipelineJob]):
    async def execute(self, job: DataPipelineJob) -> dict[str, Any]:
        await self._mark_started(job)
        c = job.config
        try:
            ensure_plugins_loaded()  # on a pipeline worker: the pipeline's framework may come from a plugin
            control = self._control_for(job)
            execution_id = str(job.execution_id) if job.execution_id else None
            result: dict[str, Any] = await self._run_with_progress(
                job,
                lambda report: build_dataset(
                    c, execution_id=execution_id, datasets=default_dataset_store(), control=control, report=report
                ),
            )
            splits = " · ".join(f"{name} {count:,}" for name, count in result["splits"].items())
            result.update(
                {
                    "success": True,
                    "summary": f"{result['dataset_name']} {result['dataset_version']}: {result['rows']:,} rows"
                    + (f" ({splits})" if splits else ""),
                    "stats": {"rows": result["rows"]},
                }
            )
            c.results = {k: result[k] for k in ("dataset_id", "dataset_name", "dataset_version", "rows")}
            cost = generation_cost(result.get("node_stats") or {})
            if cost is not None:  # a generator step called a model (D25 phase 2): the runs list shows what it cost
                c.results["cost"] = cost
            job.result = result
            await self._mark_completed(job, result)
            return result
        except Exception as e:
            logger.error("Data pipeline build failed: %s", e)
            await self._mark_failed(job, str(e))
            raise
