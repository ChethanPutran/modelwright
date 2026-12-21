"""Run a stored model over a dataset and write its predictions (core/engines/ml/inference/batch.py)."""

import logging
from pathlib import Path
from typing import Any

from backend.common.job_models import BatchInferenceJob
from backend.core.engines.ml.inference.batch import run_batch_inference
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.pipeline.engine.handlers.base_handler import BaseHandler
from backend.core.platform.config import settings
from backend.core.tenancy.projects import job_project, project_output_path

logger = logging.getLogger(__name__)


class BatchInferenceHandler(BaseHandler[BatchInferenceJob]):
    async def execute(self, job: BatchInferenceJob) -> dict[str, Any]:
        await self._mark_started(job)
        c = job.config
        try:
            if not c.model_path or not c.dataset_path:
                raise ValueError("Batch inference needs a model and a dataset: connect upstream steps or set them")
            out_dir = (
                Path(c.output_path)
                if c.output_path
                else project_output_path(settings.DATA_STORAGE_PATH, "predictions", job_project(job), str(job.job_id))
            ).resolve()
            options = c.model_dump(
                include={
                    "max_rows",
                    "batch_size",
                    "top_k",
                    "prompt_words",
                    "max_new_tokens",
                    "temperature",
                    "text_field",
                    "prompt",
                }
            )
            control = self._control_for(job)
            result: dict[str, Any] = await self._run_with_progress(
                job,
                lambda report: run_batch_inference(
                    c.model_path,
                    c.dataset_path,
                    out_dir,
                    options,
                    RunHooks(report=lambda p, m, x: report(p, m, x), control=control),
                ),
            )
            rate = f", {result['rows_per_second']} rows/s" if result.get("rows_per_second") else ""
            result.update(
                {
                    "success": True,
                    "summary": f"{result['rows']} of {result['rows_available']} predictions{rate}"
                    + (" (stopped, partial output kept)" if result["stopped"] else ""),
                    "stats": {
                        "rows": result["rows"],
                        "rows_available": result["rows_available"],
                        "seconds": result["seconds"],
                    },
                }
            )
            c.output_path = result["output_path"]
            c.results = {k: result[k] for k in ("rows", "rows_available", "seconds", "stopped")}
            job.result = result
            await self._mark_completed(job, result)
            return result
        except Exception as e:
            logger.error("Batch inference failed: %s", e)
            await self._mark_failed(job, str(e))
            raise
