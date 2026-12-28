"""Turn raw data of a modality (a time series, image, audio or video folder) into what a trainer reads."""

import logging
from pathlib import Path
from typing import Any

from backend.common.job_models import FeaturizeJob
from backend.core.engines.ml import processing_engines
from backend.core.engines.ml.modalities import get_modality
from backend.core.features.plugins import ensure_known, ensure_plugins_loaded
from backend.core.pipeline.engine.handlers.base_handler import BaseHandler
from backend.core.platform.config import settings
from backend.core.tenancy.projects import job_project, project_output_path

logger = logging.getLogger(__name__)


class FeaturizeHandler(BaseHandler[FeaturizeJob]):
    async def execute(self, job: FeaturizeJob) -> dict[str, Any]:
        await self._mark_started(job)
        c = job.config
        try:
            if not c.dataset_path:
                raise ValueError("No data: connect a data step or set dataset_path")
            if c.engine == processing_engines.DEFAULT_ENGINE:
                ensure_known(c.modality)  # on a pipeline worker: the modality may come from a plugin
                featurize = get_modality(c.modality).require("featurize")
            else:
                ensure_plugins_loaded()  # on a pipeline worker: the engine comes from a plugin
                featurize = processing_engines.featurizer(c.engine, c.modality)
            out_dir = (
                Path(c.output_path)
                if c.output_path
                else project_output_path(settings.DATA_STORAGE_PATH, "featurized", job_project(job), str(job.job_id))
            ).resolve()
            result: dict[str, Any] = await self._run_with_progress(
                job,
                lambda report: featurize(c.dataset_path, out_dir, c, report=lambda p, m: report(p, m)),
            )
            result.setdefault("summary", f"Featurized {c.modality} data")
            result.update({"success": True, "dataset_path": result["output_path"]})
            job.result = result
            await self._mark_completed(job, result)
            return result
        except Exception as e:
            logger.error("Featurize failed: %s", e)
            await self._mark_failed(job, str(e))
            raise
