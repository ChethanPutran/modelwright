"""Pin a saved Model Studio graph revision as the step's `model_graph` artifact (core/engines/model_studio/pin.py)."""

import asyncio
import logging
from typing import Any

from backend.common.job_models import ModelGraphJob
from backend.core.engines.model_studio.pin import default_store, pin_model_graph
from backend.core.features.plugins import ensure_plugins_loaded
from backend.core.pipeline.engine.handlers.base_handler import BaseHandler

logger = logging.getLogger(__name__)


class ModelGraphHandler(BaseHandler[ModelGraphJob]):
    async def execute(self, job: ModelGraphJob) -> dict[str, Any]:
        await self._mark_started(job)
        c = job.config
        try:
            ensure_plugins_loaded()  # on a pipeline worker: the graph may use a plugin's components
            result: dict[str, Any] = await asyncio.to_thread(pin_model_graph, c, default_store())
            warnings = f", {result['warnings']} warning(s)" if result["warnings"] else ""
            result.update(
                {
                    "success": True,
                    "summary": f"{result['name']} at {result['revision'][:19]}, "
                    f"{result['parameters']:,} parameters{warnings}",
                    "stats": {"parameters": result["parameters"]},
                }
            )
            c.results = {k: result[k] for k in ("graph_id", "revision", "name", "parameters")}
            job.result = result
            await self._mark_completed(job, result)
            return result
        except Exception as e:
            logger.error("Model graph step failed: %s", e)
            await self._mark_failed(job, str(e))
            raise
