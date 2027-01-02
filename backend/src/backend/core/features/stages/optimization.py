"""Quantize, prune or halve a model; reports size/latency/perplexity before and after."""

import logging
from pathlib import Path
from typing import Any

from backend.common.job_models import OptimizationJob
from backend.core.engines.ml.optimization.graph_model import optimize_graph_model, quality_change
from backend.core.engines.ml.optimization.methods import OPTIMIZATIONS, run_method
from backend.core.engines.ml.optimization.optimize import optimize_model
from backend.core.engines.ml.runtime.manifest import describe, record
from backend.core.features.plugins import ensure_known
from backend.core.pipeline.engine.handlers.base_handler import BaseHandler
from backend.core.platform.config import settings
from backend.core.tenancy.projects import job_project, project_output_path

logger = logging.getLogger(__name__)


class OptimizationHandler(BaseHandler[OptimizationJob]):
    async def execute(self, job: OptimizationJob) -> dict[str, Any]:
        await self._mark_started(job)
        c = job.config
        try:
            if not c.input_model_path:
                raise ValueError("No model to optimize: connect a training/fine-tuning step or set the model")
            out_dir = (Path(c.output_model_path) if c.output_model_path
                       else project_output_path(settings.MODEL_STORAGE_PATH, "optimized", job_project(job), str(job.job_id))).resolve()
            graph = describe(c.input_model_path).is_graph
            ensure_known(optimization=c.optimization_type)  # on a pipeline worker: it may come from a plugin
            if c.optimization_type in OPTIMIZATIONS:  # a plugin's method (D27 §5)
                method = OPTIMIZATIONS.get(c.optimization_type)
                result: dict[str, Any] = await self._run_with_progress(
                    job, lambda report: run_method(method, c.input_model_path, out_dir, c.target_sparsity,
                                                   c.dataset_path or None, lambda p, m: report(p, m)))
            else:
                optimize = optimize_graph_model if graph else optimize_model
                result = await self._run_with_progress(
                    job, lambda report: optimize(
                        c.input_model_path, out_dir, c.optimization_type, c.target_sparsity,
                        dataset_path=c.dataset_path or None, report=lambda p, m: report(p, m)))
            record(result["model_path"])  # a plugin's method may not have (D31 §3)
            mt = result["metrics"]
            result.update({"success": True, "input_model_path": c.input_model_path,
                           "summary": f"{result['optimization_type']}: {mt['size_before_mb']} → {mt['size_after_mb']} MB, "
                                      f"{mt['speedup']}x speed"
                                      + (f", perplexity {mt['perplexity_before']} → {mt['perplexity_after']}"
                                         if 'perplexity_after' in mt else "")
                                      + quality_change(mt)})
            c.output_model_path = result["model_path"]
            c.metrics = mt
            c.original_size = int(mt["size_before_mb"] * 1e6)
            c.optimized_size = int(mt["size_after_mb"] * 1e6)
            c.compression_ratio = mt["compression_ratio"]
            job.result = result
            await self._mark_completed(job, result)
            return result
        except Exception as e:
            logger.error("Optimization failed: %s", e)
            await self._mark_failed(job, str(e))
            raise
