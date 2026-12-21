"""Evaluate a language model on a dataset: loss, perplexity, token accuracy, samples."""

import json
import logging
from typing import Any

from backend.common.job_models import EvaluationJob
from backend.core.engines.ml.evaluation.graph_model import evaluate_graph_model, headline
from backend.core.engines.ml.modalities.text.evaluate import evaluate_language_model
from backend.core.engines.ml.runtime.graph_runtime import is_graph_model
from backend.core.features.evaluation.reports import write_mistakes
from backend.core.pipeline.engine.handlers.base_handler import BaseHandler
from backend.core.platform.config import settings
from backend.core.tenancy.projects import job_project, project_output_path

logger = logging.getLogger(__name__)


class EvaluationHandler(BaseHandler[EvaluationJob]):
    async def execute(self, job: EvaluationJob) -> dict[str, Any]:
        await self._mark_started(job)
        c = job.config
        p = c.additional_params or {}
        try:
            if not c.model_path or not c.dataset_path:
                raise ValueError("Evaluation needs a model and a dataset: connect upstream steps or set them")
            graph = is_graph_model(c.model_path)
            if graph:
                result: dict[str, Any] = await self._run_with_progress(
                    job, lambda report: evaluate_graph_model(c.model_path, c.dataset_path,
                                                             report=lambda pr, m: report(pr, m)))
            else:
                result = await self._run_with_progress(
                    job, lambda report: evaluate_language_model(
                        c.model_path, c.dataset_path, max_length=int(p.get("max_length", 128)),
                        batch_size=int(p.get("batch_size", 8)), max_batches=int(p.get("max_batches", 50)),
                        prompts=p.get("prompts") or None, report=lambda pr, m: report(pr, m)))
            report_path = project_output_path(
                settings.DATA_STORAGE_PATH, "evaluations", job_project(job), f"{job.job_id}.json"
            ).resolve()
            report_path.parent.mkdir(parents=True, exist_ok=True)
            mistakes = result.pop("mistakes", None)
            if mistakes is not None:  # every wrong prediction, beside the report (core/features/evaluation/reports.py)
                result["mistakes_total"] = len(mistakes)
                write_mistakes(report_path, mistakes)
            report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            mt = result["metrics"]
            result.update({"success": True, "report_path": str(report_path),
                           "summary": headline(result) if graph
                           else f"perplexity {mt['perplexity']}, token accuracy {mt['token_accuracy']}"})
            c.evaluation_results = mt
            job.result = result
            await self._mark_completed(job, result)
            return result
        except Exception as e:
            logger.error("Evaluation failed: %s", e)
            await self._mark_failed(job, str(e))
            raise
