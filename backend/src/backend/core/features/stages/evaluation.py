"""Evaluate a model on a dataset: a language model (loss, perplexity, token accuracy, samples), a graph model or a
vision-language model (caption loss, BLEU-4, CIDEr, samples). Or score a file of predictions, with no model."""

import json
import logging
from collections.abc import Callable
from typing import Any

from backend.common.job_models import EvaluationJob
from backend.core.engines.ml.evaluation.assembled_model import evaluate_assembled, is_assembled
from backend.core.engines.ml.evaluation.benchmarks import run_benchmark
from backend.core.engines.ml.evaluation.criteria import check_criteria, describe_failures
from backend.core.engines.ml.evaluation.evaluators import evaluator_for, run_evaluator
from backend.core.engines.ml.evaluation.graph_model import evaluate_graph_model, headline
from backend.core.engines.ml.evaluation.judges import Judging
from backend.core.engines.ml.evaluation.metrics import HEADLINE_METRICS, METRIC_LABELS
from backend.core.engines.ml.evaluation.predictions import score_predictions
from backend.core.engines.ml.evaluation.vlm_model import evaluate_vlm
from backend.core.engines.ml.modalities.text.evaluate import evaluate_language_model
from backend.core.engines.ml.runtime.graph_runtime import is_graph_model
from backend.core.engines.ml.runtime.made_by import made_by_plugin
from backend.core.engines.ml.runtime.vlm_runtime import is_vlm_model
from backend.core.features.evaluation.reports import write_mistakes
from backend.core.features.plugins import ensure_known, ensure_plugins_loaded
from backend.core.pipeline.engine.artifact_resolver import (
    ArtifactResolutionError,
    check_input_path,
    check_input_project,
)
from backend.core.pipeline.engine.handlers.base_handler import BaseHandler
from backend.core.platform.config import settings
from backend.core.tenancy.projects import job_project, project_output_path

logger = logging.getLogger(__name__)


class CriteriaNotMetError(RuntimeError):
    """The model was evaluated, but at least one of the step's pass criteria failed."""


def _may_read(job: EvaluationJob) -> Callable[[str], bool]:
    """The leakage check reads the training data a model's record names: only where the step itself could read."""

    def allowed(path: str) -> bool:
        try:
            check_input_path(path, "training data of the model")
            check_input_project(path, "training data of the model", job_project(job))
        except ArtifactResolutionError as exc:
            logger.info("Leakage check left out: %s", exc)
            return False
        return True

    return allowed


class EvaluationHandler(BaseHandler[EvaluationJob]):
    async def execute(self, job: EvaluationJob) -> dict[str, Any]:
        await self._mark_started(job)
        c = job.config
        may_read = _may_read(job)
        try:
            predictions = c.score_predictions
            judging = Judging(c.judge_model, c.judge_criteria) if c.judge_model else None
            if judging:  # a Hub name passes
                check_input_path(c.judge_model, "config.judge_model")
            if c.benchmark and (predictions or judging):
                raise ValueError("A benchmark runs alone: switch off scoring a predictions file and the judge model")
            if not (c.dataset_path or c.benchmark) or not (c.model_path or predictions):
                raise ValueError("Evaluation needs a model and a dataset: connect upstream steps or set them")
            if not predictions:
                ensure_known(model_path=c.model_path)  # on a pipeline worker: a plugin's model needs its evaluator
            if judging or c.benchmark:
                ensure_plugins_loaded()  # the judge and the benchmarks are a plugin's
            evaluator = None if predictions or c.benchmark else evaluator_for(c.model_path)
            if evaluator is None and (plugin := made_by_plugin(c.model_path)):
                raise ValueError(f"This model was made by the plugin {plugin!r}, which is not installed or enabled")
            built_in = evaluator is None and not predictions and not c.benchmark
            assembled = built_in and is_assembled(c.model_path)
            if assembled:
                built_in = False
                if judging:
                    raise ValueError("A judge model judges a language model's answers or a predictions file")
            graph = built_in and is_graph_model(c.model_path)
            vlm = built_in and not graph and is_vlm_model(c.model_path)
            if judging and not predictions and (evaluator is not None or graph or vlm):
                raise ValueError("A judge model judges a language model's answers or a predictions file")
            if judging and not predictions and not c.prompt_list():
                raise ValueError("A judge model needs sample prompts: the questions whose answers it judges")
            if c.benchmark:
                result: dict[str, Any] = await self._run_with_progress(
                    job, lambda report: run_benchmark(c.benchmark, c.model_path, c.benchmark_limit, c.batch_size,
                                                      lambda pr, m: report(pr, m)))
            elif predictions:
                result = await self._run_with_progress(
                    job, lambda report: score_predictions(c.dataset_path, c.ranking_k,
                                                          report=lambda pr, m: report(pr, m), judging=judging))
            elif evaluator is not None:  # a plugin's evaluator (D27 §5)
                result = await self._run_with_progress(
                    job, lambda report: run_evaluator(evaluator, c.model_path, c.dataset_path,
                                                      lambda pr, m: report(pr, m), may_read))
            elif assembled:
                ensure_plugins_loaded()  # on a pipeline worker: the components are a plugin's
                result = await self._run_with_progress(
                    job, lambda report: evaluate_assembled(
                        c.model_path, c.dataset_path, batch_size=c.batch_size,
                        max_examples=c.max_batches * c.batch_size,
                        report=lambda pr, m: report(pr, m), may_read=may_read))
            elif graph:
                ensure_plugins_loaded()  # on a pipeline worker: the data may be a plugin's
                result = await self._run_with_progress(
                    job, lambda report: evaluate_graph_model(c.model_path, c.dataset_path,
                                                             report=lambda pr, m: report(pr, m), may_read=may_read))
            elif vlm:
                result = await self._run_with_progress(
                    job, lambda report: evaluate_vlm(c.model_path, c.dataset_path, batch_size=c.batch_size,
                                                     max_images=c.max_batches * c.batch_size,
                                                     report=lambda pr, m: report(pr, m)))
            else:
                result = await self._run_with_progress(
                    job, lambda report: evaluate_language_model(
                        c.model_path, c.dataset_path, max_length=c.max_length,
                        batch_size=c.batch_size, max_batches=c.max_batches,
                        prompts=c.prompt_list(), report=lambda pr, m: report(pr, m), may_read=may_read,
                        judging=judging))
            report_path = project_output_path(
                settings.DATA_STORAGE_PATH, "evaluations", job_project(job), f"{job.job_id}.json"
            ).resolve()
            report_path.parent.mkdir(parents=True, exist_ok=True)
            mistakes = result.pop("mistakes", None)
            if mistakes is not None:  # every wrong prediction, beside the report (core/features/evaluation/reports.py)
                result["mistakes_total"] = len(mistakes)
                write_mistakes(report_path, mistakes)
            mt = result["metrics"]
            failed = ""
            if c.criteria:  # pass criteria (core/engines/ml/evaluation/criteria.py), recorded in the report too
                rows = check_criteria(c.criteria, mt)
                result.update({"criteria": rows, "criteria_passed": all(r["passed"] for r in rows)})
                failed = describe_failures(rows, sorted(mt))
            report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            if c.benchmark:
                summary = str(result["summary"])
            elif predictions:
                names = [n for n in HEADLINE_METRICS[result["task"]] if n in mt]
                summary = ", ".join(f"{METRIC_LABELS[n]} {mt[n]}" for n in names) + f" on {mt['evaluated_samples']} rows"
            elif evaluator is not None:
                summary = str(result.get("summary") or ", ".join(f"{k} {v}" for k, v in list(mt.items())[:4]))
            elif assembled:
                summary = ", ".join(f"{k} {v}" for k, v in mt.items())
            elif graph:
                summary = headline(result)
            elif vlm:
                summary = f"BLEU-4 {mt['bleu4']}, CIDEr {mt['cider']}, perplexity {mt['perplexity']} on {mt['images']} images"
            else:
                summary = f"perplexity {mt['perplexity']}, token accuracy {mt['token_accuracy']}"
                if judging:
                    summary += f", judge score {mt['judge_score']}"
            if c.criteria:
                summary += "; criteria met" if not failed else f"; criteria not met: {failed}"
            result.update({"success": True, "report_path": str(report_path), "summary": summary})
            c.evaluation_results = mt
            if failed and c.fail_on_criteria:
                raise CriteriaNotMetError(f"Pass criteria not met: {failed} (report: {report_path})")
            job.result = result
            await self._mark_completed(job, result)
            return result
        except Exception as e:
            logger.error("Evaluation failed: %s", e)
            await self._mark_failed(job, str(e))
            raise
