"""One way to evaluate a saved model (D29 §6): each format says which folders it takes, runs them and sums up the
result. The Evaluation step asks ``format_of`` and does the same with every answer."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from backend.core.engines.ml.evaluation.assembled_model import evaluate_assembled, is_assembled
from backend.core.engines.ml.evaluation.graph_model import evaluate_graph_model, headline
from backend.core.engines.ml.evaluation.judges import Judging
from backend.core.engines.ml.evaluation.vlm_model import evaluate_vlm
from backend.core.engines.ml.modalities.text.evaluate import evaluate_language_model
from backend.core.engines.ml.runtime.graph_runtime import is_graph_model
from backend.core.engines.ml.runtime.vlm_runtime import is_vlm_model


@dataclass(frozen=True)
class EvaluationRequest:
    """What an evaluation is asked for. A format reads the fields it has a use for."""

    model_path: str
    dataset_path: str
    batch_size: int
    max_batches: int
    max_length: int
    prompts: list[str] | None
    report: Callable[[float, str], None]
    may_read: Callable[[str], bool]
    judging: Judging | None = None


@dataclass(frozen=True)
class ModelFormat:
    """A kind of saved model. ``judged``: a judge model can score its answers. ``plugin_parts``: its data or components
    may be a plugin's, so a pipeline worker loads the plugins first."""

    id: str
    accepts: Callable[[str], bool]
    evaluate: Callable[[EvaluationRequest], dict[str, Any]]
    summary: Callable[[dict[str, Any]], str]
    judged: bool = False
    plugin_parts: bool = False


def _assembled(request: EvaluationRequest) -> dict[str, Any]:
    return evaluate_assembled(
        request.model_path,
        request.dataset_path,
        batch_size=request.batch_size,
        max_examples=request.max_batches * request.batch_size,
        report=request.report,
        may_read=request.may_read,
    )


def _graph(request: EvaluationRequest) -> dict[str, Any]:
    return evaluate_graph_model(
        request.model_path, request.dataset_path, report=request.report, may_read=request.may_read
    )


def _vision_language(request: EvaluationRequest) -> dict[str, Any]:
    return evaluate_vlm(
        request.model_path,
        request.dataset_path,
        batch_size=request.batch_size,
        max_images=request.max_batches * request.batch_size,
        report=request.report,
    )


def _language(request: EvaluationRequest) -> dict[str, Any]:
    return evaluate_language_model(
        request.model_path,
        request.dataset_path,
        max_length=request.max_length,
        batch_size=request.batch_size,
        max_batches=request.max_batches,
        prompts=request.prompts,
        report=request.report,
        may_read=request.may_read,
        judging=request.judging,
    )


def _assembled_summary(result: dict[str, Any]) -> str:
    return ", ".join(f"{name} {value}" for name, value in result["metrics"].items())


def _vision_language_summary(result: dict[str, Any]) -> str:
    metrics = result["metrics"]
    return (
        f"BLEU-4 {metrics['bleu4']}, CIDEr {metrics['cider']}, perplexity {metrics['perplexity']} "
        f"on {metrics['images']} images"
    )


def _language_summary(result: dict[str, Any]) -> str:
    metrics = result["metrics"]
    summary = f"perplexity {metrics['perplexity']}, token accuracy {metrics['token_accuracy']}"
    return f"{summary}, judge score {metrics['judge_score']}" if "judge_score" in metrics else summary


# In the order they are asked. The last takes any folder: a language model is recognised when it is loaded.
FORMATS = (
    ModelFormat("components", is_assembled, _assembled, _assembled_summary, plugin_parts=True),
    ModelFormat("graph", is_graph_model, _graph, headline, plugin_parts=True),
    ModelFormat("vision-language", is_vlm_model, _vision_language, _vision_language_summary),
    ModelFormat("language", lambda model_path: True, _language, _language_summary, judged=True),
)


def format_of(model_path: str) -> ModelFormat:
    return next(f for f in FORMATS if f.accepts(model_path))
