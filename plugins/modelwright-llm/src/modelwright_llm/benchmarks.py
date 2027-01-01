"""Language-model benchmarks, run by EleutherAI's ``lm-eval``. The questions are downloaded from the Hugging Face Hub the
first time a suite is used."""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from backend.core.engines.ml.evaluation.benchmarks import Benchmark, BenchmarkError
from backend.core.engines.ml.modalities.text.evaluate import load_model_any

logger = logging.getLogger(__name__)

# id, label, the lm-eval task, its headline measure (as lm-eval names it)
SUITES = (
    ("gsm8k", "GSM8K (grade-school maths)", "gsm8k", "exact_match,flexible-extract"),
    ("mmlu", "MMLU (knowledge across 57 subjects)", "mmlu", "acc,none"),
    ("arc_easy", "ARC Easy (science questions)", "arc_easy", "acc,none"),
    ("arc_challenge", "ARC Challenge (harder science questions)", "arc_challenge", "acc,none"),
    ("hellaswag", "HellaSwag (finish the sentence)", "hellaswag", "acc,none"),
    ("piqa", "PIQA (physical common sense)", "piqa", "acc,none"),
    ("winogrande", "WinoGrande (who is meant)", "winogrande", "acc,none"),
    ("boolq", "BoolQ (yes or no about a passage)", "boolq", "acc,none"),
    ("openbookqa", "OpenBookQA (science facts)", "openbookqa", "acc,none"),
    ("truthfulqa", "TruthfulQA (avoiding common falsehoods)", "truthfulqa_mc1", "acc,none"),
)
REPORT_EVERY = 20  # forward passes between progress reports, each of which also lets a stopped step end


def _metric_name(key: str) -> str:
    """``exact_match,strict-match`` -> ``exact_match_strict_match``; ``acc,none`` -> ``acc``."""
    name, _, filtered = key.partition(",")
    return name if filtered in ("", "none") else f"{name}_{filtered}".replace("-", "_")


def run_lm_eval(
    task: str,
    headline: str,
    model_path: str,
    limit: int,
    batch_size: int,
    report: Callable[[float, str], None],
    include_path: Path | None = None,
) -> dict[str, float]:
    import torch
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager

    report(5, f"Loading model {model_path}")
    model, tok, _ = load_model_any(model_path)
    if "MaskedLM" in type(model).__name__:
        raise BenchmarkError("Benchmarks need a model that writes text (GPT-style), not a masked one")
    if torch.cuda.is_available() and next(model.parameters(), None) is not None:
        model = model.to("cuda")
    device = str(next((p.device for p in model.parameters()), torch.device("cpu")))
    calls = {"n": 0}

    def beat(*_: Any) -> None:
        calls["n"] += 1
        if calls["n"] % REPORT_EVERY == 0:
            report(50, f"Answering the {task} questions ({calls['n']} passes)")

    hook = model.register_forward_pre_hook(beat)
    try:
        report(15, f"Reading the {task} questions")
        found = simple_evaluate(
            model=HFLM(pretrained=model, tokenizer=tok, batch_size=batch_size, device=device),
            tasks=[task],
            task_manager=TaskManager(include_path=include_path) if include_path else None,
            limit=limit or None,
            bootstrap_iters=0,
            log_samples=False,
        )
    except (OSError, RuntimeError, ValueError, KeyError) as exc:  # no questions (offline), or the model cannot answer
        logger.warning("Benchmark %s failed", task, exc_info=True)
        raise BenchmarkError(f"The {task} benchmark could not be run: {exc}") from exc
    finally:
        hook.remove()
    results = (found or {}).get("results", {}).get(task, {})
    metrics = {
        _metric_name(key): round(float(value), 6)
        for key, value in results.items()
        if isinstance(value, (int, float)) and "_stderr" not in key and "," in key
    }
    if _metric_name(headline) not in metrics:
        raise BenchmarkError(f"The {task} benchmark reported no {_metric_name(headline)}")
    return {"benchmark_score": metrics[_metric_name(headline)], **metrics}


BENCHMARKS = tuple(
    Benchmark(id=i, label=label, run=partial(run_lm_eval, task, metric)) for i, label, task, metric in SUITES
)
