"""Standard benchmark suites for language models. Plugins add them (D27 §5, kind ``evaluator``); the Language-model
tuning plugin brings the ones built so far, run through ``lm-eval``.

A benchmark carries its own questions, so the Evaluation step needs only a model. ``benchmark_score`` is the suite's
headline measure (higher is better); a limit smaller than the suite gives an estimate that is not comparable with
published scores.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from backend.core.engines.ml.registry import Registry


class BenchmarkError(ValueError):
    """The benchmark cannot be run on this model."""


@dataclass(frozen=True)
class Benchmark:
    """``run(model_path, limit, batch_size, report)`` returns the metrics, ``benchmark_score`` among them;
    ``limit`` 0 is the whole suite."""

    id: str
    label: str
    run: Callable[[str, int, int, Callable[[float, str], None]], dict[str, float]]


BENCHMARKS: Registry[Benchmark] = Registry("benchmark")


def run_benchmark(
    name: str, model_path: str, limit: int, batch_size: int, report: Callable[[float, str], None]
) -> dict[str, object]:
    """The benchmark's result, in the shape of the other evaluations'."""
    if name not in list(BENCHMARKS):
        raise BenchmarkError(f"No benchmark {name!r}: benchmarks come with the Language-model tuning plugin")
    benchmark = BENCHMARKS.get(name)
    metrics = benchmark.run(model_path, limit, batch_size, report)
    return {
        "task": "benchmark",
        "learning_task": "benchmark",
        "sample_unit": "questions",
        "samples": [],
        "classes": [],
        "model_path": model_path,
        "dataset_path": "",
        "split": f"first {limit} questions" if limit else "all",
        "benchmark": benchmark.id,
        "metrics": metrics,
        "summary": f"{benchmark.label}: {metrics['benchmark_score']}" + (f" on the first {limit}" if limit else ""),
    }
