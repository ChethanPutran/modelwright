"""What a text model answered in an evaluation, in one shape for every kind of text model.

Each evaluator saves ``samples`` in its own words: an encoder-decoder a source and an output, a vision-language model an
image, reference captions and a prediction, a language model a prompt and what it wrote next.
"""

from __future__ import annotations

from typing import Any

SHOWN = 8


def _output(sample: dict[str, Any]) -> dict[str, Any] | None:
    asked = [str(sample[key]) for key in ("image", "source", "prompt") if sample.get(key)]
    answer = next((sample[key] for key in ("output", "prediction", "completion") if key in sample), None)
    if not asked or answer is None:
        return None
    references = sample.get("references") or ([sample["target"]] if sample.get("target") is not None else [])
    expected = [str(r) for r in references]
    correct = sample.get("exact")
    if correct is None and expected:
        correct = str(answer).strip() in [e.strip() for e in expected]
    return {"input": " · ".join(asked), "expected": expected, "output": str(answer), "correct": correct}


def text_outputs(report: dict[str, Any]) -> list[dict[str, Any]]:
    """The report's sample answers as the Evaluation screen shows them; empty for other tasks."""
    found = (_output(sample) for sample in report.get("samples") or [] if isinstance(sample, dict))
    return [output for output in found if output is not None][:SHOWN]


def text_sample_count(report: dict[str, Any]) -> tuple[int, str]:
    """How much a text model was scored on, and in what: tokens, question or caption pairs, or windows of text."""
    metrics = report.get("metrics") or {}
    if "evaluated_tokens" in metrics:
        return int(metrics["evaluated_tokens"]), "tokens"
    if "pairs" in metrics:
        return int(metrics["pairs"]), "pairs"
    return int(metrics.get("evaluated_samples") or 0), "pairs" if report.get("task") == "seq2seq" else "windows"
