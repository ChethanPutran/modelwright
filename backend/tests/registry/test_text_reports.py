"""Evaluation reports of text models: their scores, what they were counted on and their sample answers (ISS-0625)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, cast

import pytest

from backend.api.schemas.evaluation import EvaluationReport
from backend.core.features.evaluation.reports import EvaluationReports
from backend.core.features.registry.store import RegistryStore
from backend.core.features.reports.evaluation_pdf import render_evaluation_report
from backend.core.pipeline.engine.run_store import RunStore

SEQ2SEQ = {
    "task": "seq2seq",
    "metrics": {"loss": 0.1, "perplexity": 1.1, "token_accuracy": 0.98, "bleu": 0.9, "exact_match": 0.8},
    "samples": [
        {"source": "3 May 2024", "target": "2024-05-03", "output": "2024-05-08", "exact": False},
        {"source": "4 May 2024", "target": "2024-05-04", "output": "2024-05-04", "exact": True},
    ],
}
SEQ2SEQ["metrics"]["evaluated_samples"] = 400  # type: ignore[index]
CAPTIONS = {
    "metrics": {"loss": 1.0, "perplexity": 2.7, "bleu4": 0.4, "cider": 0.9, "exact_match": 0.5, "pairs": 12},
    "samples": [
        {
            "image": "a.png",
            "prompt": "What is it?",
            "references": ["a cat", "one cat"],
            "prediction": "a dog",
            "exact": False,
        }
    ],
}
LANGUAGE = {
    "task": "language_modeling",
    "metrics": {"loss": 1.0, "perplexity": 2.7, "token_accuracy": 0.6, "evaluated_samples": 30},
    "samples": [{"prompt": "Once", "completion": " upon a time", "text": "Once upon a time", "tokens": 3}],
}
TOKENS = {
    "metrics": {"loss": 1.0, "perplexity": 2.7, "evaluated_tokens": 5000},
    "samples": [{"prompt": "a", "output": "a b"}],
}


class _Runs:
    def __init__(self, report: Path) -> None:
        self.report = report

    async def steps(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        when = "2026-12-27T10:00:00Z"
        outputs = {"report_path": str(self.report)}
        return [{"job_id": "j1", "execution_id": "e1", "status": "completed", "outputs": outputs, "ended_at": when}]


def _report(tmp_path: Path, content: dict[str, Any]) -> dict[str, Any]:
    path = tmp_path / "j1.json"
    path.write_text(json.dumps({**content, "dataset_path": "/data/pairs.jsonl", "split": "validation"}))
    reports = EvaluationReports(cast(RunStore, _Runs(path)), cast(RegistryStore, None))
    found = asyncio.run(reports.get("default", "j1"))
    EvaluationReport.model_validate(found)
    return found


@pytest.mark.parametrize(
    ("content", "count", "tiles"),
    [
        (SEQ2SEQ, (400, "pairs"), ["exact_match", "bleu", "perplexity", "token_accuracy", "loss"]),
        (CAPTIONS, (12, "pairs"), ["exact_match", "bleu4", "cider", "perplexity", "loss"]),
        (LANGUAGE, (30, "windows"), ["perplexity", "token_accuracy", "loss"]),
        (TOKENS, (5000, "tokens"), ["perplexity", "loss"]),
    ],
)
def test_scores_and_counts(tmp_path: Path, content: dict[str, Any], count: tuple[int, str], tiles: list[str]) -> None:
    found = _report(tmp_path, content)
    assert (found["summary"]["samples"], found["summary"]["sample_unit"]) == count
    assert [t["key"] for t in found["tiles"]] == tiles
    assert all(t["higher_is_better"] == (t["key"] not in ("perplexity", "loss")) for t in found["tiles"])


def test_answers_stand_beside_the_expected_ones(tmp_path: Path) -> None:
    wrong, right = _report(tmp_path, SEQ2SEQ)["text_outputs"]
    assert wrong == {"input": "3 May 2024", "expected": ["2024-05-03"], "output": "2024-05-08", "correct": False}
    assert right["correct"] is True
    [caption] = _report(tmp_path, CAPTIONS)["text_outputs"]
    assert caption["input"] == "a.png · What is it?" and caption["expected"] == ["a cat", "one cat"]
    [story] = _report(tmp_path, LANGUAGE)["text_outputs"]
    assert story == {"input": "Once", "expected": [], "output": " upon a time", "correct": None}


def test_a_classifier_has_no_text_outputs_and_the_pdf_prints_them(tmp_path: Path) -> None:
    classifier = {"task": "classification", "metrics": {"accuracy": 1.0}, "samples": [{"target": "a", "label": "a"}]}
    assert _report(tmp_path, classifier)["text_outputs"] == []
    assert render_evaluation_report(_report(tmp_path, SEQ2SEQ)).startswith(b"%PDF")
