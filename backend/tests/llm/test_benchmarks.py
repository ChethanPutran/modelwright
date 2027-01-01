"""Benchmarks in the Evaluation step. The published suites are downloads, so a task over a local file stands in."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from ml.test_judge_evaluation import _tiny_language_model
from modelwright_llm.benchmarks import run_lm_eval

from backend.core.engines.ml.evaluation.benchmarks import BENCHMARKS, Benchmark, BenchmarkError, run_benchmark

TASK = """
task: local_choice
dataset_path: json
dataset_kwargs:
  data_files:
    test: {data}
test_split: test
output_type: multiple_choice
doc_to_text: "{{{{question}}}}"
doc_to_choice: "{{{{choices}}}}"
doc_to_target: answer
metric_list:
  - metric: acc
"""


def test_a_task_runs_on_a_language_model(tmp_path: Path) -> None:
    tiny, _ = _tiny_language_model(tmp_path)
    data = tmp_path / "questions.jsonl"
    row = {"question": "the cat", "choices": ["good", "bad"], "answer": 0}
    data.write_text("\n".join([json.dumps(row)] * 4), encoding="utf-8")
    (tmp_path / "local_choice.yaml").write_text(TASK.format(data=data), encoding="utf-8")
    seen: list[str] = []

    metrics = run_lm_eval("local_choice", "acc,none", tiny, 0, 2, lambda p, m: seen.append(m), include_path=tmp_path)

    assert 0 <= metrics["benchmark_score"] == metrics["acc"] <= 1
    assert seen


def test_the_plugin_brings_the_suites_and_their_results_read_like_other_reports() -> None:
    assert {"gsm8k", "mmlu", "hellaswag"} <= set(BENCHMARKS)
    BENCHMARKS.register(
        "fake", Benchmark("fake", "Fake suite", lambda model, limit, batch, report: {"benchmark_score": 0.5})
    )
    try:
        result = run_benchmark("fake", "some/model", 10, 2, lambda p, m: None)
    finally:
        BENCHMARKS.unregister("fake")
    assert result["summary"] == "Fake suite: 0.5 on the first 10" and result["task"] == "benchmark"
    with pytest.raises(BenchmarkError, match="No benchmark"):
        run_benchmark("nothing", "some/model", 0, 2, lambda p, m: None)
