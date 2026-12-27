"""Steps for fine-tuning data: a text template, a model that judges two answers (RLAIF) and a pair filter."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from backend.core.engines.datasets.store import DatasetStore
from backend.core.engines.ml.alignment import data
from backend.core.features.data_pipelines.rows import Row, RunContext, StepError
from backend.core.features.data_pipelines.steps import STEPS
from backend.core.features.data_pipelines.steps.preference_steps import PREVIEW_PAIRS

from .test_engine import context, store  # noqa: F401  (a fixture)

ROWS = [
    {"prompt": "2 + 2?", "answer_a": "5", "answer_b": "4"},
    {"prompt": "Sky?", "answer_a": "blue", "answer_b": "green"},
    {"prompt": "Empty?", "answer_a": "", "answer_b": "x"},
]


@pytest.fixture
def ctx(store: DatasetStore) -> RunContext:
    return context(store)


@pytest.fixture
def judge(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """A judge that knows the right answers; returns how many pairs it was asked for."""
    from backend.core.engines.ml.alignment import judge as module

    asked: list[int] = []

    class Fake:
        def __init__(self, source: str, criteria: str, batch_size: int) -> None: ...

        def compare(self, prompts: Sequence[str], first: Sequence[str], second: Sequence[str]) -> list[float]:
            asked.append(len(prompts))
            return [0.9 if a in ("4", "blue") else 0.3 for a in first]

    monkeypatch.setattr(module, "Judge", Fake)
    return asked


def _run(step: str, rows: list[dict[str, Any]], ctx: RunContext, **settings: Any) -> Any:
    spec = STEPS[step]
    assert spec.run is not None
    return spec.run("n", spec.parse("n", settings), [Row(id=str(i), fields=r) for i, r in enumerate(rows)], ctx)


def test_the_template_joins_columns_and_names_a_missing_one(ctx: RunContext) -> None:
    result = _run("text_template", [{"q": "Why?", "a": None}], ctx, template="{q} -> {a}!", column="t")
    assert result.rows[0].fields == {"q": "Why?", "a": None, "t": "Why? -> !"}
    with pytest.raises(StepError, match="'nope'"):
        _run("text_template", [{"q": "Why?"}], ctx, template="{nope}")
    with pytest.raises(StepError, match="in braces"):
        _run("text_template", [{"q": "Why?"}], ctx, template="nothing")


def test_the_judge_writes_pairs_the_preference_methods_read(ctx: RunContext, judge: list[int]) -> None:
    result = _run("judge_preferences", ROWS, ctx)
    fields = [r.fields for r in result.rows]
    assert [(f["chosen"], f["rejected"], f["margin"]) for f in fields] == [("4", "5", 0.4), ("blue", "green", 0.8)]
    assert result.warnings == [("1 rows without both answers were dropped", None)]
    assert data.pairs(fields)[0] == data.Pair("2 + 2?", "4", "5")


def test_a_preview_judges_a_few_and_finding_columns_none(ctx: RunContext, judge: list[int]) -> None:
    many = ROWS[:2] * PREVIEW_PAIRS
    assert len(_run("judge_preferences", many, replace(ctx, sample_rows=50)).rows) == PREVIEW_PAIRS
    assert judge == [PREVIEW_PAIRS]
    columns = _run("judge_preferences", many, replace(ctx, columns_only=True)).rows[0].fields
    assert {"chosen", "rejected", "margin"} <= set(columns) and judge == [PREVIEW_PAIRS]


def test_a_judge_folder_outside_the_input_folders_is_refused(ctx: RunContext, tmp_path: Path) -> None:
    def refuse(path: str) -> Path:
        raise StepError("outside the folders steps may read")

    with pytest.raises(StepError, match="outside") as error:
        _run("judge_preferences", ROWS, replace(ctx, check_path=refuse), model="/etc/model")
    assert error.value.field == "model"


def test_the_filter_drops_pairs_that_teach_nothing(ctx: RunContext) -> None:
    rows = [
        {"chosen": "a", "rejected": "b", "margin": 0.9},
        {"chosen": "a", "rejected": "a", "margin": 0.9},
        {"chosen": "a", "rejected": "b", "margin": 0.1},
        {"chosen": "a" * 9, "rejected": "b", "margin": 0.9},
    ]
    result = _run("filter_preferences", rows, ctx, min_margin=0.5, max_length_ratio=3)
    assert [r.fields for r in result.rows] == rows[:1] and len(result.warnings) == 3
    assert len(_run("filter_preferences", [{"chosen": "a", "rejected": "b"}], ctx).rows) == 1
    with pytest.raises(StepError, match="margin"):
        _run("filter_preferences", [{"chosen": "a", "rejected": "b"}], ctx, min_margin=0.5)
