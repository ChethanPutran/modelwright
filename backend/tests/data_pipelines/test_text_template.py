"""The step that joins columns into one text."""

from __future__ import annotations

from typing import Any

import pytest

from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.data_pipelines.rows import Row, RunContext, StepError
from backend.core.features.data_pipelines.steps import STEPS

from .test_engine import context, store  # noqa: F401  (a fixture)


@pytest.fixture
def ctx(store: DatasetStore) -> RunContext:
    return context(store)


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
