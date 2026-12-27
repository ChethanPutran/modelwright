"""ISS-0248: stopping a build also stops a pandas step on a large table, while its rows are turned back."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.core.features.data_pipelines import pandas_bridge
from backend.core.features.data_pipelines.rows import Row, RunContext, RunStopped
from backend.core.features.data_pipelines.runners import run_pandas
from backend.core.features.data_pipelines.steps.table_steps import STEPS, DedupeSettings

DEDUPE = next(step for step in STEPS if step.id == "dedupe_rows")


def _rows(count: int) -> list[Row]:
    return [Row(str(i), {"n": i // 2, "text": None if i % 5 else "x"}) for i in range(count)]


def test_a_stop_during_a_large_pandas_step_ends_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pandas_bridge, "BATCH_ROWS", 10)
    calls = 0

    def checkpoint() -> None:
        nonlocal calls
        calls += 1
        if calls == 4:  # the user presses Stop after the step itself, in the third batch of its rows
            raise RunStopped("stopped")

    with pytest.raises(RunStopped):
        run_pandas(DEDUPE, "d", DedupeSettings(columns="n"), _rows(100), RunContext("p", Path, Path, checkpoint))
    assert calls == 4  # 50 rows are left after the step, so five batches would have followed


def test_batches_give_the_same_rows_as_one_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    context = RunContext("p", Path, Path)
    whole = run_pandas(DEDUPE, "d", DedupeSettings(columns="n"), _rows(101), context)
    monkeypatch.setattr(pandas_bridge, "BATCH_ROWS", 7)
    batched = run_pandas(DEDUPE, "d", DedupeSettings(columns="n"), _rows(101), context)
    assert whole is not None and batched is not None
    assert batched.rows == whole.rows and len(whole.rows) == 51
