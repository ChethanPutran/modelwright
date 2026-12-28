"""A text generator that reads a project dataset inside data pipelines (D25 leftovers): its rows become examples to
imitate or the texts to rewrite, and a missing dataset is reported on the step."""

from __future__ import annotations

from typing import Any

import pytest

from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.data_pipelines.rows import StepError
from backend.core.features.data_pipelines.steps.generator import GeneratorStepSettings, run_generator

from .test_engine import context, store  # noqa: F401  (fixture)
from .test_generator_llm_step import FakeModel, _ctx, _entry

LINES = ["text,label"] + [
    f"{t},{label}"
    for t, label in [
        ("charged twice on my invoice", "billing"),
        ("refund never arrived", "billing"),
        ("price differs from the page", "billing"),
        ("app crashes on export", "bug"),
        ("dashboard is blank", "bug"),
        ("sign in fails", "bug"),
        ("add a dark mode", "feature"),
        ("export to spreadsheets please", "feature"),
    ]
]


def _dataset(store: DatasetStore) -> str:
    writer = store.writer("tickets.csv", "default")
    writer.write(("\n".join(LINES) + "\n").encode())
    return str(writer.finish()["id"])


class RewriteModel(FakeModel):
    """Answers a rewriting prompt with one rewrite of each numbered text."""

    def complete(self, system: str, user: str, max_tokens: int, json_schema: dict[str, Any] | None) -> Any:
        import json
        import re

        from backend.core.engines.data_generation.llm.base import Completion

        if "Rewrite each numbered text" not in user:
            return super().complete(system, user, max_tokens, json_schema)
        self.calls.append(user)
        rows = [{"source": int(n), "text": f"again: {t}"} for n, t in re.findall(r"^(\d+)\. (.+)$", user, re.MULTILINE)]
        return Completion(json.dumps({"rows": rows}), 100, 500, "end_turn")


def test_the_step_reads_the_dataset_for_examples(store: DatasetStore) -> None:
    model = FakeModel()
    entry = _entry(examples_dataset_id=_dataset(store), examples_per_request=2, rows_per_request=5)
    result = run_generator(
        "gen", GeneratorStepSettings(generator_id="dg_1", rows=15), [], _ctx(context(store), model, entry)
    )
    assert len(result.rows) == 15
    assert any(
        "charged twice on my invoice" in call or "sign in fails" in call or "add a dark mode" in call
        for call in model.calls
    )


def test_the_step_rewrites_the_datasets_texts_and_keeps_labels(store: DatasetStore) -> None:
    model = RewriteModel()
    entry = _entry(task="paraphrase", examples_dataset_id=_dataset(store), copies_per_row=1, rows_per_request=4)
    result = run_generator(
        "gen", GeneratorStepSettings(generator_id="dg_1", rows=8), [], _ctx(context(store), model, entry)
    )
    labels = {row.fields["text"].removeprefix("again: "): row.fields["label"] for row in result.rows}
    assert len(result.rows) == 8 and set(labels.values()) <= {"billing", "bug", "feature"}
    assert labels.get("sign in fails", "bug") == "bug" and labels.get("add a dark mode", "feature") == "feature"


def test_a_missing_examples_dataset_is_reported_on_the_step(store: DatasetStore) -> None:
    entry = _entry(examples_dataset_id="nodataset00")
    with pytest.raises(StepError):
        run_generator(
            "gen", GeneratorStepSettings(generator_id="dg_1", rows=5), [], _ctx(context(store), FakeModel(), entry)
        )
