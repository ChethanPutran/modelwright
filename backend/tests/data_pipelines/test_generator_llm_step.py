"""A generator that calls a model inside data pipelines (D25 phase 2): secrets, cost cap, progress, small previews,
column lookups that make no request, decontamination against a project dataset, and the build's secrets."""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Any

import pytest

from backend.core.engines.data_generation import DEFAULT_PREVIEW_ROWS, GENERATOR_KINDS, default_document
from backend.core.engines.data_generation.llm.base import Completion
from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.data_pipelines import build as build_module
from backend.core.features.data_pipelines.build import generation_cost
from backend.core.features.data_pipelines.generator_refs import calls_model, referenced_secrets
from backend.core.features.data_pipelines.rows import RunContext, StepError
from backend.core.features.data_pipelines.steps.generator import GeneratorStepSettings, generator_key, run_generator
from backend.core.tenancy.secrets import runtime

from .test_engine import context, store  # noqa: F401  (fixture)

COUNT = re.compile(r"Write (\d+) different")
LABEL = re.compile(r"whose label is '([\w-]+)'")


class FakeModel:
    """Answers each prompt with the asked number of rows, labelled as asked."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def complete(self, system: str, user: str, max_tokens: int, json_schema: dict[str, object] | None) -> Completion:
        self.calls.append(user)
        count = int(COUNT.search(user).group(1))  # type: ignore[union-attr]
        match = LABEL.search(user)
        label = match.group(1) if match else ""
        rows = [{"text": f"{label} example {len(self.calls)}.{i} about something"} for i in range(count)]
        return Completion(json.dumps({"rows": rows}), 100, 500, "end_turn")

    def close(self) -> None:
        pass


def _entry(**settings: Any) -> dict[str, Any]:
    document = default_document(GENERATOR_KINDS["text.llm"])
    document["settings"].update(
        {"api_key": "secret://ANTHROPIC_KEY", "concurrency": 1, "requests_per_minute": 600, **settings}
    )
    return {"name": "support", "revision": 1, "document": document, "latest_dataset_id": None}


def _ctx(ctx: RunContext, model: FakeModel, entry: dict[str, Any], **changes: Any) -> RunContext:
    return dataclasses.replace(
        ctx,
        generators={generator_key("dg_1", 0): entry},
        secrets={"ANTHROPIC_KEY": "k"},
        llm_client=lambda s: model,
        **changes,
    )


def test_the_step_generates_with_the_model_and_reports_cost_and_progress(store: DatasetStore) -> None:
    model = FakeModel()
    progress: list[tuple[str, float, str]] = []
    ctx = _ctx(context(store), model, _entry(rows_per_request=10), progress=lambda *a: progress.append(a))
    result = run_generator("gen", GeneratorStepSettings(generator_id="dg_1", rows=30), [], ctx)
    assert len(result.rows) == 30 and {r.variant for r in result.rows} == {"synthetic"}
    generation = result.metrics["generation"]  # type: ignore[index]
    assert generation["requests"] == 3 and generation["cost"] > 0 and generation["model"] == "claude-opus-5-6"
    assert progress[-1][0] == "gen" and progress[-1][1] == 1.0 and "30 of 30" in progress[-1][2]
    assert generation_cost({"gen": {"metrics": result.metrics}, "out": {"metrics": None}}) == generation["cost"]
    assert generation_cost({"out": {"metrics": None}}) is None


def test_the_step_cost_cap_and_preview_size(store: DatasetStore) -> None:
    entry = _entry(rows_per_request=2, max_tokens=1000, price_input=1.0, price_output=1.0, max_cost=100.0)
    capped = run_generator(
        "gen",
        GeneratorStepSettings(generator_id="dg_1", rows=40, max_cost=0.003),
        [],
        _ctx(context(store), FakeModel(), entry),
    )
    assert capped.metrics["generation"]["stopped"] == "cost_cap" and len(capped.rows) < 40  # type: ignore[index]
    preview = FakeModel()
    sampled = run_generator(
        "gen",
        GeneratorStepSettings(generator_id="dg_1", rows=500),
        [],
        _ctx(context(store, sample_rows=200), preview, entry),
    )
    # A preview of a paid model stays small (counted before the verifiers, which drop the fake's near-duplicates).
    assert sampled.metrics["funnel"]["generated"] == DEFAULT_PREVIEW_ROWS  # type: ignore[index]


def test_a_column_lookup_calls_no_model(store: DatasetStore) -> None:
    model = FakeModel()
    ctx = _ctx(context(store, sample_rows=5), model, _entry(task="instruction"), columns_only=True)
    result = run_generator("gen", GeneratorStepSettings(generator_id="dg_1"), [], ctx)
    assert model.calls == [] and set(result.rows[0].fields) == {"prompt", "response"}


def test_a_secret_that_could_not_be_read_fails_the_step_with_the_reason(store: DatasetStore) -> None:
    ctx = dataclasses.replace(
        context(store),
        generators={generator_key("dg_1", 0): _entry()},
        secret_errors={"ANTHROPIC_KEY": "not allowed for the data_pipeline stage"},
    )
    with pytest.raises(StepError, match="not allowed for the data_pipeline stage") as caught:
        run_generator("gen", GeneratorStepSettings(generator_id="dg_1"), [], ctx)
    assert caught.value.field == "generator_id"


def test_decontamination_reads_the_whole_evaluation_dataset(store: DatasetStore, tmp_path: Path) -> None:
    eval_rows = "text,label\n" + "".join(f"unrelated sentence number {i} here,bug\n" for i in range(300))
    eval_rows += "bug example 1.0 about something,bug\n"
    writer = store.writer("eval.csv", "default")
    writer.write(eval_rows.encode())
    eval_id = str(writer.finish()["id"])
    entry = _entry(rows_per_request=5)
    entry["document"]["verifiers"].append(
        {"id": "decontaminate", "settings": {"dataset_id": eval_id, "reference_column": "text", "ngram": 4}}
    )
    ctx = _ctx(context(store, sample_rows=10), FakeModel(), entry)
    result = run_generator("gen", GeneratorStepSettings(generator_id="dg_1"), [], ctx)
    verifier = result.metrics["verifiers"]["decontaminate"]  # type: ignore[index]
    assert verifier["reference_rows"] == 301  # every row, although the preview samples 10
    assert result.metrics["funnel"]["dropped"].get("decontaminate:overlaps_eval_set", 0) >= 1  # type: ignore[index]


def test_referenced_secrets_and_model_kinds_are_found() -> None:
    generators = {"dg_1@0": _entry(), "dg_2@0": {"document": default_document(GENERATOR_KINDS["text.template"])}}
    assert referenced_secrets(generators) == ["ANTHROPIC_KEY"]
    assert calls_model(generators) and not calls_model({"dg_2@0": generators["dg_2@0"]})


def test_the_build_reads_the_secrets_with_secrets_resolved_for_its_step() -> None:
    config = type("Config", (), {"generators": {"dg_1@0": _entry()}})()
    token = runtime._step_secrets.set({"ANTHROPIC_KEY": "from-the-store"})
    try:
        values, reasons = build_module._generator_secrets(config)  # type: ignore[arg-type]
    finally:
        runtime._step_secrets.reset(token)
    assert values == {"ANTHROPIC_KEY": "from-the-store"} and reasons == {}
    values, reasons = build_module._generator_secrets(config)  # type: ignore[arg-type]
    assert values == {} and "did not reference" in reasons["ANTHROPIC_KEY"]
