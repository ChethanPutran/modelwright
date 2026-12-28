"""D25 leftovers of phase 2 and 3 in the engine: examples read from a dataset, the paraphrase task, and the text
fidelity verifier (TF-IDF), with fake models and no network."""

from __future__ import annotations

import json
import re
from typing import Any

import pytest

from backend.core.engines.data_generation import (
    GENERATOR_KINDS,
    GeneratedRecord,
    GenerationContext,
    default_document,
    generate,
    parse,
)
from backend.core.engines.data_generation.kinds.llm_text import LLMTextSettings, estimate
from backend.core.engines.data_generation.llm.base import Completion
from backend.core.engines.data_generation.records import GeneratorError
from backend.core.engines.data_generation.verifiers.text_fidelity import TextFidelitySettings, check_text_fidelity

COUNT = re.compile(r"Write (\d+) different")
LABEL = re.compile(r"whose label is '([\w-]+)'")
NUMBERED = re.compile(r"^(\d+)\. (.+)$", re.MULTILINE)
COPIES = re.compile(r"Rewrite each numbered text (\d+) different")

REAL = [
    {"text": "I was charged twice for my invoice this month", "label": "billing"},
    {"text": "The refund for my cancelled plan never arrived", "label": "billing"},
    {"text": "Invoice total does not match the price on the pricing page", "label": "billing"},
    {"text": "The app crashes every time I open the export screen", "label": "bug"},
    {"text": "Dashboard shows a blank page after the latest update", "label": "bug"},
    {"text": "Sign in fails with an unknown error on my phone", "label": "bug"},
    {"text": "Please add a dark mode to the web dashboard", "label": "feature"},
    {"text": "It would be great to export reports as spreadsheets", "label": "feature"},
]


class FakeModel:
    """Answers a writing prompt with the asked rows and a rewriting prompt with the asked rewrites of each text."""

    def __init__(self, bad_source: bool = False) -> None:
        self.calls: list[str] = []
        self.bad_source = bad_source

    def complete(self, system: str, user: str, max_tokens: int, json_schema: dict[str, object] | None) -> Completion:
        self.calls.append(user)
        if "Rewrite each numbered text" in user:
            copies = int(COPIES.search(user).group(1))  # type: ignore[union-attr]
            rows = [
                {"source": int(n) + (99 if self.bad_source else 0), "text": f"rewritten {k}: {text}"}
                for n, text in NUMBERED.findall(user)
                for k in range(copies)
            ]
        else:
            count = int(COUNT.search(user).group(1))  # type: ignore[union-attr]
            label = (LABEL.search(user) or re.search("()", "")).group(1)  # type: ignore[union-attr]
            rows = [{"text": f"{label} sample {len(self.calls)}.{i}"} for i in range(count)]
        return Completion(json.dumps({"rows": rows}), 100, 500, "end_turn")

    def close(self) -> None:
        pass


def _parsed(**settings: Any) -> Any:
    document = default_document(GENERATOR_KINDS["text.llm"])
    document["settings"].update({"api_key": "secret://K", "concurrency": 1, "requests_per_minute": 600, **settings})
    document["verifiers"] = []
    return parse(document)


def _ctx(model: FakeModel, rows: list[dict[str, Any]] | None = REAL) -> GenerationContext:
    reference = {"real": rows} if rows is not None else {}
    return GenerationContext(seed=5, llm_client=lambda s: model, reference_rows=reference)


def test_examples_come_from_the_dataset_and_prefer_the_cells_label() -> None:
    model = FakeModel()
    result = generate(_parsed(examples_dataset_id="real", examples_per_request=2, rows_per_request=4), 24, _ctx(model))
    assert len(result.records) == 24
    texts = {row["text"]: row["label"] for row in REAL}
    for prompt in model.calls:
        label = LABEL.search(prompt).group(1)  # type: ignore[union-attr]
        shown = [line for line in prompt.splitlines() if line.startswith("- ")]
        assert len(shown) == 2
        for line in shown:  # billing has three real examples, bug three, feature two: all can be matched
            text = line[2:].split(" [label:")[0]
            assert texts[text] == label
    again = FakeModel()
    generate(_parsed(examples_dataset_id="real", examples_per_request=2, rows_per_request=4), 24, _ctx(again))
    assert again.calls == model.calls  # the same seed picks the same examples


def test_a_dataset_that_is_missing_or_has_no_text_is_reported() -> None:
    with pytest.raises(GeneratorError) as missing:
        generate(_parsed(examples_dataset_id="real"), 5, _ctx(FakeModel(), None))
    assert missing.value.field == "settings.examples_dataset_id"
    with pytest.raises(GeneratorError, match="no rows with text"):
        generate(_parsed(examples_dataset_id="real"), 5, _ctx(FakeModel(), [{"other": "x"}]))


def test_instruction_examples_show_prompt_and_response() -> None:
    rows = [{"prompt": f"question {i}", "response": f"answer {i}"} for i in range(5)]
    model = FakeModel()
    generate(_parsed(task="instruction", examples_dataset_id="real", examples_per_request=2), 10, _ctx(model, rows))
    assert any(re.search(r"- question \d -> answer \d", p) for p in model.calls)


def test_paraphrase_rewrites_each_text_and_keeps_its_label() -> None:
    model = FakeModel()
    result = generate(
        _parsed(task="paraphrase", examples_dataset_id="real", copies_per_row=2, rows_per_request=8), 16, _ctx(model)
    )
    assert len(result.records) == 16 and len(model.calls) == 2  # 4 texts x 2 rewrites per request
    by_text = {row["text"]: row["label"] for row in REAL}
    for record in result.records:
        source = record.fields["text"].split(": ", 1)[1]
        assert record.fields["label"] == by_text[source] and record.fields["text"] != source
    assert model.calls[0].count("\n1. ") == 1 and "Examples of real data" not in model.calls[0]
    assert _parsed(task="paraphrase", examples_dataset_id="real").settings.columns() == ["text", "label"]


def test_paraphrase_rejects_rewrites_of_unknown_sources_and_needs_a_dataset() -> None:
    result = generate(
        _parsed(task="paraphrase", examples_dataset_id="real", copies_per_row=1, rows_per_request=4),
        4,
        _ctx(FakeModel(bad_source=True)),
    )
    assert result.records == [] and result.funnel()["dropped"].get("generator:bad_row", 0) >= 4
    with pytest.raises(ValueError, match="examples_dataset_id"):
        LLMTextSettings(task="paraphrase")


def test_the_estimate_counts_rewrite_requests_and_dataset_examples() -> None:
    base = LLMTextSettings()
    rewrite = LLMTextSettings(task="paraphrase", examples_dataset_id="real", copies_per_row=2, rows_per_request=10)
    assert estimate(rewrite, 100)["requests"] == 10  # 5 texts x 2 copies = 10 rows a request
    assert (
        estimate(LLMTextSettings(examples_dataset_id="real"), 100)["input_tokens"] > estimate(base, 100)["input_tokens"]
    )


def _records(texts: list[str]) -> list[GeneratedRecord]:
    return [GeneratedRecord({"text": t}) for t in texts]


def _real_texts() -> list[dict[str, Any]]:
    topics = ["billing", "login", "export", "dashboard", "mobile", "invoice", "refund", "upgrade"]
    return [
        {"text": f"my {topics[i % 8]} problem number {i} needs attention from the support team"} for i in range(200)
    ]


def test_text_fidelity_drops_copies_and_reports_closeness() -> None:
    real = _real_texts()
    ctx = GenerationContext(seed=1, reference_rows={"real": real})
    novel = [f"completely different sentence about gardening tools and soil {i}" for i in range(30)]
    copies = [real[0]["text"], real[1]["text"].upper() + "  "]  # a copy ignoring case and spacing
    result = check_text_fidelity(_records(novel + copies), TextFidelitySettings(dataset_id="real"), ctx)
    assert len(result.kept) == 30 and result.dropped == {"copy_of_real": 2}
    m = result.metrics
    assert m["copies"] == 2 and m["generated"]["median"] < m["real_held_out"]["median"]
    assert (
        0 <= m["vocabulary_in_real"] < 0.9
        and m["lengths"]["real"]["mean_words"] > m["lengths"]["generated"]["mean_words"] - 5
    )


def test_text_fidelity_can_drop_texts_that_are_too_close_and_keeps_copies_when_asked() -> None:
    real = _real_texts()
    ctx = GenerationContext(seed=1, reference_rows={"real": real})
    near = real[5]["text"] + " please"
    records = _records([near, "gardening soil and tools are unrelated to billing", real[6]["text"]])
    result = check_text_fidelity(
        records, TextFidelitySettings(dataset_id="real", max_similarity=0.8, drop_copies=False), ctx
    )
    assert [r.fields["text"] for r in result.kept] == ["gardening soil and tools are unrelated to billing"]
    assert result.dropped == {
        "too_similar_to_real": 2
    }  # the near copy and the exact one; copies are not dropped as such
    assert result.dropped.get("copy_of_real", 0) == 0


def test_text_fidelity_reports_a_missing_dataset_and_too_few_texts() -> None:
    with pytest.raises(GeneratorError):
        check_text_fidelity(_records(["a"]), TextFidelitySettings(), GenerationContext(seed=1))
    with pytest.raises(GeneratorError, match="no texts"):
        check_text_fidelity(
            _records(["a"]),
            TextFidelitySettings(dataset_id="r"),
            GenerationContext(seed=1, reference_rows={"r": [{"x": 1}]}),
        )
    small = GenerationContext(seed=1, reference_rows={"r": [{"text": "one"}, {"text": "two"}]})
    result = check_text_fidelity(_records(["one", "three"]), TextFidelitySettings(dataset_id="r"), small)
    assert len(result.kept) == 1 and "Too few" in result.metrics["note"]
