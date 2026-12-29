"""The text verifiers of D25 phase 2: refusals and boilerplate, near-duplicates and decontamination."""

from __future__ import annotations

import pytest

from backend.core.engines.data_generation import GENERATOR_KINDS, GeneratedRecord, GenerationContext, default_document
from backend.core.engines.data_generation.records import GeneratorError
from backend.core.engines.data_generation.verifiers.text_checks import (
    DecontaminationSettings,
    NearDuplicateSettings,
    RefusalSettings,
    check_decontamination,
    check_near_duplicates,
    check_refusal,
)


def _rows(*texts: str, column: str = "text") -> list[GeneratedRecord]:
    return [GeneratedRecord({column: t}) for t in texts]


def test_refusals_and_boilerplate_are_dropped_in_any_text_column() -> None:
    rows = _rows("As an AI language model, I cannot.", "My invoice is wrong.") + _rows(
        "I'm sorry, but I can't help with that.", column="response"
    )
    result = check_refusal(rows, RefusalSettings(), GenerationContext(seed=0))
    assert [r.fields for r in result.kept] == [{"text": "My invoice is wrong."}]
    assert result.dropped == {"refusal_or_boilerplate": 2}
    custom = check_refusal(rows, RefusalSettings(phrases=["invoice"]), GenerationContext(seed=0))
    assert len(custom.kept) == 2


def test_near_duplicates_keep_the_first_of_each_group() -> None:
    rows = _rows(
        "The export button does nothing when I click it on the reports page",
        "The export button does nothing when I click it on the reports page!",
        "the EXPORT button does nothing when i click it on the reports page.",
        "I was charged twice for the team plan this month",
        "",
    )
    result = check_near_duplicates(rows, NearDuplicateSettings(), GenerationContext(seed=0))
    assert [r.fields["text"] for r in result.kept] == [rows[0].fields["text"], rows[3].fields["text"], ""]
    assert result.dropped == {"near_duplicate": 2}
    loose = check_near_duplicates(
        rows[:2] + _rows("The export button fails on the dashboard page today"),
        NearDuplicateSettings(threshold=0.95),
        GenerationContext(seed=0),
    )
    assert len(loose.kept) == 2


def test_decontamination_drops_rows_sharing_a_run_of_words_with_the_eval_set() -> None:
    ctx = GenerationContext(seed=0)
    ctx.references[("ds_eval", "text")] = ["Please refund the duplicate charge on my card from last Tuesday"]
    rows = _rows(
        "Hi, please refund the duplicate charge on my card from last Tuesday, thanks",
        "Please refund me",
        "A duplicate charge appeared on my account",
    )
    result = check_decontamination(rows, DecontaminationSettings(dataset_id="ds_eval", ngram=6), ctx)
    assert [r.fields["text"] for r in result.kept] == ["Please refund me", "A duplicate charge appeared on my account"]
    assert result.dropped == {"overlaps_eval_set": 1} and result.metrics["reference_rows"] == 1
    with pytest.raises(GeneratorError) as unset:
        check_decontamination(rows, DecontaminationSettings(), ctx)
    assert unset.value.field == "dataset_id"
    with pytest.raises(GeneratorError, match="were not loaded"):
        check_decontamination(rows, DecontaminationSettings(dataset_id="other"), ctx)


def test_new_text_generators_get_the_text_verifiers_but_not_decontamination() -> None:
    chain = [step["id"] for step in default_document(GENERATOR_KINDS["text.template"])["verifiers"]]
    assert chain == ["validity", "dedup", "balance", "refusal", "near_dedup"]
    tabular = [step["id"] for step in default_document(GENERATOR_KINDS["tabular.classification"])["verifiers"]]
    assert "refusal" not in tabular
