"""The Evaluation step's sample prompts, batch limit, sequence length and batch size reach the evaluator (ISS-0504, ISS-0510)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from backend.common.job_models import EvaluationJob
from backend.core.engines.ml.evaluation.config import EvaluationConfig
from backend.core.pipeline.engine.job_builder import build_job
from backend.core.pipeline.engine.stage_catalog import stage_catalog


def test_the_step_settings_survive_the_job_builder() -> None:
    job = build_job("evaluation", {"prompts": "Volcanoes are\n\n  The sea ", "max_batches": 7})
    assert isinstance(job, EvaluationJob)
    assert job.config.max_batches == 7
    assert job.config.prompt_list() == ["Volcanoes are", "The sea"]
    assert EvaluationConfig().prompt_list() is None


def test_the_limits_are_bounded() -> None:
    for key in ("max_batches", "max_length", "batch_size"):
        with pytest.raises(ValueError, match=key):
            build_job("evaluation", {key: 0})


@pytest.mark.asyncio
async def test_the_handler_passes_them_to_the_language_model_evaluator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.engines.ml.evaluation import formats
    from backend.core.features.stages import evaluation
    from backend.core.platform.config import settings

    monkeypatch.setattr(settings, "DATA_STORAGE_PATH", tmp_path / "data")
    seen: dict[str, Any] = {}

    def fake(model_path: str, dataset_path: str, **kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return {"metrics": {"perplexity": 3.0, "token_accuracy": 0.5}}

    monkeypatch.setattr(formats, "evaluate_language_model", fake)
    job = build_job(
        "evaluation", {"prompts": "Once upon\nIn a", "max_batches": 3, "max_length": 256, "batch_size": 4}
    )
    assert isinstance(job, EvaluationJob)
    job.config.model_path = str(tmp_path / "lm")
    job.config.dataset_path = str(tmp_path / "d.jsonl")
    await evaluation.EvaluationHandler().execute(job)
    assert seen["max_batches"] == 3
    assert seen["prompts"] == ["Once upon", "In a"]
    assert (seen["max_length"], seen["batch_size"]) == (256, 4)


def test_catalog_shows_prompts_as_lines_with_the_config_defaults() -> None:
    stage = next(s for s in stage_catalog() if s["id"] == "evaluation")
    fields = {f["key"]: f for f in stage["fields"] + stage["advancedFields"]}
    assert fields["prompts"]["type"] == "textarea" and fields["prompts"]["default"] == ""
    assert fields["max_batches"]["default"] == 50 and fields["max_batches"]["max"] == 100_000
    assert (fields["max_length"]["default"], fields["batch_size"]["default"]) == (128, 8)
