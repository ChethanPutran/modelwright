"""D22 §4.6: a training step stops once an evaluation metric reaches its target and says why."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.core.engines.ml.training.config import TrainingConfig
from backend.core.engines.ml.training.targets import stop_reason, target_met
from backend.core.pipeline.engine.stage_catalog import stage_catalog


def test_target_met_compares_in_the_chosen_direction() -> None:
    metrics = {"eval_loss": 2.0, "eval_perplexity": 7.4}
    assert target_met(metrics, "eval_loss", "<=", 2.0) and not target_met(metrics, "eval_loss", "<=", 1.9)
    assert target_met(metrics, "eval_perplexity", ">=", 7) and not target_met(metrics, "eval_perplexity", ">=", 8)
    assert not target_met(metrics, "", "<=", 99) and not target_met(metrics, "accuracy", "<=", 99)


def test_stop_reason_names_how_a_run_ended() -> None:
    def reason(**kw: bool) -> str:
        base = {"stopped": False, "target_hit": False, "early_stopped": False, "has_target": False}
        return stop_reason(**{**base, **kw})

    assert reason(stopped=True, target_hit=True) == "stopped"
    assert reason(target_hit=True, has_target=True) == "target_met"
    assert reason(early_stopped=True, has_target=True) == "early_stopping"
    assert reason(has_target=True) == "budget_exhausted"
    assert reason() == "completed"


def test_the_target_is_a_config_field_the_catalog_and_recipes_see() -> None:
    assert TrainingConfig().target_metric == ""
    with pytest.raises(ValueError):
        TrainingConfig(target_metric="accuracy")  # type: ignore[arg-type]
    training = next(s for s in stage_catalog() if s["id"] == "training")
    keys = {f["key"] for f in training["fields"] + training.get("advancedFields", [])}
    assert {"target_metric", "target_op", "target_value"} <= keys


def _params(tmp_path: Path, data: str, tok: str, out: str, **extra: object) -> object:
    from backend.core.engines.ml.modalities.text.trainer import LMTrainingParams

    return LMTrainingParams(
        dataset_path=data,
        output_dir=str(tmp_path / out),
        init="scratch",
        tokenizer_path=tok,
        n_layer=1,
        n_embd=32,
        n_head=2,
        max_steps=10,
        batch_size=2,
        max_length=32,
        learning_rate=1e-3,
        num_epochs=50,
        optimizer="sgd",
        **extra,
    )  # type: ignore[arg-type]


def test_a_reached_target_stops_the_run_early_and_an_unreached_one_uses_the_budget(tmp_path: Path) -> None:
    import json

    from backend.core.engines.ml.modalities.text.preprocess import PreprocessOptions, preprocess
    from backend.core.engines.ml.modalities.text.tokenizer import train_tokenizer
    from backend.core.engines.ml.modalities.text.trainer import train_language_model

    sentence = "The quick brown fox jumps over the lazy dog while the cat watches from the old stone wall. "
    docs = [{"id": f"d{i}", "content": f"Document {i}. " + sentence * 8 + f"Ending {i * 7}."} for i in range(12)]
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps(docs))
    data = preprocess(str(raw), tmp_path / "p", PreprocessOptions(chunk_size_words=40))["output_path"]
    tok = train_tokenizer(data, tmp_path / "tok", "bpe", vocab_size=400, min_frequency=1)["output_path"]

    hit = train_language_model(
        _params(tmp_path, data, tok, "hit", target_metric="eval_loss", target_op="<=", target_value=1000.0)
    )
    assert hit["target_met"] is True and hit["stop_reason"] == "target_met" and hit["metrics"]["steps"] < 10

    miss = train_language_model(
        _params(tmp_path, data, tok, "miss", target_metric="eval_loss", target_op="<=", target_value=0.0)
    )
    assert miss["target_met"] is False and miss["stop_reason"] == "budget_exhausted" and miss["metrics"]["steps"] == 10

    plain = train_language_model(_params(tmp_path, data, tok, "plain"))
    assert plain["target_met"] is False and plain["stop_reason"] == "completed"
