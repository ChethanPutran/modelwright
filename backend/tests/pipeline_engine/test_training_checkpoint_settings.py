"""Checkpoint settings of a training step (ISS-0505): its own retention policy and the catalog fields."""

from __future__ import annotations

import pytest

from backend.core.engines.ml.training.config import TrainingConfig
from backend.core.features.stages.training import step_retention
from backend.core.pipeline.engine.stage_catalog import stage_catalog


def test_project_policy_is_the_default() -> None:
    assert step_retention(TrainingConfig()) is None


def test_step_policy_ranks_by_the_metric_in_its_direction() -> None:
    policy = step_retention(
        TrainingConfig(checkpoint_retention="step", keep_best=3, keep_best_metric="val_accuracy", keep_last=True)
    )
    assert policy is not None
    assert (policy.keep_best, policy.metric, policy.mode, policy.keep_last) == (3, "val_accuracy", "max", True)
    loss = step_retention(TrainingConfig(checkpoint_retention="step", keep_best=2, keep_best_metric="val_loss"))
    assert loss is not None and loss.mode == "min"


def test_step_policy_refuses_an_unknown_metric() -> None:
    with pytest.raises(ValueError, match="Unknown checkpoint metric 'val_f2'"):
        step_retention(TrainingConfig(checkpoint_retention="step", keep_best=1, keep_best_metric="val_f2"))


def test_catalog_offers_the_checkpoint_settings() -> None:
    training = next(s for s in stage_catalog() if s["id"] == "training")
    fields = {f["key"]: f for f in training["advancedFields"]}
    assert fields["checkpoint_every_epochs"]["showWhen"] == {"model_type": ["graph"]}
    assert [o["value"] for o in fields["checkpoint_retention"]["options"]] == ["project", "step"]
    for key in ("keep_best", "keep_best_metric", "keep_last"):
        assert fields[key]["showWhen"] == {"checkpoint_retention": ["step"]}
    assert "val_accuracy" in [o["value"] for o in fields["keep_best_metric"]["options"]]
