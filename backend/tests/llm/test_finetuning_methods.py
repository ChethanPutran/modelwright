"""The Fine-tuning stage offers preference and reinforcement learning, and wires a reward model to a later step."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from backend.common.job_models import FinetuningJob
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.training.finetuning_methods import METHODS, AlignmentParams
from backend.core.features.stages import finetuning
from backend.core.pipeline.engine.artifact_resolver import resolve_job_inputs
from backend.core.pipeline.engine.job_builder import build_job
from backend.core.pipeline.engine.stage_catalog import stage_catalog
from backend.core.platform.config import settings


def _job(folder: Path, **values: Any) -> FinetuningJob:
    job = build_job("finetuning", {"model_name": "tiny", **values})
    assert isinstance(job, FinetuningJob)
    job.dataset_config.dataset_path = str(folder / "d.jsonl")
    job.config.output_model_path = str(folder / "out")
    job.metadata["project_id"] = "default"
    return job


def _patch(monkeypatch: pytest.MonkeyPatch, result: dict[str, Any]) -> list[AlignmentParams]:
    seen: list[AlignmentParams] = []

    async def enforce(project_id: str) -> None: ...

    def train(params: AlignmentParams, hooks: RunHooks) -> dict[str, Any]:
        seen.append(params)
        return {"metrics": {"train_loss": 0.5, "reward_mean": 0.8}, "parameters": {"trainable": 7}, **result}

    monkeypatch.setattr(finetuning, "enforce_project_quota", enforce)
    monkeypatch.setattr(finetuning, "train_with_method", train)
    return seen


def test_the_form_lists_every_method_and_hides_what_a_method_ignores() -> None:
    stage = next(s for s in stage_catalog() if s["id"] == "finetuning")
    fields = {f["key"]: f for f in stage["fields"] + stage["advancedFields"]}
    assert [o["value"] for o in fields["method"]["options"]] == list(METHODS)
    assert not any(o.get("disabled") for key in ("method", "strategy_type") for o in fields[key]["options"])
    assert fields["method"]["default"] == "sft"
    assert "dpo" not in fields["num_generations"]["showWhen"]["method"]
    assert fields["checkpoint_steps"]["showWhen"] == {"method": ["sft"]}


@pytest.mark.asyncio
async def test_a_method_runs_its_trainer_with_the_steps_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _patch(monkeypatch, {"model_path": str(tmp_path / "out")})
    job = _job(tmp_path, method="grpo", num_generations=6, batch_size="2", strategy_type="full")
    result = await finetuning.FinetuningHandler().execute(job)
    assert (seen[0].settings.method, seen[0].settings.num_generations, seen[0].batch_size) == ("grpo", 6, 2)
    assert seen[0].strategy == "full" and seen[0].model_name == "tiny"
    assert result["summary"] == "grpo (full) of tiny: train loss 0.5, mean reward 0.8"
    assert job.config.trainable_params == 7


@pytest.mark.asyncio
async def test_settings_a_method_cannot_honour_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _patch(monkeypatch, {"model_path": "x"})
    handler = finetuning.FinetuningHandler()
    with pytest.raises(ValueError, match="checkpoint_steps"):
        await handler.execute(_job(tmp_path, method="dpo", checkpoint_steps=5))
    with pytest.raises(ValueError, match="works with the SFT method only"):
        await handler.execute(_job(tmp_path, method="dpo", strategy_type="prefix_tuning"))
    with pytest.raises(ValueError, match="work with the SFT method"):
        await handler.execute(_job(tmp_path, method="dpo", strategy_type="full", unfreeze_every=2))
    with pytest.raises(ValueError, match="writes text"):
        await handler.execute(_job(tmp_path, method="dpo", model_type="bert"))
    with pytest.raises(ValueError, match="judge_model"):
        await handler.execute(_job(tmp_path, method="grpo", reward_source="ai_judge", judge_model="/etc"))
    assert not seen


def test_ppo_takes_the_sft_model_and_the_reward_model_of_earlier_steps() -> None:
    root = Path(settings.RUNTIME_PATH)
    sft, reward = str(root / "models/sft"), str(root / "models/reward")
    kind = SimpleNamespace(value="model_finetuning")
    nodes = {
        "sft": SimpleNamespace(name="SFT", type=kind, metadata={"output": {"model_path": sft}}),
        "rm": SimpleNamespace(name="Reward", type=kind, metadata={"output": {"reward_model_path": reward}}),
    }
    pipeline = SimpleNamespace(nodes=nodes, get_dependencies=lambda n: {"ppo": ["rm"], "rm": ["sft"]}.get(n, []))
    job = _job(root, method="ppo", reward_source="reward_model")
    resolve_job_inputs(job, pipeline, "ppo")  # type: ignore[arg-type]
    assert job.config.reward_model == reward
    assert job.base_model_config.model_path == sft


def test_a_saved_step_trains_on_the_dataset_it_names() -> None:
    job = build_job("finetuning", {"dataset": "/data/pairs.jsonl"})
    assert isinstance(job, FinetuningJob) and job.dataset_config.dataset_path == "/data/pairs.jsonl"
