"""Fine-tuning saves periodic checkpoints and honours the project's retention policy and quota (ISS-0136)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from backend.common.job_models import FinetuningJob
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.training.retention import RetentionPolicy
from backend.core.pipeline.engine.job_builder import build_job
from backend.core.pipeline.engine.stage_catalog import stage_catalog

KEEP_LAST = RetentionPolicy(keep_best=0, metric="val_loss", mode="min", keep_last=True)
NO_POLICY = RetentionPolicy(keep_best=0, metric="val_loss", mode="min", keep_last=False)


def _checkpoint(root: Path, step: int) -> None:
    folder = root / "checkpoints" / f"checkpoint-{step}"
    folder.mkdir(parents=True)
    (folder / "adapter_model.safetensors").write_bytes(b"w" * 100)


def _job(tmp_path: Path, **settings: Any) -> FinetuningJob:
    job = build_job("finetuning", {"model_name": "tiny", **settings})
    assert isinstance(job, FinetuningJob)
    job.dataset_config.dataset_path = str(tmp_path / "d.jsonl")
    job.config.output_model_path = str(tmp_path / "out")
    job.metadata["project_id"] = "default"
    return job


def _patch(monkeypatch: pytest.MonkeyPatch, policy: RetentionPolicy, seen: dict[str, Any]) -> None:
    from backend.core.features.stages import finetuning

    async def project_policy(project_id: str) -> RetentionPolicy:
        return policy

    async def enforce(project_id: str) -> None:
        seen["quota_checked"] = project_id

    def train(params: Any, hooks: RunHooks) -> dict[str, Any]:
        seen["params"] = params
        out = Path(params.output_dir)
        for step in (3, 6):
            _checkpoint(out, step)
            hooks.checkpoint_saved()
            seen.setdefault("after_save", []).append(sorted(p.name for p in (out / "checkpoints").glob("checkpoint-*")))
        return {
            "metrics": {"train_loss": 1.0},
            "parameters": {"trainable": 10},
            "model_path": str(out),
            "stopped_early": False,
        }

    monkeypatch.setattr(finetuning, "project_policy", project_policy)
    monkeypatch.setattr(finetuning, "enforce_project_quota", enforce)
    monkeypatch.setattr(finetuning, "train_language_model", train)


def test_the_checkpoint_settings_survive_the_job_builder_and_are_bounded() -> None:
    job = build_job("finetuning", {"checkpoint_steps": 50, "save_total_limit": 4})
    assert isinstance(job, FinetuningJob)
    assert (job.config.checkpoint_steps, job.config.save_total_limit) == (50, 4)
    assert build_job("finetuning", {}).config.checkpoint_steps == 0  # type: ignore[attr-defined]
    for key, value in (("checkpoint_steps", -1), ("save_total_limit", 0)):
        with pytest.raises(ValueError, match=key):
            build_job("finetuning", {key: value})


@pytest.mark.asyncio
async def test_without_a_project_policy_the_trainer_rotates_its_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.features.stages.finetuning import FinetuningHandler

    seen: dict[str, Any] = {}
    _patch(monkeypatch, NO_POLICY, seen)
    await FinetuningHandler().execute(_job(tmp_path, checkpoint_steps=3, save_total_limit=5))
    params = seen["params"]
    assert (params.checkpoint_steps, params.save_total_limit, params.keep_checkpoints) == (3, 5, False)
    assert seen["after_save"][-1] == ["checkpoint-3", "checkpoint-6"]  # the handler prunes nothing itself
    assert seen["quota_checked"] == "default"


@pytest.mark.asyncio
async def test_a_project_policy_prunes_after_every_save_and_when_the_step_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.features.stages.finetuning import FinetuningHandler

    seen: dict[str, Any] = {}
    _patch(monkeypatch, KEEP_LAST, seen)
    job = _job(tmp_path, checkpoint_steps=3)
    result = await FinetuningHandler().execute(job)
    params = seen["params"]
    assert params.save_total_limit is None and params.keep_checkpoints is True
    assert seen["after_save"] == [["checkpoint-3"], ["checkpoint-6"]]  # the older one went as the newer one arrived
    assert sorted(p.name for p in (tmp_path / "out" / "checkpoints").glob("checkpoint-*")) == ["checkpoint-6"]
    assert job.config.output_model_path == result["model_path"]


def test_the_catalog_offers_the_checkpoint_settings_with_the_config_defaults() -> None:
    stage = next(s for s in stage_catalog() if s["id"] == "finetuning")
    fields = {f["key"]: f for f in stage["fields"] + stage["advancedFields"]}
    assert fields["checkpoint_steps"]["default"] == 0 and fields["save_total_limit"]["default"] == 2
