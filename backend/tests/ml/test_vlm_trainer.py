"""Fine-tuning a vision-language model on image-caption pairs: LoRA on the language side, caption-only loss, stop and
resume (D24 phase 3). A tiny LLaVA model built from config, no downloads, CPU, a few seconds."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from backend.core.engines.ml.backends import backend_for
from backend.core.engines.ml.modalities.image_text.data import read_pairs
from backend.core.engines.ml.modalities.image_text.trainer import VLMTrainingParams, _Batcher, train_vlm
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.tasks import check_task

from .vlm_fixtures import build_pairs, build_tiny_vlm


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_tiny_vlm(tmp_path_factory.mktemp("tiny-vlm"))


def _params(tiny: Path, tmp_path: Path, **overrides: Any) -> VLMTrainingParams:
    base: dict[str, Any] = {
        "dataset_path": str(build_pairs(tmp_path / "data")),
        "output_dir": str(tmp_path / "out"),
        "model_name": str(tiny),
        "max_steps": 6,
        "num_epochs": 3,
        "batch_size": 2,
        "learning_rate": 5e-3,
        "device": "cpu",
        "validation_split": 0,
        "max_new_tokens": 6,
        "warmup_ratio": 0.0,
    }
    return VLMTrainingParams(**{**base, **overrides})


def test_the_registries_know_the_vlm_backend_and_task() -> None:
    assert backend_for("image_text", "image_captioning").name == "hf-vlm"
    check_task("image_text", "image_captioning")
    with pytest.raises(ValueError, match="not available for text data"):
        check_task("text", "image_captioning")


def test_only_the_caption_carries_loss(tiny: Path, tmp_path: Path) -> None:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(str(tiny))
    model = AutoModelForImageTextToText.from_pretrained(str(tiny))
    pairs = read_pairs(build_pairs(tmp_path / "d"), "train")[:2]
    batch = _Batcher(processor, model, "describe this image briefly.", 32).batch(pairs)
    labels, ids = batch["labels"], batch["input_ids"]
    for row, pair in enumerate(pairs):
        kept = ids[row][labels[row] != -100]
        text = processor.tokenizer.decode(kept)
        assert text.replace(" ", "") == f"{pair.caption}</s>".replace(" ", "")  # the caption and the end token only
    assert (labels[ids == model.config.image_token_id] == -100).all()


def test_training_adapts_only_lora_and_projector_and_saves_a_loadable_model(tiny: Path, tmp_path: Path) -> None:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    before = AutoModelForImageTextToText.from_pretrained(str(tiny)).state_dict()
    reports: list[tuple[float | None, str]] = []
    params = _params(tiny, tmp_path, validation_split=0.0)
    result = train_vlm(params, RunHooks(report=lambda p, m, x: reports.append((p, m))))
    assert result["metrics"]["steps"] == 6 and result["metrics"]["eval_loss"] > 0  # the dataset's own validation split
    assert result["parameters"]["trainable"] < result["parameters"]["total"] / 2
    assert result["pairs"] == {"train": 10, "validation": 2} and not result["stopped_early"]
    losses = [h["loss"] for h in result["history"]]
    assert losses[-1] < losses[0]
    assert any("Step 6/6" in m for _, m in reports)

    out = Path(result["model_path"])
    assert (out / "lora_adapter").is_dir() and (out / "training_summary.json").is_file()
    assert not (out / "checkpoints").exists()  # a completed run clears them
    after = AutoModelForImageTextToText.from_pretrained(str(out)).state_dict()
    changed = {k for k in before if k in after and not torch.equal(before[k], after[k])}
    assert changed, "nothing was trained"
    assert not any("vision_tower" in k for k in changed)  # the vision encoder is frozen
    assert any("language_model" in k and "q_proj" in k for k in changed)  # LoRA, merged
    assert any("multi_modal_projector" in k for k in changed)  # the projector trains
    assert not any(k.endswith("embed_tokens.weight") for k in changed)  # embeddings stay as they were
    assert AutoProcessor.from_pretrained(str(out)).tokenizer is not None
    assert len(result["samples"]) == 2 and all("prediction" in s for s in result["samples"])


def test_the_projector_can_stay_frozen(tiny: Path, tmp_path: Path) -> None:
    from transformers import AutoModelForImageTextToText

    before = AutoModelForImageTextToText.from_pretrained(str(tiny)).state_dict()
    result = train_vlm(_params(tiny, tmp_path, train_projector=False, max_steps=3))
    after = AutoModelForImageTextToText.from_pretrained(result["model_path"]).state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before if "multi_modal_projector" in k)


def test_stop_saves_a_checkpoint_and_resume_continues_it(tiny: Path, tmp_path: Path) -> None:
    seen = {"steps": 0}

    def control() -> str | None:
        return "stopped" if seen["steps"] >= 3 else None

    def report(progress: float | None, message: str, metrics: dict[str, Any]) -> None:
        seen["steps"] = metrics.get("step", seen["steps"])

    saved: list[bool] = []
    first = train_vlm(
        _params(tiny, tmp_path, max_steps=8),
        RunHooks(report=report, control=control, checkpoint_saved=lambda: saved.append(True)),
    )
    assert first["stopped_early"] and first["metrics"]["steps"] == 3 and saved
    assert first["checkpoint"] and Path(first["checkpoint"]).name == "checkpoint-3"
    assert (tmp_path / "out" / "checkpoints" / "checkpoint-3" / "adapter" / "adapter_model.safetensors").is_file()

    resumed = train_vlm(
        _params(tiny, tmp_path, max_steps=8, output_dir=str(tmp_path / "out2"), resume_from=str(tmp_path / "out"))
    )
    assert resumed["resumed_from"].endswith("checkpoint-3") and resumed["metrics"]["steps"] == 8
    assert [h["step"] for h in resumed["history"]] == list(range(1, 9))  # the earlier steps are kept in the history
    assert not resumed["stopped_early"]


def test_a_run_that_resumes_matches_an_uninterrupted_one(tiny: Path, tmp_path: Path) -> None:
    straight = train_vlm(_params(tiny, tmp_path / "a", max_steps=6, lora_dropout=0.0))
    seen = {"steps": 0}
    train_vlm(
        _params(tiny, tmp_path / "b", max_steps=6, lora_dropout=0.0),
        RunHooks(
            report=lambda p, m, x: seen.update(steps=x.get("step", seen["steps"])),
            control=lambda: "stopped" if seen["steps"] >= 2 else None,
        ),
    )
    resumed = train_vlm(
        _params(
            tiny,
            tmp_path / "b",
            max_steps=6,
            lora_dropout=0.0,
            output_dir=str(tmp_path / "b2"),
            resume_from=str(tmp_path / "b" / "out"),
        )
    )
    # same data order, optimizer and schedule (dropout off: its random draws are not replayed): the last losses agree
    assert resumed["history"][-1]["loss"] == pytest.approx(straight["history"][-1]["loss"], rel=1e-3, abs=1e-3)


def test_a_target_stops_training_and_bad_settings_are_refused(tiny: Path, tmp_path: Path) -> None:
    hit = train_vlm(
        _params(tiny, tmp_path / "t", max_steps=20, target_metric="eval_loss", target_op="<=", target_value=1e9)
    )
    assert hit["target_met"] and hit["metrics"]["steps"] < 20
    with pytest.raises(ValueError, match="No checkpoint to resume from"):
        train_vlm(_params(tiny, tmp_path / "r", resume_from=str(tmp_path / "nothing")))
    with pytest.raises(ValueError, match="Unknown scheduler"):
        train_vlm(_params(tiny, tmp_path / "s", scheduler="nope"))
    with pytest.raises(ValueError, match="Set the pretrained"):
        train_vlm(_params(tiny, tmp_path / "m", model_name=""))


# ---------------------------------------------------------------- the training stage


def _job(tiny: Path, tmp_path: Path, **settings: Any) -> Any:
    from backend.core.pipeline.engine.job_builder import build_job

    job = build_job(
        "training",
        {
            "modality": "image_text",
            "model_type": "vlm",
            "model_name": str(tiny),
            "dataset_path": str(build_pairs(tmp_path / "data")),
            "max_steps": 4,
            "batch_size": 2,
            "num_epochs": 3,
            "learning_rate": 5e-3,
            "device": "cpu",
            "output_model_path": str(tmp_path / "out"),
            **settings,
        },
    )
    job.metadata["project_id"] = "default"
    return job


@pytest.mark.asyncio
async def test_the_training_stage_fine_tunes_a_vlm_and_reports_the_result(tiny: Path, tmp_path: Path) -> None:
    from backend.core.features.stages.training import TrainingHandler

    job = _job(tiny, tmp_path)
    result = await TrainingHandler().execute(job)
    assert result["success"] and result["task"] == "image_captioning" and result["metrics"]["steps"] == 4
    assert job.config.learning_task == "image_captioning" and job.config.output_model_path == str(tmp_path / "out")
    assert "vision-language model" in result["summary"] and "validation perplexity" in result["summary"]
    assert (tmp_path / "out" / "config.json").is_file() and job.metadata["metric_series"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"model_name": ""}, "Set the pretrained vision-language model"),
        ({"modality": "text"}, "train on the Image and caption data type"),
        ({"model_type": "gpt"}, "train on the Image and caption data type"),
    ],
)
async def test_the_stage_refuses_a_vlm_setup_that_does_not_fit(
    tiny: Path, tmp_path: Path, settings: dict[str, Any], message: str
) -> None:
    from backend.core.features.stages.training import TrainingHandler

    job = _job(tiny, tmp_path, **settings)
    with pytest.raises(ValueError, match=message):
        await TrainingHandler().execute(job)


def test_the_catalog_offers_the_vlm_family_with_its_own_fields() -> None:
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    training = next(s for s in stage_catalog() if s["id"] == "training")
    family = next(f for f in training["fields"] if f["key"] == "model_type")
    assert not next(o for o in family["options"] if o["value"] == "vlm").get("disabled")
    shown = {f["key"] for f in training["fields"] if f.get("showWhen") == {"model_type": ["vlm"]}}
    assert {"model_name", "vlm_prompt", "lora_r", "train_projector"} <= shown
    assert next(f for f in training["fields"] if f["key"] == "vlm_prompt")["default"] == "Describe this image briefly."
