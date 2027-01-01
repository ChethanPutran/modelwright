"""The vision-language trainer (vision plugin): LoRA and the projector, evaluation every few steps, step checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from ml.vlm_fixtures import build_pairs, build_tiny_vlm
from modelwright_vision.trainer import train_vlm
from safetensors.torch import load_file

from backend.core.engines.ml.modalities.image_text.vlm import VLMTrainingParams

from .golden import Recorder, check, check_weights, files, old_checkpoint


@pytest.fixture(scope="module")
def model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_tiny_vlm(tmp_path_factory.mktemp("vlm"), whole_words=True)


@pytest.fixture(scope="module")
def pairs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_pairs(tmp_path_factory.mktemp("pairs"))


def _run(model: Path, pairs: Path, out: Path, stop_at_step: int = 0, **extra: Any) -> dict[str, Any]:
    settings: dict[str, Any] = {
        "learning_rate": 1e-2,
        "num_epochs": 10,
        "max_steps": 10,
        "batch_size": 2,
        "gradient_accumulation_steps": 2,
        "lora_r": 4,
        "sample_count": 2,
        "max_new_tokens": 6,
        "device": "cpu",
    }
    params = VLMTrainingParams(
        dataset_path=str(pairs), output_dir=str(out), model_name=str(model), **(settings | extra)
    )
    recorder = Recorder((lambda m: m.get("step") == stop_at_step) if stop_at_step else None)
    result = train_vlm(params, recorder.hooks)
    # Captions written by a ten-step model are noise; which images were captioned is what stays.
    result["samples"] = [{k: v for k, v in sample.items() if k != "prediction"} for sample in result["samples"]]
    return {"result": result, "reported": recorder.metrics, "files": files(out), "checkpoints": recorder.checkpoints}


def _weights(folder: Path) -> dict[str, torch.Tensor]:
    """The adapter and the projector: what training changes (the rest of the model is frozen)."""
    adapter = load_file(str(folder / "lora_adapter" / "adapter_model.safetensors"))
    merged = load_file(str(folder / "model.safetensors"))
    return adapter | {k: v for k, v in merged.items() if "projector" in k}


def test_a_complete_run(model: Path, pairs: Path, tmp_path: Path) -> None:
    check("vlm_full", _run(model, pairs, tmp_path / "out"), tmp_path.parent)
    check_weights("vlm_full", _weights(tmp_path / "out"))


def test_stop_then_resume(model: Path, pairs: Path, tmp_path: Path) -> None:
    root = tmp_path.parent  # the model, the pairs and every run lie under pytest's base folder
    check("vlm_stopped", _run(model, pairs, tmp_path / "first", stop_at_step=4), root)
    check("vlm_resumed", _run(model, pairs, tmp_path / "second", resume_from=str(tmp_path / "first")), root)
    check_weights("vlm_resumed", _weights(tmp_path / "second"))


def test_a_checkpoint_of_the_old_code_resumes(model: Path, pairs: Path, tmp_path: Path) -> None:
    _run(model, pairs, tmp_path / "first", stop_at_step=4)
    written = tmp_path / "first" / "checkpoints" / "checkpoint-4"
    old = old_checkpoint(
        "vlm_old_checkpoint",
        written,
        tmp_path / "old" / "checkpoints" / "checkpoint-4",
        ("README.md", "adapter_config.json"),
    )
    check("vlm_resumed_old", _run(model, pairs, tmp_path / "out", resume_from=str(old.parent.parent)), tmp_path.parent)
    check_weights("vlm_resumed_old", _weights(tmp_path / "out"))
