"""FID of picture folders and of picture generators. Inception's weights are a download, so a tiny feature extractor
stands in; torch-fidelity does the rest."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from torch_fidelity import register_feature_extractor
from torch_fidelity.feature_extractor_base import FeatureExtractorBase

from backend.core.engines.ml.evaluation import fid
from backend.core.engines.ml.evaluation.evaluators import evaluator_for
from backend.core.engines.ml.evaluation.predictions import PredictionsError, score_predictions
from backend.core.engines.ml.runtime.hooks import RunHooks


class ColourMeans(FeatureExtractorBase):
    """The mean and spread of each colour."""

    def __init__(self, name: str, features_list: list[str], **kwargs: Any) -> None:
        super().__init__(name, features_list)

    @staticmethod
    def get_provided_features_list() -> tuple[str, ...]:
        return ("colour",)

    @staticmethod
    def get_default_feature_layer_for_metric(metric: str) -> str:
        return "colour"

    @staticmethod
    def can_be_compiled() -> bool:
        return False

    def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x = input.float() / 255
        return (torch.cat([x.mean((2, 3)), x.std((2, 3))], 1),)


register_feature_extractor("colour-means", ColourMeans)


@pytest.fixture(autouse=True)
def tiny_extractor(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(fid, "EXTRACTOR_OPTIONS", {"feature_extractor": "colour-means", "feature_layer_fid": "colour"})
    yield


def _pictures(folder: Path, base: int, n: int = 8, size: int = 8) -> Path:
    folder.mkdir(parents=True)
    rng = np.random.default_rng(base)
    for i in range(n):
        pixels = np.clip(base + rng.integers(-20, 20, (size, size, 3)), 0, 255).astype(np.uint8)
        Image.fromarray(pixels).save(folder / f"{i}.png")
    return folder


def test_two_folders_of_pictures(tmp_path: Path) -> None:
    reference = _pictures(tmp_path / "data" / "reference", 60)
    _pictures(tmp_path / "data" / "generated", 200, size=12)
    far = score_predictions(str(tmp_path / "data"))
    assert far["task"] == "image_generation" and far["metrics"]["evaluated_samples"] == 8
    assert far["metrics"]["fid"] > 0.5
    assert fid.frechet_inception_distance(reference, reference) == pytest.approx(0.0, abs=1e-4)


def test_weights_that_are_not_plain_tensors_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from torch_fidelity.feature_extractor_inceptionv3 import URL_INCEPTION_V3

    monkeypatch.setattr(fid, "EXTRACTOR_OPTIONS", {})
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))
    cached = tmp_path / "torch" / "hub" / "checkpoints" / URL_INCEPTION_V3.rsplit("/", 1)[-1]
    cached.parent.mkdir(parents=True)
    torch.save({"weights": Path("not a tensor")}, cached)  # loads only as a full pickle
    folder = _pictures(tmp_path / "pictures", 60)
    with pytest.raises(fid.FidError, match="could not be computed"):
        fid.frechet_inception_distance(folder, folder)


def test_folders_that_cannot_be_compared(tmp_path: Path) -> None:
    _pictures(tmp_path / "data" / "generated", 60, n=1)
    with pytest.raises(PredictionsError, match="'reference' folder"):
        score_predictions(str(tmp_path / "data"))
    _pictures(tmp_path / "data" / "reference", 60)
    with pytest.raises(PredictionsError, match="at least 2 generated"):
        score_predictions(str(tmp_path / "data"))


def _generator_package() -> dict[str, Any]:
    chain = ["$in:z", "fc:x", "fc:out", "shape:x", "shape:out", "$out:y"]
    generator = {
        "inputs": [{"name": "z", "type": {"dtype": "float32", "shape": ["B", 4]}}],
        "outputs": [{"name": "y"}],
        "nodes": [
            {"id": "fc", "op": "core.nn.Linear@1", "params": {"in_features": 4, "out_features": 48}},
            {"id": "shape", "op": "core.tensor.reshape@1", "params": {"shape": [3, 4, 4]}},
        ],
        "edges": [{"src": a, "dst": b} for a, b in zip(chain[::2], chain[1::2], strict=True)],
    }
    critic = {
        "inputs": [{"name": "x", "type": {"dtype": "float32", "shape": ["B", 3, 4, 4]}}],
        "outputs": [{"name": "logit"}],
        "nodes": [
            {"id": "flat", "op": "core.tensor.Flatten@1", "params": {}},
            {"id": "fc", "op": "core.nn.Linear@1", "params": {"in_features": 48, "out_features": 1}},
        ],
        "edges": [
            {"src": "$in:x", "dst": "flat:x"},
            {"src": "flat:out", "dst": "fc:x"},
            {"src": "fc:out", "dst": "$out:logit"},
        ],
    }
    return {
        "name": "tiny_pictures",
        "symbols": {"B": {"example": 4}},
        "submodels": {"model": {"definition": "G"}, "discriminator": {"definition": "D"}},
        "definitions": {"G": generator, "D": critic},
    }


def test_a_picture_generator_is_scored_against_real_pictures(tmp_path: Path) -> None:
    from modelwright_generative.gan import GanTrainingParams, train_gan

    real = _pictures(tmp_path / "real", 120, size=4)
    out = tmp_path / "gan"
    train_gan(
        GanTrainingParams(
            package=_generator_package(),
            dataset_path=str(real),
            output_dir=str(out),
            num_epochs=1,
            batch_size=4,
            device="cpu",
        ),
        RunHooks(),
    )
    evaluator = evaluator_for(str(out))
    assert evaluator is not None and evaluator.id == "image_generation"
    result = evaluator.evaluate(str(out), str(real), lambda p, m: None, lambda path: True)
    assert result["metrics"]["evaluated_samples"] == 8 and result["metrics"]["fid"] > 0
    assert result["summary"].startswith("FID ")
    assert evaluator_for(str(real)) is None


@pytest.mark.parametrize("program", ["diffusion", "flow_matching"])
def test_a_diffusion_or_flow_model_is_scored_the_same_way(tmp_path: Path, program: str) -> None:
    from backend.core.engines.ml.training.programs import ProgramParams, run_program
    from generative.test_training_pictures import _denoiser, _image_folder

    real = _image_folder(tmp_path / "images", count=6)
    run_program(
        ProgramParams(
            program=program,
            package=_denoiser(),
            dataset_path=str(real),
            output_dir=str(tmp_path / "out"),
            device="cpu",
            num_epochs=1,
            options={"timesteps": 4} if program == "diffusion" else {"steps": 4},
        )
    )
    evaluator = evaluator_for(str(tmp_path / "out"))
    assert evaluator is not None
    result = evaluator.evaluate(str(tmp_path / "out"), str(real), lambda p, m: None, lambda path: True)
    assert result["metrics"]["evaluated_samples"] == 6 and result["metrics"]["fid"] >= 0
