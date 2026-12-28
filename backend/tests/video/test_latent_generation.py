"""Latent diffusion: a generator that learns the codes of a trained autoencoder (``model_studio/latent.py``), and the
video templates built on it."""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from first_party_plugins import registered, use
from PIL import Image
from safetensors.torch import load_file

from backend.core.engines.ml.modalities.data import DataError
from backend.core.engines.ml.training.programs import ProgramParams, run_program
from backend.core.engines.model_studio.latent import FOLDER, LatentSpace
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.templates import get_template
from backend.core.engines.model_studio.trainer import build_module
from backend.core.engines.model_studio.validator import analyze
from backend.core.features.samples.mp4 import encode_mp4

use("modelwright-video")



@pytest.fixture(scope="module", autouse=True)
def plugin() -> Iterator[None]:
    with registered("modelwright-video"):
        yield

CPU = torch.device("cpu")


def _package(name: str) -> dict[str, Any]:
    template = get_template(name)
    assert template is not None
    return copy.deepcopy(template["package"])


def _model(name: str) -> torch.nn.Module:
    module, _ = build_module(analyze(ModelPackage.model_validate(_package(name))))
    return module.build_model()


@pytest.fixture(scope="module")
def clips(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A bright square that crosses a dark picture."""
    folder = tmp_path_factory.mktemp("clips")
    (folder / "square").mkdir()
    for i in range(12):
        frames = []
        for n in range(8):
            pixels = np.zeros((32, 32, 3), np.uint8)
            pixels[4 + i : 14 + i, 2 * n : 2 * n + 10] = (230, 120, 20 * i)
            frames.append(Image.fromarray(pixels))
        (folder / "square" / f"{i:02d}.mp4").write_bytes(encode_mp4(frames, 300_000))
    return str(folder)


def _run(program: str, template: str, data: str, out: Path, **changes: Any) -> dict[str, Any]:
    settings: dict[str, Any] = {"batch_size": 4, "num_epochs": 2, "learning_rate": 2e-3, "validation_split": 0.2}
    return run_program(
        ProgramParams(
            program=program,
            package=_package(template),
            dataset_path=data,
            output_dir=str(out),
            device="cpu",
            **(settings | changes),
        )
    )


@pytest.fixture(scope="module")
def autoencoder(tmp_path_factory: pytest.TempPathFactory, clips: str) -> str:
    out = tmp_path_factory.mktemp("vae") / "model"
    result = _run("vae", "video_vae", clips, out, num_epochs=30, options={"beta": 0.001})
    losses = [row["val_recon"] for row in result["history"] if "val_recon" in row]
    assert losses[-1] < losses[0] / 3
    return str(out)


def test_the_autoencoder_squeezes_a_clip_and_its_codes_decode(autoencoder: str, clips: str) -> None:
    from backend.core.engines.ml.modalities.video.frames import load_clip_pixels

    x = torch.from_numpy(load_clip_pixels(Path(clips), [3, 8, 32, 32]) * 2 - 1)
    space = LatentSpace(autoencoder, CPU)
    codes = space.fit(x)
    assert codes.shape == (12, 8, 4, 8, 8) and x[0].numel() == 12 * codes[0].numel()
    axes = (0, 2, 3, 4)
    assert torch.allclose(codes.mean(axes), torch.zeros(8), atol=1e-4)
    assert torch.allclose(codes.std(axes), torch.ones(8), atol=1e-4)
    with torch.no_grad():
        assert torch.allclose(space.decode(codes), space.model(x)[0], atol=1e-4)  # the same as going straight through
    assert not torch.allclose(space.decode(codes[:1]), space.decode(codes[1:2]), atol=1e-2)


def test_a_latent_generator_learns_codes_and_shows_clips(tmp_path: Path, autoencoder: str, clips: str) -> None:
    result = _run(
        "flow_matching", "latent_video_dit", clips, tmp_path / "out", options={"autoencoder": autoencoder, "steps": 3}
    )
    out = tmp_path / "out"
    assert result["latent_shape"] == [8, 4, 8, 8] and result["moment_gap"] > 0
    pictures = sorted((out / "pictures").glob("*.webp"))
    with Image.open(pictures[-1]) as film:
        assert film.n_frames == 8 and film.width >= 4 * 32  # decoded clips, not codes
    copied = LatentSpace(str(out / FOLDER), CPU)
    original = load_file(str(Path(autoencoder) / "weights.safetensors"))
    assert all(torch.equal(v, original[k]) for k, v in copied.model.state_dict().items())
    assert len(json.loads((out / "latent.json").read_text())["std"]) == 8


def test_what_is_no_fitting_autoencoder_is_explained(tmp_path: Path, autoencoder: str, clips: str) -> None:
    with pytest.raises(DataError, match="cannot be loaded"):
        _run("diffusion", "latent_video_dit", clips, tmp_path / "a", options={"autoencoder": str(tmp_path)})
    with pytest.raises(DataError, match="they must match"):
        _run("diffusion", "video_dit", clips, tmp_path / "b", options={"autoencoder": autoencoder})
    _run("flow_matching", "looped_video_dit", clips, tmp_path / "gen", max_steps=1, options={"steps": 1})
    with pytest.raises(DataError, match="is not an autoencoder"):
        _run("diffusion", "latent_video_dit", clips, tmp_path / "c", options={"autoencoder": str(tmp_path / "gen")})


def test_the_looped_generator_reuses_its_weights() -> None:
    looped, plain = _model("looped_video_dit"), _model("video_dit")
    sizes = [sum(p.numel() for p in m.parameters()) for m in (looped, plain)]
    assert sizes[0] < sizes[1] / 2
    block = next(m for m in looped.modules() if type(m).__name__ == "MgirDiTBlock")
    calls: list[int] = []
    block.register_forward_hook(lambda *_: calls.append(1))
    x = torch.randn(2, 3, 8, 32, 32)
    assert looped(x, torch.tensor([1.0, 500.0])).shape == x.shape and len(calls) == 4


def test_the_step_checks_the_latent_space() -> None:
    from backend.common.job_models import TrainingJob
    from backend.core.features.stages.training import _program_options

    c = TrainingJob().config
    c.latent_space, c.graph_task = True, "vae"
    with pytest.raises(ValueError, match="not with vae"):
        _program_options(c)
    c.graph_task = "flow_matching"
    with pytest.raises(ValueError, match="needs an autoencoder"):
        _program_options(c)
    c.autoencoder = "/models/vae"
    assert _program_options(c)["autoencoder"] == "/models/vae"
