"""Pictures generative models make while they train (ml/runtime/pictures.py), from the training programs to the files."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from backend.core.engines.ml.runtime.pictures import PREVIEWS, PreviewClock, list_pictures, save_pictures
from backend.core.engines.ml.training.programs import ProgramParams, run_program
from backend.core.engines.model_studio.gan import GanTrainingParams, train_gan

SIDE = 8


def _image_folder(root: Path, count: int = 20) -> Path:
    root.mkdir()
    rng = np.random.default_rng(0)
    for i in range(count):
        Image.fromarray(rng.integers(0, 255, (SIDE, SIDE, 3), dtype=np.uint8)).save(root / f"{i}.png")
    return root


def _picture(name: str) -> dict[str, Any]:
    return {"name": name, "type": {"dtype": "float32", "shape": ["B", 3, SIDE, SIDE]}}


def _package(inputs: list[dict[str, Any]], nodes: list[dict[str, Any]], edges: list[tuple[str, str]]) -> dict[str, Any]:
    graph = {
        "inputs": inputs,
        "outputs": [{"name": "out"}],
        "nodes": nodes,
        "edges": [{"src": src, "dst": dst} for src, dst in edges],
    }
    return {
        "name": "toy",
        "symbols": {"B": {"example": 4}},
        "submodels": {"model": {"definition": "Main"}},
        "definitions": {"Main": graph},
    }


def _denoiser() -> dict[str, Any]:
    """The smallest graph the time-conditioned programs accept: one 1 x 1 convolution, which does not use the time."""
    time = {"name": "t", "type": {"dtype": "float32", "shape": ["B"]}}
    conv = {"id": "conv", "op": "core.nn.Conv2d@1", "params": {"in_channels": 3, "out_channels": 3, "kernel_size": 1}}
    return _package([_picture("x"), time], [conv], [("$in:x", "conv:x"), ("conv:out", "$out:out")])


@pytest.mark.parametrize("program", ["diffusion", "flow_matching"])
def test_a_program_keeps_pictures_from_its_training_and_of_the_finished_model(tmp_path: Path, program: str) -> None:
    params = ProgramParams(
        program=program,
        package=_denoiser(),
        dataset_path=str(_image_folder(tmp_path / "images")),
        output_dir=str(tmp_path / "out"),
        device="cpu",
        batch_size=9,
        num_epochs=5,
        options={"timesteps": 4} if program == "diffusion" else {"steps": 4},
    )
    result = run_program(params)
    pictures = list_pictures(Path(result["model_path"]))
    assert [step for step, _ in pictures] == [2, 4, 6, 8, 10] and result["steps"] == 10
    with Image.open(pictures[-1][1]) as grid:
        assert grid.mode == "RGB" and grid.width > grid.height  # 8 pictures a row, 2 rows


def test_previews_do_not_change_what_the_model_learns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from safetensors.torch import load_file

    from backend.core.engines.model_studio.generative import DiffusionProgram

    data = _image_folder(tmp_path / "images")

    def weights(name: str) -> dict[str, torch.Tensor]:
        out = tmp_path / name
        run_program(
            ProgramParams(
                program="diffusion",
                package=_denoiser(),
                dataset_path=str(data),
                output_dir=str(out),
                device="cpu",
                num_epochs=5,
                options={"timesteps": 4},
            )
        )
        return dict(load_file(str(out / "weights.safetensors")))

    with_pictures = weights("with")
    monkeypatch.setattr(DiffusionProgram, "preview", lambda *_: None)
    without = weights("without")
    assert not list_pictures(tmp_path / "without")
    assert all(torch.equal(with_pictures[k], without[k]) for k in without)


def test_the_clock_spreads_previews_and_leaves_the_last_to_the_end() -> None:
    clock = PreviewClock(100)
    assert [s for s in range(1, 101) if clock.due(s)] == [20, 40, 60, 80]
    assert PREVIEWS == 5
    resumed = PreviewClock(100, start=50)
    assert [s for s in range(51, 101) if resumed.due(s)] == [60, 80]


@pytest.mark.parametrize("shape", [(4, 2), (4, 5, 8, 8), (0, 3, 8, 8)])
def test_samples_that_are_not_pictures_are_not_saved(tmp_path: Path, shape: tuple[int, ...]) -> None:
    assert save_pictures(torch.zeros(shape), tmp_path, 1) is None
    assert list_pictures(tmp_path) == []


def test_a_grey_grid_maps_minus_one_to_black_and_one_to_white(tmp_path: Path) -> None:
    samples = torch.stack([torch.full((1, 64, 64), -1.0), torch.full((1, 64, 64), 1.0)])
    path = save_pictures(samples, tmp_path, 7)
    assert path is not None
    with Image.open(path) as grid:
        assert grid.mode == "L" and grid.size == (130, 64)
        assert (grid.getpixel((0, 0)), grid.getpixel((129, 0))) == (0, 255)


def _node(node_id: str, op: str, **params: Any) -> dict[str, Any]:
    return {"id": node_id, "op": op, "params": params}


def test_a_vae_shows_real_pictures_above_their_reconstructions(tmp_path: Path) -> None:
    pixels = 3 * SIDE * SIDE
    package = _package(
        [_picture("x")],
        [
            _node("flat", "core.tensor.Flatten@1"),
            _node("to_mu", "core.nn.Linear@1", in_features=pixels, out_features=4),
            _node("to_logvar", "core.nn.Linear@1", in_features=pixels, out_features=4),
            _node("z", "pack.vae.Reparameterize@1"),
            _node("dec", "core.nn.Linear@1", in_features=4, out_features=pixels),
            _node("image", "core.tensor.reshape@1", shape=[3, SIDE, SIDE]),
        ],
        [
            ("$in:x", "flat:x"), ("flat:out", "to_mu:x"), ("flat:out", "to_logvar:x"), ("to_mu:out", "z:mu"),
            ("to_logvar:out", "z:logvar"), ("z:out", "dec:x"), ("dec:out", "image:x"), ("image:out", "$out:recon"),
            ("to_mu:out", "$out:mu"), ("to_logvar:out", "$out:logvar"),
        ],
    )  # fmt: skip
    package["definitions"]["Main"]["outputs"] = [{"name": n} for n in ("recon", "mu", "logvar")]
    images = _image_folder(tmp_path / "images")
    run_program(
        ProgramParams(
            program="vae", package=package, dataset_path=str(images), output_dir=str(tmp_path / "out"), device="cpu",
            num_epochs=1,
        )
    )  # fmt: skip
    ((_, grid_file),) = list_pictures(tmp_path / "out")
    with Image.open(grid_file) as grid, Image.open(images / "0.png") as first:
        shown = np.asarray(grid.crop((0, 0, 64, 64)).resize((SIDE, SIDE), Image.Resampling.NEAREST), dtype=int)
        assert np.abs(shown - np.asarray(first, dtype=int)).max() <= 1  # the first real picture, rounding aside


def test_a_gan_keeps_pictures_from_its_training(tmp_path: Path) -> None:
    pixels = 3 * SIDE * SIDE
    noise = {"name": "z", "type": {"dtype": "float32", "shape": ["B", 4]}}
    package = _package(
        [noise],
        [
            _node("fc", "core.nn.Linear@1", in_features=4, out_features=pixels),
            _node("image", "core.tensor.reshape@1", shape=[3, SIDE, SIDE]),
        ],
        [("$in:z", "fc:x"), ("fc:out", "image:x"), ("image:out", "$out:out")],
    )
    critic = _package(
        [_picture("x")],
        [
            _node("flat", "core.tensor.Flatten@1"),
            _node("fc", "core.nn.Linear@1", in_features=pixels, out_features=1),
        ],
        [("$in:x", "flat:x"), ("flat:out", "fc:x"), ("fc:out", "$out:out")],
    )
    package["definitions"]["Critic"] = critic["definitions"]["Main"]
    package["submodels"]["discriminator"] = {"definition": "Critic"}
    result = train_gan(
        GanTrainingParams(
            package=package,
            dataset_path=str(_image_folder(tmp_path / "images")),
            output_dir=str(tmp_path / "out"),
            batch_size=10,
            num_epochs=5,
        )
    )
    assert result["steps"] == 10
    assert [step for step, _ in list_pictures(tmp_path / "out")] == [2, 4, 6, 8, 10]


def test_a_folder_of_videos_becomes_moving_pictures(tmp_path: Path) -> None:
    from backend.core.features.samples.mp4 import encode_mp4

    videos = tmp_path / "videos" / "one"
    videos.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(6):
        frames = [Image.fromarray(rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)) for _ in range(5)]
        (videos / f"{i}.mp4").write_bytes(encode_mp4(frames, 100_000))
    package = _denoiser()
    main = package["definitions"]["Main"]
    main["inputs"][0]["type"]["shape"] = ["B", 3, 4, SIDE, SIDE]
    main["nodes"][0] |= {"op": "core.nn.Conv3d@1"}
    main["nodes"][0]["params"]["kernel_size_time"] = 1
    params = ProgramParams(
        program="flow_matching", package=package, dataset_path=str(videos.parent), output_dir=str(tmp_path / "out"),
        device="cpu", batch_size=6, num_epochs=1, options={"steps": 2},
    )  # fmt: skip
    result = run_program(params)
    assert result["data_kind"] == "flow_matching_video" and result["dataset_rows"] == 6
    ((_, clip_file),) = list_pictures(tmp_path / "out")
    with Image.open(clip_file) as clip:
        assert (clip.format, clip.n_frames, clip.info["loop"]) == ("WEBP", 4, 0)
        assert clip.width == clip.height  # 16 clips in rows of 4

    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="No videos"):
        run_program(replace(params, dataset_path=str(tmp_path / "empty")))
