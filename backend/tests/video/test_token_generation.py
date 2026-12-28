"""Clips as tokens: the finite scalar quantizer, the tokenizer program and the programs that write or fill in tokens."""

from __future__ import annotations

import copy
import json
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from first_party_plugins import registered, use
from PIL import Image

from backend.core.engines.ml.modalities.data import DataError
from backend.core.engines.ml.training.programs import ProgramParams, run_program
from backend.core.engines.model_studio.codegen import generate
from backend.core.engines.model_studio.latent import TokenSpace
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.templates import get_template
from backend.core.engines.model_studio.token_programs import TokenAutoregressiveProgram, TokenMaskedProgram
from backend.core.engines.model_studio.validator import analyze
from backend.core.features.samples.mp4 import encode_mp4

use("modelwright-video")
from modelwright_video import data_rover
from modelwright_video.templates_tokens import CLIP_TOKENS, TOKENS, token_templates


@pytest.fixture(scope="module", autouse=True)
def plugin() -> Iterator[None]:
    with registered("modelwright-video"):
        yield

CPU = torch.device("cpu")


def _template(name: str) -> dict[str, Any]:
    template = get_template(name)
    assert template is not None
    return copy.deepcopy(template["package"])


def _model(name: str) -> torch.nn.Module:
    source = generate(analyze(ModelPackage.model_validate(_template(name))))["files"]["model.py"]
    scope: dict[str, Any] = {"__name__": "generated"}
    exec(compile(source, "<model>", "exec"), scope)  # code the platform generated
    torch.manual_seed(0)
    model: torch.nn.Module = scope["build_model"]()
    return model


def _run(program: str, name: str, data: Path, out: Path, **changes: Any) -> dict[str, Any]:
    settings: dict[str, Any] = {"batch_size": 4, "num_epochs": 1, "learning_rate": 2e-3, "validation_split": 0.25}
    return run_program(
        ProgramParams(
            program=program,
            package=_template(name),
            dataset_path=str(data),
            output_dir=str(out),
            device="cpu",
            **(settings | changes),
        )
    )


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Twelve short drives of the rover with their actions, and a tokenizer trained on them for a moment."""
    folder = tmp_path_factory.mktemp("world")
    (folder / "data" / "videos").mkdir(parents=True)
    rng, names, rows = random.Random(0), list(data_rover.ACTIONS), []
    for i in range(12):
        actions = [rng.choice(names) for _ in range(data_rover.MOVES)]
        clip = data_rover.drive((i % 4, i // 4), [(3, 3)], actions)
        (folder / "data" / "videos" / f"{i}.mp4").write_bytes(encode_mp4(clip, 300_000))
        rows.append({"video": f"videos/{i}.mp4", "action": [names.index(a) for a in actions]})
    (folder / "data" / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    result = _run("tokenizer", "video_tokenizer", folder / "data", folder / "tokenizer", num_epochs=2)
    assert result["data_kind"] == "tokenizer_video" and result["vocabulary"] == TOKENS and "beta" not in result
    return folder


def test_the_quantizer_rounds_counts_and_undoes_its_codes() -> None:
    quantizer = next(m for m in _model("video_tokenizer").modules() if type(m).__name__ == "MgirFiniteScalarQuantizer")
    x = (4 * torch.randn(3, 4, 2, 5, 5)).requires_grad_()
    values, codes = quantizer(x)
    assert values.shape == x.shape and codes.shape == (3, 2, 5, 5)
    assert 0 <= int(codes.min()) and int(codes.max()) < TOKENS
    assert set(values.detach().unique().round(decimals=4).tolist()) == {-1.0, -0.5, 0.0, 0.5, 1.0}
    assert torch.allclose(quantizer.values(codes), values, atol=1e-6)
    values.sum().backward()
    assert x.grad is not None and (x.grad > 0).all()


@pytest.mark.parametrize("name", [t["id"] for t in token_templates()])
def test_templates_validate_count_their_weights_and_train_all_of_them(name: str) -> None:
    a = analyze(ModelPackage.model_validate(_template(name)))
    assert not a.errors, [d.message for d in a.errors]
    model = _model(name)
    assert sum(p.numel() for p in model.parameters()) == sum(a.param_counts.values())
    if name == "video_tokenizer":
        clip = torch.randn(2, 3, 8, 32, 32)
        for module in model.modules():
            if isinstance(module, torch.nn.Linear) and not module.weight.any():
                torch.nn.init.normal_(module.weight, std=0.02)
        out, codes = model(clip)
        assert out.shape == clip.shape and codes.flatten(1).shape == (2, CLIP_TOKENS)
    else:
        inputs = [torch.randint(0, TOKENS + 1, (2, 20))]
        if name == "video_world_model":
            inputs.append(torch.randint(0, 5, (2, 3)))
        out = model(*inputs)
        assert out.shape == (2, 20, TOKENS + 1)
    out.square().mean().backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []


def test_the_token_writer_never_reads_ahead() -> None:
    model = _model("video_token_writer").eval()
    row = torch.randint(0, TOKENS, (1, 12))
    other = row.clone()
    other[:, 8:] = (other[:, 8:] + 1) % TOKENS
    assert torch.allclose(model(row)[:, :8], model(other)[:, :8], atol=1e-5)
    assert not torch.allclose(model(row)[:, 8:], model(other)[:, 8:], atol=1e-3)


def test_tokens_become_the_clip_the_tokenizer_rebuilds(world: Path) -> None:
    space = TokenSpace(str(world / "tokenizer"), CPU)
    x = torch.rand(3, 3, 8, 32, 32) * 2 - 1
    tokens = space.encode(x)
    assert tokens.shape == (3, CLIP_TOKENS) and space.grid == [4, 8, 8]
    assert torch.allclose(space.decode(tokens), space.model(x)[0], atol=1e-4)


@pytest.mark.parametrize(
    ("program", "name"), [("token_autoregressive", "video_token_writer"), ("token_masked", "masked_video_generator")]
)
def test_new_clips_are_made_from_tokens(world: Path, tmp_path: Path, program: str, name: str) -> None:
    options = {"autoencoder": str(world / "tokenizer"), "steps": 3}
    result = _run(program, name, world / "data", tmp_path / "out", options=options)
    assert result["data_kind"] == f"{program}_video" and result["token_grid"] == [4, 8, 8] and result["moment_gap"] > 0
    assert (tmp_path / "out" / "autoencoder" / "weights.safetensors").is_file()
    with Image.open(sorted((tmp_path / "out" / "pictures").glob("*.webp"))[-1]) as film:
        assert film.n_frames == 8


def test_a_world_model_continues_clips_from_actions(world: Path, tmp_path: Path) -> None:
    options = {"autoencoder": str(world / "tokenizer"), "keep": 64, "target_field": "video"}
    result = _run("token_autoregressive", "video_world_model", world / "data", tmp_path / "out", options=options)
    assert result["conditions"] == ["action"] and result["keep"] == 64
    assert 0 <= result["tokens_right"] <= 1 and result["psnr"] > 0


@pytest.mark.parametrize("program", [TokenAutoregressiveProgram, TokenMaskedProgram])
def test_a_model_that_knows_the_answer_writes_it(program: type) -> None:
    """Both samplers keep the given tokens, never write the extra one, and follow what the model is sure about."""
    truth = torch.randint(0, 9, (2, 16))

    class Knows(torch.nn.Module):
        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            scores = torch.nn.functional.one_hot(truth[:, : tokens.shape[1]], 10).float() * 50
            scores[..., 9] = 99.0  # the extra token looks best and must still not be written
            return scores

    p = program()
    p.latent = type("Space", (), {"vocabulary": 9})()
    p.order, p.x_name, p.keep, p.temperature, p.steps = ["tokens"], "tokens", 4, 1.0, 5
    p.draw = torch.Generator().manual_seed(0)
    assert torch.equal(p._write(Knows(), truth[:, :4], 16, []), truth)


def test_wrong_setups_are_explained(world: Path, tmp_path: Path) -> None:
    with pytest.raises(DataError, match="needs a trained tokenizer"):
        _run("token_masked", "masked_video_generator", world / "data", tmp_path / "a")
    options = {"autoencoder": str(world / "tokenizer")}
    with pytest.raises(DataError, match="keep must be"):
        _run("token_masked", "masked_video_generator", world / "data", tmp_path / "b", options={**options, "keep": 256})
    with pytest.raises(DataError, match="train one with the VAE program"):
        _run("flow_matching", "latent_video_dit", world / "data", tmp_path / "c", options=options)
    small = _template("video_token_writer")
    for node in small["definitions"]["Model"]["nodes"]:
        if node["id"] == "head":
            node["params"]["out_features"] = 100
    with pytest.raises(DataError, match="set its embedding and its last layer to 626"):
        run_program(
            ProgramParams(
                program="token_autoregressive",
                package=small,
                dataset_path=str(world / "data"),
                output_dir=str(tmp_path / "d"),
                device="cpu",
                options=options,
            )
        )


def test_the_rover_follows_actions_until_something_stops_it() -> None:
    frames = data_rover.drive((0, 0), [(2, 0)], ["right", "right", "up"])
    assert len(frames) == 8 and frames[0].tobytes() == frames[1].tobytes()
    assert frames[1].tobytes() != frames[3].tobytes()  # moved
    assert frames[3].tobytes() == frames[5].tobytes() == frames[7].tobytes()  # the rock, then the edge
