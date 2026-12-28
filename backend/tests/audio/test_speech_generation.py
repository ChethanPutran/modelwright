"""Speech and music as tokens: the neural codec, the sound tokenizer and the decoders that write from a text or a recording."""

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
from torch import nn

from backend.core.engines.ml.runtime.pictures import list_sounds
from backend.core.engines.ml.training.programs import ProgramParams, run_program
from backend.core.engines.model_studio.codegen import generate
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.templates import get_template
from backend.core.engines.model_studio.token_programs import spectral_loss
from backend.core.engines.model_studio.validator import analyze

use("modelwright-audio")
from modelwright_audio import data_speech
from modelwright_audio.data_sounds import RATE, wav_bytes
from modelwright_audio.templates_speech import SOUND_TOKENS, TOKENS, WAVE, WAVE_TOKENS, speech_templates


@pytest.fixture(scope="module", autouse=True)
def plugin() -> Iterator[None]:
    with registered("modelwright-audio"):
        yield


def _template(name: str) -> dict[str, Any]:
    template = get_template(name)
    assert template is not None
    return copy.deepcopy(template["package"])


def _run(program: str, name: str, data: Path, out: Path, **options: Any) -> dict[str, Any]:
    return run_program(
        ProgramParams(
            program=program,
            package=_template(name),
            dataset_path=str(data),
            output_dir=str(out),
            device="cpu",
            batch_size=4,
            num_epochs=1,
            learning_rate=1e-3,
            validation_split=0.25,
            options=options,
        )
    )


@pytest.fixture(scope="module")
def digits(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Eight pairs of recordings, English and Spanish, and a sound tokenizer trained on them for a moment."""
    folder = tmp_path_factory.mktemp("digits")
    (folder / "data" / "audio").mkdir(parents=True)
    rng, rows = np.random.default_rng(0), []
    pairs = list(zip(data_speech.ENGLISH, data_speech.SPANISH, strict=True))
    for language, sounds in enumerate((data_speech.ENGLISH, data_speech.SPANISH)):
        said = [data_speech.Utterance([pairs[i][language]], sounds, 120) for i in range(8)]
        for i, recording in enumerate(data_speech.speak(said, rng)):
            (folder / "data" / "audio" / f"{i}_{language}.wav").write_bytes(wav_bytes(recording))
    rows = [{"audio": f"audio/{i}_0.wav", "transcript": pairs[i][0], "target": f"audio/{i}_1.wav"} for i in range(8)]
    (folder / "data" / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    result = _run("tokenizer", "sound_tokenizer", folder / "data", folder / "tokenizer")
    assert result["data_kind"] == "tokenizer_audio" and result["vocabulary"] == TOKENS
    return folder


@pytest.mark.parametrize("name", [t["id"] for t in speech_templates()])
def test_templates_validate_count_their_weights_and_train_all_of_them(name: str) -> None:
    a = analyze(ModelPackage.model_validate(_template(name)))
    assert not a.errors, [d.message for d in a.errors]
    scope: dict[str, Any] = {"__name__": "generated"}
    exec(compile(generate(a)["files"]["model.py"], "<model>", "exec"), scope)  # code the platform generated
    torch.manual_seed(0)
    model = scope["build_model"]()
    assert sum(p.numel() for p in model.parameters()) == sum(a.param_counts.values())
    if name in ("neural_codec", "sound_tokenizer"):
        sound = torch.randn(2, 1, WAVE) if name == "neural_codec" else torch.randn(2, 1, 64, 128)
        out, codes = model(sound)
        assert out.shape == sound.shape
        assert codes.flatten(1).shape == (2, WAVE_TOKENS if name == "neural_codec" else SOUND_TOKENS)
    else:
        inputs = [torch.randint(0, TOKENS + 1, (2, 20))]
        if name in ("speech_writer", "music_writer"):
            inputs.append(torch.randint(0, 259, (2, 12)))
        elif name == "speech_translator":
            inputs.append(torch.randn(2, 1, 64, 128))
        out = model(*inputs)
        assert out.shape == (2, 20, TOKENS + 1)
    out.square().mean().backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []


def test_sound_tokens_come_moment_after_moment() -> None:
    """The first tokens of a sound belong to its beginning, so a writer makes it from left to right."""
    a = analyze(ModelPackage.model_validate(_template("sound_tokenizer")))
    scope: dict[str, Any] = {"__name__": "generated"}
    exec(compile(generate(a)["files"]["model.py"], "<model>", "exec"), scope)  # code the platform generated
    model = scope["build_model"]().eval()
    for module in model.modules():  # a norm over the whole sound mixes its moments
        if isinstance(module, nn.GroupNorm):
            module.forward = lambda x: x  # type: ignore[method-assign]
    sound = torch.randn(1, 1, 64, 128)
    other = sound.clone()
    other[..., 96:] = torch.randn(1, 1, 64, 32)
    first, second = model(sound)[1].flatten(1)[0], model(other)[1].flatten(1)[0]
    changed = (first != second).nonzero().flatten()
    assert changed.numel() and int(changed.min()) >= SOUND_TOKENS // 2


def test_the_transposed_convolution_matches_pytorch() -> None:
    params = {"in_channels": 3, "out_channels": 5, "kernel_size": 8, "stride": 4, "padding": 2, "output_padding": 1}
    package = {
        "name": "up",
        "symbols": {"B": {"example": 2}},
        "submodels": {"model": {"definition": "Main"}},
        "definitions": {
            "Main": {
                "inputs": [{"name": "x", "type": {"dtype": "float32", "shape": ["B", 3, 16]}}],
                "outputs": [{"name": "y"}],
                "nodes": [{"id": "up", "op": "core.nn.ConvTranspose1d@1", "params": params}],
                "edges": [{"src": "$in:x", "dst": "up:x"}, {"src": "up:out", "dst": "$out:y"}],
            }
        },
    }
    a = analyze(ModelPackage.model_validate(package))
    assert not a.errors, [d.message for d in a.errors]
    layer = nn.ConvTranspose1d(**params)
    assert sum(a.param_counts.values()) == sum(p.numel() for p in layer.parameters())
    assert [a.env.concrete(d) for d in a.types["up", "out"].shape] == list(layer(torch.randn(2, 3, 16)).shape)


def test_the_spectral_loss_forgives_a_shift_that_samples_do_not() -> None:
    t = torch.arange(WAVE) / RATE
    tone, shifted, other = (torch.sin(2 * torch.pi * f * t + p)[None] for f, p in ((440, 0), (440, torch.pi), (900, 0)))
    assert spectral_loss(tone, tone) == 0
    assert spectral_loss(tone, shifted) < 0.2 * spectral_loss(tone, other)
    assert (tone - shifted).square().mean() > (tone - other).square().mean()


def test_a_codec_turns_waveforms_into_tokens_and_a_writer_makes_new_ones(digits: Path, tmp_path: Path) -> None:
    codec = _run("tokenizer", "neural_codec", digits / "data", tmp_path / "codec")
    assert codec["data_kind"] == "tokenizer_audio" and list_sounds(tmp_path / "codec")
    made = _run(
        "token_autoregressive",
        "sound_token_writer",
        digits / "data",
        tmp_path / "out",
        autoencoder=str(tmp_path / "codec"),
    )
    assert made["token_grid"] == [WAVE_TOKENS] and made["data_kind"] == "token_autoregressive_audio"
    assert list_sounds(tmp_path / "out")


@pytest.mark.parametrize(
    ("name", "input_map", "target", "condition"),
    [("speech_writer", "text:transcript", "audio", "text"), ("speech_translator", "source:audio", "target", "source")],
)
def test_speech_is_written_from_a_text_or_a_recording(
    digits: Path, tmp_path: Path, name: str, input_map: str, target: str, condition: str
) -> None:
    options = {"autoencoder": str(digits / "tokenizer"), "input_map": input_map, "target_field": target}
    result = _run("token_autoregressive", name, digits / "data", tmp_path / "out", **options)
    assert result["conditions"] == [condition] and result["token_grid"] == [32, 4]
    assert ("source_psnr" in result) == (condition == "source")
    assert list_sounds(tmp_path / "out")


def test_speech_is_the_same_every_time_and_voices_differ() -> None:
    said = [data_speech.Utterance(["three"], data_speech.ENGLISH, pitch) for pitch in (100.0, 180.0)]
    first, second = (data_speech.speak(said, np.random.default_rng(1)) for _ in range(2))
    assert np.array_equal(first, second) and first.shape == (2, round(RATE * data_speech.SECONDS))
    assert (
        np.allclose(np.abs(first).max(1), 0.8)
        and np.abs(first[:, -400:]).max() < 1e-6
        and np.abs(first[0] - first[1]).max() > 0.1
    )
    spelled = {p for sounds in (data_speech.ENGLISH, data_speech.SPANISH) for word in sounds.values() for p in word}
    assert spelled <= set(data_speech.PHONES)


def test_a_rising_tune_rises() -> None:
    tune = data_speech.tune("flute", "slow", "rising", np.random.default_rng(0))
    third = round(RATE * data_speech.SECONDS) // 3
    peaks = [int(np.abs(np.fft.rfft(tune[i * third : (i + 1) * third])).argmax()) for i in range(3)]
    assert peaks == sorted(peaks) and len(set(peaks)) == 3
