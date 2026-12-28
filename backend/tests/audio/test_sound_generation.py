"""Sound as model output: spectrograms and back, and the diffusion Transformers that make sounds."""

from __future__ import annotations

import copy
import io
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from first_party_plugins import registered, use
from scipy.io import wavfile

from backend.core.engines.ml.modalities.audio.sound import (
    SOUND_RATE,
    is_sound_shape,
    save_sounds,
    sound_array,
    to_waves,
)
from backend.core.engines.ml.runtime.pictures import list_sounds
from backend.core.engines.ml.runtime.records import CorpusError, image_opener
from backend.core.engines.ml.training.programs import ProgramParams, run_program
from backend.core.engines.model_studio.codegen import generate
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.templates import get_template
from backend.core.engines.model_studio.validator import analyze

use("modelwright-audio")
from modelwright_audio import data_sounds
from modelwright_audio.templates_sound import audio_templates


@pytest.fixture(scope="module", autouse=True)
def plugin() -> Iterator[None]:
    with registered("modelwright-audio"):
        yield


SHAPE = [1, 64, 128]


def _template(name: str) -> dict[str, Any]:
    template = get_template(name)
    assert template is not None
    return copy.deepcopy(template["package"])


def _tone(frequency: float, rate: int = SOUND_RATE, seconds: float = 1.27) -> np.ndarray:
    t = np.arange(round(rate * seconds)) / rate
    return np.asarray(0.5 * np.sin(2 * np.pi * frequency * t), dtype=np.float32)


@pytest.fixture(scope="module")
def sounds(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("sounds")
    (folder / "audio").mkdir()
    rng, rows = np.random.default_rng(0), []
    for i, kind in enumerate(data_sounds.KINDS * 2):
        (folder / "audio" / f"{i}.wav").write_bytes(data_sounds.wav_bytes(data_sounds.effect(kind, "high", rng)))
        rows.append({"audio": f"audio/{i}.wav", "transcript": f"a high {kind}"})
    (folder / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return folder


def _run(name: str, data: Path, out: Path, **options: Any) -> dict[str, Any]:
    return run_program(
        ProgramParams(
            program="flow_matching",
            package=_template(name),
            dataset_path=str(data),
            output_dir=str(out),
            device="cpu",
            batch_size=4,
            num_epochs=1,
            learning_rate=1e-3,
            validation_split=0.25,
            options={"steps": 2, **options},
        )
    )


@pytest.mark.parametrize("frequency", [220.0, 440.0, 1500.0])
def test_a_tone_survives_its_spectrogram(frequency: float) -> None:
    sample = sound_array(SOUND_RATE, _tone(frequency), SHAPE)
    assert sample.shape == tuple(SHAPE) and sample.min() >= -1 and sample.max() == 1
    wave = to_waves(torch.from_numpy(sample)[None])[0]
    peak = np.abs(np.fft.rfft(wave)).argmax() * SOUND_RATE / len(wave)
    assert abs(peak - frequency) < 0.03 * frequency
    again = sound_array(SOUND_RATE, wave, SHAPE)
    assert np.abs(again - sample).mean() * 40 < 2  # decibels


def test_waveforms_and_other_rates_are_read_too() -> None:
    wave = sound_array(16000, _tone(440.0, rate=16000), [1, 4000])
    assert wave.shape == (1, 4000)
    assert np.allclose(to_waves(torch.from_numpy(wave)[None])[0], wave[0])
    assert np.abs(np.fft.rfft(wave[0])).argmax() * SOUND_RATE / 4000 == 440
    assert is_sound_shape([1, 64, 128]) and is_sound_shape([1, 4000]) and not is_sound_shape([3, 32, 32])


def test_silence_stays_silent_and_sounds_share_one_file(tmp_path: Path) -> None:
    quiet = torch.full((1, *SHAPE), -1.0)
    assert not to_waves(quiet).any()
    loud = torch.from_numpy(sound_array(SOUND_RATE, _tone(440.0), SHAPE))[None]
    save_sounds(torch.cat([loud, quiet]), tmp_path / "two.wav")
    rate, samples = wavfile.read(tmp_path / "two.wav")
    assert rate == SOUND_RATE and samples.dtype == np.int16
    assert len(samples) == 2 * 127 * 80 + SOUND_RATE // 4 and np.abs(samples[: 127 * 80]).max() > 20000


@pytest.mark.parametrize("name", [t["id"] for t in audio_templates()])
def test_templates_validate_and_train_every_weight(name: str) -> None:
    a = analyze(ModelPackage.model_validate(_template(name)))
    assert not a.errors, [d.message for d in a.errors]
    scope: dict[str, Any] = {"__name__": "generated"}
    exec(compile(generate(a)["files"]["model.py"], "<model>", "exec"), scope)  # code the platform generated
    torch.manual_seed(0)
    model = scope["build_model"]()
    assert sum(p.numel() for p in model.parameters()) == sum(a.param_counts.values())
    for module in model.modules():  # open the zero-initialised gates so gradients reach every layer
        if isinstance(module, torch.nn.Linear) and not module.weight.any():
            torch.nn.init.normal_(module.weight, std=0.02)
    inputs = [torch.randn(2, *SHAPE), torch.tensor([3.0, 40.0])]
    if name == "sound_effects":
        inputs.append(torch.randint(0, 259, (2, 12)))
    out = model(*inputs)
    assert out.shape == (2, *SHAPE)
    out.square().mean().backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []


def test_a_folder_of_sounds_trains_a_generator(sounds: Path, tmp_path: Path) -> None:
    result = _run("audio_dit", sounds, tmp_path / "out")
    assert result["data_kind"] == "flow_matching_audio" and result["dataset_rows"] == 12 and result["moment_gap"] > 0
    assert json.loads((tmp_path / "out" / "spec.json").read_text())["sound_rate"] == SOUND_RATE
    heard = list_sounds(tmp_path / "out")
    assert heard and wavfile.read(io.BytesIO(list(heard.values())[-1].read_bytes()))[0] == SOUND_RATE


def test_a_description_is_a_condition(sounds: Path, tmp_path: Path) -> None:
    options = {"input_map": "instruction:transcript", "target_field": "audio"}
    result = _run("sound_effects", sounds, tmp_path / "out", **options)
    assert result["data_kind"] == "flow_matching_audio" and result["conditions"] == ["instruction"]
    assert list_sounds(tmp_path / "out")


def test_a_recording_that_cannot_be_read_is_named(tmp_path: Path) -> None:
    (tmp_path / "bad.wav").write_bytes(b"not a recording")
    for name in ("bad.wav", "missing.wav"):
        with pytest.raises(CorpusError, match=name):
            image_opener(tmp_path)(name, sound=SHAPE)


def test_effects_are_the_same_every_time_and_high_ones_are_higher() -> None:
    def centre(pitch: str) -> float:
        power = np.abs(np.fft.rfft(data_sounds.effect("siren", pitch, np.random.default_rng(1)))) ** 2
        return float((power * np.arange(len(power))).sum() / power.sum())

    assert centre("high") > 1.5 * centre("low")
    first, second = (data_sounds.effect("bell", "low", np.random.default_rng(3)) for _ in range(2))
    assert np.array_equal(first, second) and np.abs(first).max() <= 0.8
