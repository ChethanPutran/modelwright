"""Audio: the mel filterbank, featurizing WAV folders into spectrogram images, and training a graph on them (CPU)."""

from __future__ import annotations

import base64
import copy
import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pytest
from first_party_plugins import registered, use
from PIL import Image
from scipy.io import wavfile

from backend.core.engines.ml.modalities import get_modality
from backend.core.engines.ml.modalities.audio.mel import (
    clip_image,
    fft_size,
    log_mel_spectrogram,
    mel_filterbank,
    read_wav,
    resample,
)
from backend.core.engines.ml.modalities.data import DataError
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig

use("modelwright-audio")
from modelwright_audio.modality import featurize


@pytest.fixture(scope="module", autouse=True)
def plugin() -> Iterator[None]:
    with registered("modelwright-audio"):
        yield


RATE = 8000
TONES = {"low": 300.0, "high": 2500.0}


def _tone(path: Path, hz: float, seconds: float = 0.25, rate: int = RATE, seed: int = 0, stereo: bool = False) -> Path:
    t = np.arange(int(seconds * rate)) / rate
    noise = np.random.default_rng(seed).normal(scale=0.02, size=t.shape)
    wave = 0.5 * np.sin(2 * np.pi * hz * t) + noise
    pcm = (wave * 32767).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, rate, np.stack([pcm, pcm], axis=1) if stereo else pcm)
    return path


def _clips(root: Path, per_class: int = 10) -> Path:
    for label, hz in TONES.items():
        for i in range(per_class):
            _tone(root / label / f"{i}.wav", hz * (1 + 0.03 * i), seed=i)
    return root


def _config(**overrides: object) -> FeaturizeConfig:
    return FeaturizeConfig(modality="audio", **{"sample_rate": RATE, "n_mels": 32, "clip_seconds": 0.25, **overrides})


def test_mel_filterbank_has_one_rising_triangle_per_band() -> None:
    n_fft = fft_size(16000)
    bank = mel_filterbank(16000, n_fft, 64)
    assert n_fft == 512 and bank.shape == (64, n_fft // 2 + 1)
    assert (bank >= 0).all() and (bank <= 1).all()
    assert (bank.sum(axis=1) > 0).all()  # no empty band at the low end
    peaks = bank.argmax(axis=1)
    assert (np.diff(peaks) >= 0).all() and peaks[-1] > peaks[0]
    widths = (bank > 0).sum(axis=1)
    assert widths[-1] > widths[0]  # mel bands widen with frequency


def test_log_mel_puts_a_tone_in_the_matching_band() -> None:
    t = np.arange(RATE) / RATE
    low = log_mel_spectrogram(np.sin(2 * np.pi * 300 * t).astype(np.float32), RATE, 32)
    high = log_mel_spectrogram(np.sin(2 * np.pi * 2500 * t).astype(np.float32), RATE, 32)
    assert low.shape == high.shape == (32, 101)  # 10 ms hop over one second, centred frames
    assert low.max() == 0 and low.min() >= -80
    assert low.mean(axis=1).argmax() < high.mean(axis=1).argmax()
    silent = log_mel_spectrogram(np.zeros(RATE, np.float32), RATE, 32)
    assert (silent == -80).all()


def test_read_wav_mixes_to_mono_and_resample_changes_the_rate(tmp_path: Path) -> None:
    rate, audio = read_wav(_tone(tmp_path / "s.wav", 440.0, seconds=0.5, rate=22050, stereo=True))
    assert rate == 22050 and audio.ndim == 1 and audio.dtype == np.float32 and np.abs(audio).max() <= 1
    assert len(resample(audio, rate, 16000)) == 8000


def test_featurize_writes_one_spectrogram_image_per_clip(tmp_path: Path) -> None:
    root = _clips(tmp_path / "clips", per_class=3)
    _tone(root / "low" / "long.wav", 300.0, seconds=1.0, rate=44100)  # resampled and trimmed to the same width
    reports: list[float] = []
    result = featurize(str(root), tmp_path / "out", _config(), report=lambda p, m: reports.append(p))
    assert result["stats"]["classes"] == {"high": 3, "low": 4}
    assert result["stats"]["image_size"] == [1, 32, 26]
    images = sorted((tmp_path / "out").rglob("*.png"))
    assert len(images) == 7
    with Image.open(images[0]) as img:
        assert img.mode == "L" and img.size == (26, 32)
    assert reports[-1] == pytest.approx(95) and "7 clips in 2 classes" in result["summary"]


@pytest.mark.parametrize(
    ("layout", "message"),
    [
        ({}, "has no WAV clips"),
        ({"a/1.wav": True}, "at least 2 class folders"),
        ({"a/1.wav": True, "b/2.mp3": False}, r"Only WAV clips are read; convert or remove b/2\.mp3"),
        ({"a/1.wav": True, "b/2.wav": False}, "2.wav is not a readable WAV file"),
    ],
)
def test_featurize_explains_unusable_folders(tmp_path: Path, layout: dict[str, bool], message: str) -> None:
    root = tmp_path / "clips"
    root.mkdir()
    for rel, is_wav in layout.items():
        if is_wav:
            _tone(root / rel, 440.0)
        else:
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_bytes(b"not audio")
    with pytest.raises(DataError, match=message):
        featurize(str(root), tmp_path / "out", _config())
    with pytest.raises(DataError, match="Audio folder not found"):
        featurize(str(tmp_path / "missing"), tmp_path / "out", _config())


def test_spectrograms_train_a_graph_classifier(tmp_path: Path) -> None:
    from backend.core.engines.ml.backends import backend_for
    from backend.core.engines.model_studio.templates import get_template
    from backend.core.engines.model_studio.trainer import GraphTrainingParams, train_graph

    assert backend_for("audio", "classification").name == "torch-graph"
    out = featurize(str(_clips(tmp_path / "clips", per_class=20)), tmp_path / "spec", _config())
    template = get_template("small_resnet_cnn")
    assert template is not None
    package = copy.deepcopy(template["package"])
    head = next(n for n in package["definitions"]["Model"]["nodes"] if n["id"] == "head")
    head["params"]["out_features"] = 2
    result = train_graph(
        GraphTrainingParams(
            package=package,
            dataset_path=out["output_path"],
            output_dir=str(tmp_path / "model"),
            # Small batches and no early stop: the template's BatchNorm running statistics need enough updates
            # before eval mode tells two spectrograms that differ only in one bright band apart.
            batch_size=4,
            num_epochs=10,
            learning_rate=3e-3,
            early_stopping_patience=0,
        )
    )
    assert result["data_kind"] == "image_folder" and result["classes"] == ["high", "low"]
    assert result["metrics"]["val_accuracy"] >= 0.75
    spec = json.loads((tmp_path / "model" / "spec.json").read_text())
    assert spec["audio"] == {"sample_rate": RATE, "clip_seconds": 0.25, "n_mels": 32}  # from the featurize stage


def test_a_served_audio_model_takes_raw_wav_clips(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The server turns a WAV clip into the featurize stage's spectrogram: its prediction is the one for that image."""
    from model_studio.test_graph_model_stages import _server

    from backend.core.engines.ml.runtime import graph_runtime
    from backend.core.engines.ml.serving.deploy import build_context, usage

    test_spectrograms_train_a_graph_classifier(tmp_path)
    model = tmp_path / "model"
    ctx = build_context(str(model), tmp_path / "ctx")
    dockerfile = (ctx / "Dockerfile").read_text()
    assert "server_metrics.py audio_mel.py /app/" in dockerfile and " scipy==" in dockerfile
    client = _server(ctx, monkeypatch)
    assert client.get("/info").json()["audio"]["n_mels"] == 32

    # A clip at another sample rate and in stereo: resampled and mixed as in featurize.
    clips = [_tone(tmp_path / "new" / f"{label}.wav", hz, rate=16000, stereo=True) for label, hz in TONES.items()]
    blobs = [base64.b64encode(c.read_bytes()).decode() for c in clips]
    preds = client.post("/predict", json={"audio": blobs}).json()["predictions"]
    expected = []
    for clip in clips:
        pixels = clip_image(clip, RATE, 0.25, 32)
        expected.append(graph_runtime.load(model).predict_images([Image.fromarray(pixels)])[0]["label"])
    assert [p["label"] for p in preds] == expected == ["low", "high"]

    bad = client.post("/predict", json={"audio": [base64.b64encode(b"not a wav").decode()]})
    assert bad.status_code == 400 and "clip 1 is not a readable WAV file" in bad.json()["detail"]
    assert client.post("/predict", json={"audio": blobs * 9}).status_code == 400  # over MAX_CLIPS
    assert "base64 -w0 clip.wav" in usage("http://localhost:1", str(model))["predict_audio"]


@pytest.mark.asyncio
async def test_featurize_handler_runs_the_audio_featurizer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.common.job_models import FeaturizeJob
    from backend.core.features.stages.featurize import FeaturizeHandler
    from backend.core.pipeline.engine.handlers import base_handler
    from backend.core.platform.config import settings

    monkeypatch.setattr(settings, "DATA_STORAGE_PATH", tmp_path)
    monkeypatch.setattr(base_handler.manager, "broadcast_to_all_clients", AsyncMock())
    monkeypatch.setattr(base_handler.manager, "notify_job_update", AsyncMock())
    job = FeaturizeJob(config=_config(dataset_path=str(_clips(tmp_path / "clips", per_class=2))))
    result = await FeaturizeHandler().execute(job)
    assert Path(result["output_path"]).is_dir() and result["dataset_path"] == result["output_path"]
    assert job.status.value == "completed" and "4 clips in 2 classes" in result["summary"]


def test_audio_is_registered_with_its_catalog_fields() -> None:
    from backend.core.engines.ml.tasks import check_task
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    assert get_modality("audio").available and get_modality("audio").featurize is featurize
    check_task("audio", "classification")
    stage = next(s for s in stage_catalog() if s["id"] == "featurize")
    fields = {f["key"]: f for f in stage["fields"] + stage["advancedFields"]}
    for key in ("sample_rate", "clip_seconds", "n_mels"):
        assert fields[key]["showWhen"] == {"modality": ["audio"]}
        assert fields[key]["default"] == FeaturizeConfig.model_fields[key].default
