"""Signal processing for audio clips with numpy and scipy only: read a WAV file, mix to mono, resample, and compute a
log-mel spectrogram (the mel filterbank is built here; torchaudio and librosa are not dependencies).

Standalone on purpose: it never imports ``backend``. A graph model trained on spectrograms is served with this file
copied next to its server (as ``audio_mel.py``), so ``/predict`` turns a raw WAV clip into the image the model was
trained on with the code the featurize stage used.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import gcd
from pathlib import Path
from typing import BinaryIO

import numpy as np

WINDOW_SECONDS = 0.025  # 25 ms analysis window, the usual speech/keyword setting
HOP_SECONDS = 0.010  # 10 ms between frames
TOP_DB = 80.0  # dynamic range kept below the loudest bin of a clip
SOUND_RATE = 8000  # samples per second of a recording as a model input or output (``sound_array``)
MEL_AXES, WAVE_AXES = 3, 2  # [1, mels, frames], [1, length]
_POWER_FLOOR = 1e-10  # keeps log10 finite on silent bins
_INT_SCALES = {np.dtype(np.int16): 32768.0, np.dtype(np.int32): 2147483648.0}
_UINT8_CENTER = 128.0


class AudioError(ValueError):
    """The clip cannot be read as audio."""


def read_wav(source: Path | BinaryIO, name: str = "") -> tuple[int, np.ndarray]:
    """(sample rate, mono float32 samples in ``[-1, 1]``) of a PCM or float WAV file (a path or an open binary file)."""
    from scipy.io import wavfile

    try:
        rate, samples = wavfile.read(source)
    except (ValueError, OSError) as err:
        label = name or (source.name if isinstance(source, Path) else "the clip")
        raise AudioError(f"{label} is not a readable WAV file ({err})") from err
    if samples.dtype == np.uint8:
        audio = (samples.astype(np.float32) - _UINT8_CENTER) / _UINT8_CENTER
    elif samples.dtype in _INT_SCALES:
        audio = samples.astype(np.float32) / _INT_SCALES[samples.dtype]
    else:
        audio = samples.astype(np.float32)
    if audio.ndim > 1:  # [samples, channels]
        audio = audio.mean(axis=1)
    return int(rate), audio


def resample(audio: np.ndarray, rate: int, target_rate: int) -> np.ndarray:
    if rate == target_rate:
        return audio
    from scipy.signal import resample_poly

    common = gcd(rate, target_rate)
    return np.asarray(resample_poly(audio, target_rate // common, rate // common), dtype=np.float32)


def fit_length(audio: np.ndarray, length: int) -> np.ndarray:
    """Trim or zero-pad at the end, so every clip gives a spectrogram of the same width."""
    if len(audio) >= length:
        return audio[:length]
    return np.pad(audio, (0, length - len(audio)))


def hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def fft_size(sample_rate: int) -> int:
    """The smallest power of two that holds one analysis window."""
    window = max(2, round(sample_rate * WINDOW_SECONDS))
    return 1 << (window - 1).bit_length()


def mel_filterbank(sample_rate: int, n_fft: int, n_mels: int) -> np.ndarray:
    """``[n_mels, n_fft // 2 + 1]`` triangular filters, evenly spaced on the (HTK) mel scale from 0 Hz to Nyquist."""
    edges = mel_to_hz(np.linspace(0.0, float(hz_to_mel(sample_rate / 2)), n_mels + 2))
    bins = np.linspace(0.0, sample_rate / 2, n_fft // 2 + 1)
    left, center, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    rising = (bins - left) / (center - left)
    falling = (right - bins) / (right - center)
    return np.asarray(np.maximum(0.0, np.minimum(rising, falling)), dtype=np.float32)


def log_mel_spectrogram(audio: np.ndarray, sample_rate: int, n_mels: int) -> np.ndarray:
    """``[n_mels, frames]`` power in dB relative to the clip's loudest bin, clipped to ``[-TOP_DB, 0]``."""
    n_fft = fft_size(sample_rate)
    hop = max(1, round(sample_rate * HOP_SECONDS))
    padded = np.pad(audio, n_fft // 2)  # centre the frames, as the usual STFT does
    if len(padded) < n_fft:
        padded = np.pad(padded, (0, n_fft - len(padded)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop]
    power = np.abs(np.fft.rfft(frames * np.hanning(n_fft), axis=-1)) ** 2  # [frames, bins]
    mel = mel_filterbank(sample_rate, n_fft, n_mels) @ power.T
    if mel.max() <= _POWER_FLOOR:  # silence: the floor, not 0 dB relative to itself
        return np.full(mel.shape, -TOP_DB, dtype=np.float32)
    db: np.ndarray = 10.0 * np.log10(np.maximum(mel, _POWER_FLOOR))
    return np.asarray(np.clip(db - db.max(), -TOP_DB, 0.0), dtype=np.float32)


def spectrogram_image(db: np.ndarray) -> np.ndarray:
    """A ``[-TOP_DB, 0]`` dB spectrogram as an 8-bit image, low frequencies at the bottom."""
    pixels = np.round((db + TOP_DB) / TOP_DB * 255.0)
    return np.asarray(pixels[::-1], dtype=np.uint8)


def clip_image(source: Path | BinaryIO, sample_rate: int, clip_seconds: float, n_mels: int, name: str = "") -> np.ndarray:
    """A WAV clip as the featurize stage's 8-bit spectrogram: resampled, trimmed or padded to ``clip_seconds``."""
    rate, samples = read_wav(source, name)
    audio = fit_length(resample(samples, rate, sample_rate), max(1, round(clip_seconds * sample_rate)))
    return spectrogram_image(log_mel_spectrogram(audio, sample_rate, n_mels))


def sound_hop() -> int:
    return round(SOUND_RATE * HOP_SECONDS)


def sound_array(rate: int, audio: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """A recording as the sample of ``shape`` a model reads: resampled, and trimmed or padded with silence."""
    audio = resample(audio, rate, SOUND_RATE)
    if len(shape) == WAVE_AXES:
        wave: np.ndarray = np.clip(fit_length(audio, int(shape[1])), -1, 1).astype(np.float32)[None]
        return wave
    mels, frames = int(shape[1]), int(shape[2])
    db = log_mel_spectrogram(fit_length(audio, (frames - 1) * sound_hop()), SOUND_RATE, mels)
    out: np.ndarray = (db[:, :frames] / TOP_DB * 2 + 1).astype(np.float32)[None]
    return out
