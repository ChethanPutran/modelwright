"""Sound as something a model can make, and back to sound.

A sample is either a log-mel spectrogram ``[1, mels, frames]``, 10 ms a frame with low frequencies in the first row, or
the waveform itself ``[1, length]``; both lie in [-1, 1]. A spectrogram has lost the phase of the sound: ``to_waves``
finds one that fits it (Griffin and Lim), which needs no trained vocoder and sounds a little hollow."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

from backend.core.engines.ml.modalities.audio.mel import (
    HOP_SECONDS,
    TOP_DB,
    fft_size,
    fit_length,
    log_mel_spectrogram,
    mel_filterbank,
    read_wav,
    resample,
)

SOUND_RATE = 8000  # samples per second of generated sound
MEL_AXES, WAVE_AXES = 3, 2  # [1, mels, frames], [1, length]
PHASE_PASSES = 32
MOMENTUM = 0.99  # of the fast Griffin-Lim algorithm
LOUDEST = 0.9
SHOWN_MELS = 64
PAUSE_SECONDS = 0.25  # between the sounds of one file
TINY = 1e-8


def is_sound_shape(shape: Sequence[int]) -> bool:
    return len(shape) in (MEL_AXES, WAVE_AXES) and int(shape[0]) == 1


def _hop() -> int:
    return round(SOUND_RATE * HOP_SECONDS)


def sound_array(rate: int, audio: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """A recording as the sample of ``shape`` a model reads: resampled, and trimmed or padded with silence."""
    audio = resample(audio, rate, SOUND_RATE)
    if len(shape) == WAVE_AXES:
        wave: np.ndarray = np.clip(fit_length(audio, int(shape[1])), -1, 1).astype(np.float32)[None]
        return wave
    mels, frames = int(shape[1]), int(shape[2])
    db = log_mel_spectrogram(fit_length(audio, (frames - 1) * _hop()), SOUND_RATE, mels)
    out: np.ndarray = (db[:, :frames] / TOP_DB * 2 + 1).astype(np.float32)[None]
    return out


def load_sounds(files: Sequence[Path], shape: Sequence[int]) -> np.ndarray:
    return np.stack([sound_array(*read_wav(f), shape) for f in files])


def spectrograms(samples: torch.Tensor) -> torch.Tensor:
    """``[N, 1, mels, frames]`` in [-1, 1] of samples in either form."""
    if samples.dim() == MEL_AXES + 1:
        return samples
    frames = samples.shape[-1] // _hop() + 1
    waves = torch.nan_to_num(samples.detach().float().cpu())[:, 0].numpy()
    return torch.from_numpy(np.stack([sound_array(SOUND_RATE, wave, [1, SHOWN_MELS, frames]) for wave in waves]))


def to_waves(samples: torch.Tensor, passes: int = PHASE_PASSES) -> np.ndarray:
    """``[N, length]`` waveforms of samples in either form; spectrograms come out at one loudness."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # many small transforms: on a busy machine several threads wait for each other
    try:
        return _to_waves(samples, passes)
    finally:
        torch.set_num_threads(threads)


def _to_waves(samples: torch.Tensor, passes: int) -> np.ndarray:
    x = torch.nan_to_num(samples.detach().float().cpu()).clamp(-1, 1)
    if x.dim() == WAVE_AXES + 1:
        return x[:, 0].numpy()
    n_fft, hop = fft_size(SOUND_RATE), _hop()
    power = 10 ** ((x[:, 0] - 1) / 2 * TOP_DB / 10)  # [N, mels, frames]
    power = torch.where(x[:, 0] <= -1 + 1e-3, 0.0, power)
    bank = torch.from_numpy(mel_filterbank(SOUND_RATE, n_fft, x.shape[2]))
    linear = _spread(bank, power).sqrt()  # [N, bins, frames]
    window = torch.hann_window(n_fft, periodic=False)
    length = (x.shape[-1] - 1) * hop

    def stft(wave: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = torch.stft(wave, n_fft, hop, window=window, pad_mode="constant", return_complex=True)
        return out

    def istft(spectrum: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = torch.istft(spectrum, n_fft, hop, window=window, length=length)
        return out

    angles = 2 * torch.pi * torch.rand(linear.shape, generator=torch.Generator().manual_seed(0))
    phase, before = torch.polar(torch.ones_like(linear), angles), torch.zeros_like(linear, dtype=torch.complex64)
    for _ in range(passes):
        now = stft(istft(linear * phase))
        ahead = now + MOMENTUM * (now - before)
        phase, before = ahead / ahead.abs().clamp(min=TINY), now
    waves = istft(linear * phase)
    peak = waves.abs().amax(1, keepdim=True)
    return (waves * torch.where(peak > TINY, LOUDEST / peak.clamp(min=TINY), 0.0)).numpy()


def _spread(bank: torch.Tensor, power: torch.Tensor, rounds: int = 40) -> torch.Tensor:
    """The non-negative power per frequency whose mel bands come closest to ``power`` (multiplicative updates)."""
    reached = bank.sum(0) > 0
    out = (bank.T @ power).clamp(min=TINY) * reached[None, :, None]
    target = bank.T @ power
    gram = bank.T @ bank
    for _ in range(rounds):
        out = out * target / (gram @ out).clamp(min=TINY * TINY)
    return out


def save_sounds(samples: torch.Tensor, path: Path) -> None:
    """The samples one after another in one 16-bit WAV file, with a pause between them."""
    pause = np.zeros(round(SOUND_RATE * PAUSE_SECONDS), dtype=np.float32)
    parts = [part for wave in to_waves(samples) for part in (wave, pause)][:-1]
    wavfile.write(path, SOUND_RATE, np.round(np.clip(np.concatenate(parts), -1, 1) * 32767).astype(np.int16))
