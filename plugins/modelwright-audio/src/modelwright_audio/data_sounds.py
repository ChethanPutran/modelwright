"""Synthesised sound effects with descriptions, for the samples of audio generation: bells, beeps, sirens, lasers, drums and
gusts of wind, high or low, near or far. Made with arithmetic, not recorded. Deterministic, same contract as ``data``."""

from __future__ import annotations

import io
import json
import wave
import zipfile

import numpy as np

SOUNDS = 600
RATE = 8000
SECONDS = 1.27
PITCHES = {"high": 2.0, "low": 1.0}
BEEP_SHARE = 0.5  # of the time a beep is on
KINDS = ("bell", "beep", "siren", "laser", "drum", "wind")


def _time() -> np.ndarray:
    return np.arange(round(RATE * SECONDS)) / RATE


def _tone(frequency: np.ndarray | float) -> np.ndarray:
    step = np.broadcast_to(np.asarray(frequency, dtype=np.float64), _time().shape)
    return np.asarray(np.sin(2 * np.pi * np.cumsum(step) / RATE))


def effect(kind: str, pitch: str, rng: np.random.Generator) -> np.ndarray:
    """One sound in [-1, 1], a little different every time."""
    t, high = _time(), PITCHES[pitch]
    wobble = rng.uniform(0.94, 1.06)
    if kind == "bell":
        base = 420 * high * wobble
        out = sum(
            _tone(base * part) * np.exp(-t * decay) / n
            for n, (part, decay) in enumerate([(1, 3), (2.76, 5), (4.1, 8)], 1)
        )
    elif kind == "beep":
        gate = (t * rng.uniform(4.6, 5.4)) % 1 < BEEP_SHARE
        out = _tone(520 * high * wobble) * gate
    elif kind == "siren":
        out = _tone(high * wobble * (450 + 150 * np.sin(2 * np.pi * t * rng.uniform(1.6, 2.2))))
    elif kind == "laser":
        out = _tone(high * wobble * (300 + 1300 * np.exp(-t * rng.uniform(6, 8)))) * np.exp(-t * 4)
    elif kind == "drum":
        hits = np.zeros_like(t)
        for start in np.arange(0, SECONDS, rng.uniform(0.38, 0.46)):
            since = np.clip(t - start, 0, None)
            hit = _tone(high * wobble * 90 * (1 + np.exp(-since * 30))) + 0.3 * rng.normal(size=len(t)) * np.exp(
                -since * 60
            )
            hits = hits + hit * np.exp(-since * 12) * (t >= start)
        out = hits
    else:
        spectrum = np.fft.rfft(rng.normal(size=len(t)))
        f = np.fft.rfftfreq(len(t), 1 / RATE)
        centre = 600 * high * wobble
        out = np.fft.irfft(spectrum * np.exp(-(((f - centre) / (0.35 * centre)) ** 2)), len(t))
        out = out * (0.55 + 0.45 * np.sin(2 * np.pi * t * rng.uniform(0.7, 1.0) - np.pi / 2))
    out = np.asarray(out) + 0.002 * rng.normal(size=len(t))
    return np.asarray(0.8 * out / np.abs(out).max())


def wav_bytes(samples: np.ndarray, rate: int = RATE) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(rate)
        clip.writeframes(np.round(np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return buffer.getvalue()


def effects_zip(seed: int = 41) -> tuple[str, bytes]:
    """``audio/<n>.wav`` and a ``manifest.jsonl`` of audio and transcript (the description, such as "a high bell")."""
    rng = np.random.default_rng(seed)
    buffer = io.BytesIO()
    rows = []
    with zipfile.ZipFile(buffer, "w") as archive:
        for i in range(SOUNDS):
            kind, pitch = KINDS[i % len(KINDS)], str(rng.choice(list(PITCHES)))
            name = f"audio/{i:03d}.wav"
            archive.writestr(zipfile.ZipInfo(name), wav_bytes(effect(kind, pitch, rng)), zipfile.ZIP_DEFLATED)
            rows.append(json.dumps({"audio": name, "transcript": f"a {pitch} {kind}"}))
        archive.writestr(zipfile.ZipInfo("manifest.jsonl"), "\n".join(rows))
    return "sound_effects.zip", buffer.getvalue()
