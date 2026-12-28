"""Synthesised robot speech and small tunes, for the samples that make speech and music.

Speech: a buzz or a hiss through three resonances that glide from sound to sound, the oldest way to make a machine talk.
It says two digits, in English or Spanish, in a voice of its own height. Tunes: a few notes of a named instrument, slow or
fast, going up, down or around. Deterministic, same contract as ``data``."""

from __future__ import annotations

import io
import json
import zipfile
from typing import NamedTuple

import numpy as np

from backend.core.features.samples.data_sounds import RATE, SECONDS, wav_bytes


class Phone(NamedTuple):
    formants: tuple[int, int, int]
    voice: float  # loudness of the buzz
    hiss: float  # loudness of the noise
    length: float  # relative to a vowel


PHONES: dict[str, Phone] = {
    "a": Phone((750, 1300, 2500), 1.0, 0.0, 1.0),
    "e": Phone((480, 1900, 2550), 1.0, 0.0, 1.0),
    "i": Phone((300, 2250, 2950), 1.0, 0.0, 1.0),
    "o": Phone((500, 900, 2450), 1.0, 0.0, 1.0),
    "u": Phone((320, 850, 2250), 1.0, 0.0, 1.0),
    "V": Phone((640, 1200, 2400), 1.0, 0.0, 0.9),  # the vowel of "one"
    "n": Phone((260, 1450, 2450), 0.45, 0.0, 0.6),
    "r": Phone((400, 1150, 1600), 0.7, 0.0, 0.5),
    "w": Phone((300, 650, 2200), 0.6, 0.0, 0.5),
    "v": Phone((280, 1100, 2300), 0.35, 0.12, 0.5),
    "z": Phone((280, 1700, 3300), 0.3, 0.3, 0.6),
    "s": Phone((1800, 2900, 3700), 0.0, 0.6, 0.7),
    "S": Phone((1500, 2200, 3100), 0.0, 0.6, 0.6),  # "ch"
    "f": Phone((900, 1900, 3300), 0.0, 0.3, 0.6),
    "T": Phone((1200, 2100, 3600), 0.0, 0.22, 0.6),  # "th"
    "t": Phone((1700, 2600, 3500), 0.0, 0.7, 0.2),
    "k": Phone((1200, 1900, 2600), 0.0, 0.7, 0.2),
    "d": Phone((350, 1700, 2600), 0.6, 0.2, 0.3),
    "_": Phone((500, 1500, 2500), 0.0, 0.0, 0.25),  # the closed mouth before a t, k or d
}
ENGLISH = {
    "zero": "ziro", "one": "wVn", "two": "_tu", "three": "Tri", "four": "for", "five": "faiv", "six": "si_ks",
    "seven": "sevVn", "eight": "ei_t", "nine": "nain",
}  # fmt: skip
SPANISH = {
    "cero": "sero", "uno": "uno", "dos": "_dos", "tres": "_tres", "cuatro": "_kwatro", "cinco": "sin_ko", "seis": "seis",
    "siete": "siete", "ocho": "o_So", "nueve": "nweve",
}  # fmt: skip
SPOKEN, TRANSLATED, TUNES = 1000, 800, 600
FRAME = 40  # samples between two settings of the mouth: 5 ms
BANDWIDTHS = (80, 110, 160)
GLIDE = 7  # settings, about the 35 ms a mouth needs from one sound to the next
SPEECH_SHARE = 0.92  # of the recording; the rest is silence

INSTRUMENTS = {"flute": (1.0, 0.15, 0.05), "organ": (1.0, 0.7, 0.5, 0.35), "guitar": (1.0, 0.6, 0.4, 0.3, 0.2)}
TEMPOS = {"slow": 3, "fast": 6}
SCALE = (0, 2, 4, 5, 7, 9, 11, 12)  # a major scale, in semitones
ROOT = 262.0


class Utterance(NamedTuple):
    words: list[str]
    sounds: dict[str, str]
    pitch: float


def speak(utterances: list[Utterance], rng: np.random.Generator) -> np.ndarray:
    """``[N, samples]``: a recording of ``SECONDS`` for every utterance. All are made at once, which is many times faster
    than one after another."""
    total = round(RATE * SECONDS)
    frames = total // FRAME
    settings = np.stack([_mouth(u, frames, rng) for u in utterances])  # [N, frames, 5]
    voice, hiss = (np.repeat(settings[:, :, c], FRAME, axis=1) for c in (3, 4))
    pitches = np.array([u.pitch for u in utterances])[:, None]
    melody = pitches * (1.05 - 0.15 * np.linspace(0, 1, voice.shape[1]))
    buzz = np.diff(np.floor(np.cumsum(melody, 1) / RATE), prepend=0.0, axis=1) - melody / RATE
    source = 3 * voice * buzz + 0.25 * hiss * rng.normal(size=voice.shape)
    out = np.zeros((len(source), total))
    for formant, width in enumerate(BANDWIDTHS):
        out[:, : source.shape[1]] += _resonance(source, np.minimum(settings[:, :, formant], 0.48 * RATE), width) / (
            formant + 1
        )
    return np.asarray(0.8 * out / np.abs(out).max(1, keepdims=True))


def _mouth(said: Utterance, frames: int, rng: np.random.Generator) -> np.ndarray:
    """Three resonances, the buzz and the hiss for every 5 ms."""
    phones = [PHONES[p] for word in said.words for p in said.sounds[word] + "_"]
    lengths = np.array([p.length for p in phones]) * rng.uniform(0.9, 1.1, len(phones))
    ends = np.cumsum(lengths) / lengths.sum() * frames * SPEECH_SHARE
    which = np.minimum(np.searchsorted(ends, np.arange(frames), side="right"), len(phones) - 1)
    settings = np.array([[*phones[i].formants, phones[i].voice, phones[i].hiss] for i in which], dtype=np.float64)
    settings[np.arange(frames) >= ends[-1], 3:] = 0
    kernel = np.ones(GLIDE) / GLIDE
    padded = np.pad(settings, ((GLIDE // 2, GLIDE // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(padded[:, c], kernel, mode="valid") for c in range(settings.shape[1])], 1)


def _resonance(source: np.ndarray, centres: np.ndarray, width: float) -> np.ndarray:
    """``source`` ``[N, L]`` through one resonance each, whose centre changes every ``FRAME`` samples."""
    radius = np.exp(-np.pi * width / RATE)
    angle = 2 * np.pi * centres / RATE
    turn = 2 * radius * np.cos(angle)
    gain = (1 - radius) * np.sqrt(1 - 2 * radius * np.cos(2 * angle) + radius**2)
    rows = source.T  # one sample of every recording at a time
    out = np.empty_like(rows)
    last, before = np.zeros(len(source)), np.zeros(len(source))
    for n, row in enumerate(rows):
        frame = n // FRAME
        now = gain[:, frame] * row + turn[:, frame] * last - radius**2 * before
        out[n] = now
        last, before = now, last
    return out.T


def tune(instrument: str, tempo: str, shape: str, rng: np.random.Generator) -> np.ndarray:
    """Notes of a major scale that go up, down or around, on one instrument."""
    count = TEMPOS[tempo]
    start = int(rng.integers(0, len(SCALE) - count)) if count < len(SCALE) else 0
    steps = list(range(start, start + count))
    if shape == "falling":
        steps.reverse()
    elif shape == "waving":
        steps = [start + n % 2 for n in range(count)]
    root = ROOT * 2 ** (rng.integers(-3, 4) / 12)
    length = round(RATE * SECONDS) // count
    t = np.arange(length) / RATE
    fade = np.minimum(1, np.minimum(t, t[::-1]) / 0.01)
    if instrument == "guitar":
        fade = fade * np.exp(-t * 5)
    notes = []
    for step in steps:
        note = root * 2 ** (SCALE[step] / 12)
        notes.append(fade * sum(a * np.sin(2 * np.pi * note * n * t) for n, a in enumerate(INSTRUMENTS[instrument], 1)))
    out = np.concatenate(notes) + 0.001 * rng.normal(size=length * count)
    out = np.pad(out, (0, round(RATE * SECONDS) - len(out)))
    return np.asarray(0.8 * out / np.abs(out).max())


def _archive(name: str, sounds: list[tuple[str, np.ndarray]], rows: list[dict[str, str]]) -> tuple[str, bytes]:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path, samples in sounds:
            archive.writestr(zipfile.ZipInfo(path), wav_bytes(samples), zipfile.ZIP_DEFLATED)
        archive.writestr(zipfile.ZipInfo("manifest.jsonl"), "\n".join(json.dumps(r) for r in rows))
    return name, buffer.getvalue()


def speech_zip(seed: int = 51) -> tuple[str, bytes]:
    """``audio/<n>.wav`` and a ``manifest.jsonl`` of audio and transcript, such as "three seven"."""
    rng = np.random.default_rng(seed)
    words = list(ENGLISH)
    said = [[words[int(n)] for n in rng.integers(0, len(words), 2)] for _ in range(SPOKEN)]
    recordings = speak([Utterance(w, ENGLISH, rng.uniform(95, 180)) for w in said], rng)
    names = [f"audio/{i:04d}.wav" for i in range(SPOKEN)]
    rows = [{"audio": name, "transcript": " ".join(w)} for name, w in zip(names, said, strict=True)]
    return _archive("robot_speech.zip", list(zip(names, recordings, strict=True)), rows)


def translation_zip(seed: int = 57) -> tuple[str, bytes]:
    """The same two digits in English (``audio``) and in Spanish (``target``), in one voice, with both transcripts."""
    rng = np.random.default_rng(seed)
    pairs = list(zip(ENGLISH, SPANISH, strict=True))
    digits = [[pairs[int(n)] for n in rng.integers(0, len(pairs), 2)] for _ in range(TRANSLATED)]
    pitches = rng.uniform(95, 180, TRANSLATED)
    sounds, texts = [], []
    for language, spellings in enumerate((ENGLISH, SPANISH)):
        words = [[pair[language] for pair in said] for said in digits]
        recordings = speak([Utterance(w, spellings, p) for w, p in zip(words, pitches, strict=True)], rng)
        sounds.append([(f"audio/{i:03d}_{('en', 'es')[language]}.wav", r) for i, r in enumerate(recordings)])
        texts.append([" ".join(w) for w in words])
    rows = [
        {"audio": first[0], "transcript": english, "target": second[0], "translation": spanish}
        for first, second, english, spanish in zip(*sounds, *texts, strict=True)
    ]
    return _archive("spoken_digits.zip", sounds[0] + sounds[1], rows)


def tunes_zip(seed: int = 61) -> tuple[str, bytes]:
    """``audio/<n>.wav`` and a ``manifest.jsonl`` of audio and transcript, such as "a slow rising flute"."""
    rng = np.random.default_rng(seed)
    sounds, rows = [], []
    for i in range(TUNES):
        words = [str(rng.choice(list(v))) for v in (TEMPOS, ("rising", "falling", "waving"), INSTRUMENTS)]
        tempo, shape, instrument = words
        name = f"audio/{i:03d}.wav"
        sounds.append((name, tune(instrument, tempo, shape, rng)))
        rows.append({"audio": name, "transcript": f"a {tempo} {shape} {instrument}"})
    return _archive("small_tunes.zip", sounds, rows)
