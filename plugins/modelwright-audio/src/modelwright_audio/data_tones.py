"""The generated clips of the sample "Low and high tones": deterministic (fixed seed), no network."""

from __future__ import annotations

import io
import math
import random
import wave
import zipfile
from array import array

TONES = {"low": 440.0, "high": 1760.0}  # class folder -> pitch in Hz
CLIPS_PER_CLASS = 60
CLIP_RATE = 8000


def tones_zip(seed: int = 13) -> tuple[str, bytes]:
    """An audio folder ``tones/<low|high>/<n>.wav``: one-second mono clips of a tone near its class's pitch."""
    rng = random.Random(seed)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for label, pitch in TONES.items():
            for i in range(CLIPS_PER_CLASS):
                step = 2 * math.pi * pitch * rng.uniform(0.9, 1.1) / CLIP_RATE
                volume = rng.uniform(6000, 20000)
                samples = array("h", (int(volume * math.sin(step * n) + rng.gauss(0, 300)) for n in range(CLIP_RATE)))
                wav = io.BytesIO()
                with wave.open(wav, "wb") as clip:
                    clip.setnchannels(1)
                    clip.setsampwidth(2)
                    clip.setframerate(CLIP_RATE)
                    clip.writeframes(samples.tobytes())
                # A fixed entry date keeps the archive the same for the same seed
                archive.writestr(zipfile.ZipInfo(f"tones/{label}/{i:03d}.wav"), wav.getvalue(), zipfile.ZIP_DEFLATED)
    return "tones.zip", buffer.getvalue()
