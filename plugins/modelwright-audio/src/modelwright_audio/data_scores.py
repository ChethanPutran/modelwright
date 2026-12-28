"""Written melodies for the symbolic music sample: a key, a metre and four bars, in the spirit of ABC notation.

``key G metre 3 | G2 B1 | D3 | A1 B1 A1 | G3 |``: every note is a pitch and its length in beats. A tune keeps to the notes
of its key, fills every bar, repeats its first bar in the third, and ends on the note it is named after, so what a model
has learnt can be read off its tunes. Deterministic, same contract as ``data``."""

from __future__ import annotations

import json

import numpy as np

SCORES = 3000
KEYS = {
    "C": "C D E F G A B".split(),
    "G": "G A B C D E F#".split(),
    "D": "D E F# G A B C#".split(),
    "F": "F G A Bb C D E".split(),
}
METRES = (3, 4)


def _bar(beats: int, place: int, rng: np.random.Generator) -> tuple[list[tuple[int, int]], int]:
    """Notes (place in the scale, length) that fill a bar, moving by small steps from ``place``."""
    notes, left = [], beats
    while left:
        length = int(rng.integers(1, min(left, 2) + 1))
        place = int(np.clip(place + rng.integers(-2, 3), 0, 6))
        notes.append((place, length))
        left -= length
    return notes, place


def score(rng: np.random.Generator) -> str:
    key, metre = str(rng.choice(list(KEYS))), int(rng.choice(METRES))
    first, place = _bar(metre, int(rng.integers(0, 5)), rng)
    second, _ = _bar(metre, place, rng)
    bars = [first, second, first, [(0, metre)]]
    text = " | ".join(" ".join(f"{KEYS[key][p]}{n}" for p, n in bar) for bar in bars)
    return f"key {key} metre {metre} | {text} |"


def scores_jsonl(seed: int = 67) -> tuple[str, bytes]:
    rng = np.random.default_rng(seed)
    return "written_tunes.jsonl", "\n".join(json.dumps({"text": score(rng)}) for _ in range(SCORES)).encode()
