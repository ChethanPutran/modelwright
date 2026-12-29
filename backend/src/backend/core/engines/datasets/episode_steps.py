"""Episodes as a dataset (kind ``episodes``): the folder an episodes-making stage writes and later stages read.

``episodes.json`` describes the set: the environment and its options, the policy that acted, the observation shape,
the action space and one summary per episode (return, length, whether it ended by itself). ``steps.jsonl`` holds one
line per step: ``episode``, ``t``, ``observation`` (before the action), ``action``, ``reward``, ``terminated`` and
``truncated``. Pictures of replayed episodes, when kept, are under ``frames/<episode>/<t>.png``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter, ValidationError

FORMAT, VERSION = "modelwright-episodes", 1
META_FILE, STEPS_FILE, FRAMES_DIR = "episodes.json", "steps.jsonl", "frames"
KIND = "episodes"  # the artifact kind a stage's input and output name


class EpisodesError(ValueError):
    """A folder that is not an episodes dataset of a version the platform reads."""


@dataclass
class EpisodeSummary:
    episode: int
    seed: int | None
    total_return: float
    length: int
    finished: bool  # ended by the environment (terminated), not by the step limit


@dataclass
class EpisodesMeta:
    environment: str
    options: dict[str, Any]
    policy: str
    observation_shape: list[int]
    actions: dict[str, Any]
    episodes: list[EpisodeSummary] = field(default_factory=list)
    format: str = FORMAT
    version: int = VERSION


class EpisodeWriter:
    """Writes steps as they happen; ``close`` writes the summary."""

    def __init__(self, folder: Path, meta: EpisodesMeta) -> None:
        self.folder, self.meta = folder, meta
        folder.mkdir(parents=True, exist_ok=True)
        self._steps = (folder / STEPS_FILE).open("w", encoding="utf-8")

    def step(self, episode: int, t: int, observation: Any, action: Any, reward: float, terminated: bool,
             truncated: bool) -> None:  # fmt: skip
        row = {"episode": episode, "t": t, "observation": observation, "action": action, "reward": reward,
               "terminated": terminated, "truncated": truncated}  # fmt: skip
        self._steps.write(json.dumps(row) + "\n")

    def end_episode(self, summary: EpisodeSummary) -> None:
        self.meta.episodes.append(summary)

    def close(self) -> None:
        self._steps.close()
        meta = asdict(self.meta)
        (self.folder / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def read_meta(folder: Path) -> EpisodesMeta:
    try:
        raw = json.loads((folder / META_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EpisodesError(f"{folder} has no readable {META_FILE}: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("format") != FORMAT or raw.get("version") != VERSION:
        raise EpisodesError(f"{folder} is not a {FORMAT} dataset of version {VERSION}")
    try:
        return TypeAdapter(EpisodesMeta).validate_python(raw)
    except ValidationError as exc:
        raise EpisodesError(f"{META_FILE} is not valid: {exc.errors()[0]['msg']} at {exc.errors()[0]['loc']}") from exc


def read_steps(folder: Path) -> Iterator[dict[str, Any]]:
    """The steps of every episode, in order."""
    with (folder / STEPS_FILE).open(encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                yield json.loads(line)
