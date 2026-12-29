"""Demonstrations as a dataset: what a robot saw, felt and did, episode by episode, with the task in words.

A folder of kind ``demonstrations``:

- ``demonstrations.json``: the robot (or the dataset it came from), the frame rate, the cameras and their picture
  size, the names of the state numbers, the action space (with names when known) and one entry per episode: its
  instruction, length, whether it succeeded (when known) and its file.
- ``episodes/episode_000000.npz``: ``state`` (steps x state size, float32), ``action`` (steps x action size,
  float32), ``reward`` (steps, float32; zeros when unknown) and ``image.<camera>`` (steps x height x width x 3, uint8)
  for each camera. When the robot did something else than the action shown (noise added while recording, so that the
  demonstrations show how to recover), ``carried_out`` (as ``action``) is what it did: what led to the next step.

The same format holds demonstrations recorded in simulation and ones imported from LeRobot datasets, so the
learning stages read one thing.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import TypeAdapter, ValidationError

FORMAT, VERSION = "modelwright-demonstrations", 1
META_FILE, EPISODES_DIR = "demonstrations.json", "episodes"
KIND = "demonstrations"
IMAGE_PREFIX = "image."


class DemonstrationsError(ValueError):
    """A folder that is not a demonstrations dataset the platform reads, or an episode that does not fit it."""


@dataclass
class DemoEpisode:
    episode: int
    instruction: str
    length: int
    success: bool | None
    file: str


@dataclass
class DemoMeta:
    robot: str
    source: str  # "simulation:<environment>" or "lerobot:<folder name>"
    fps: float
    cameras: dict[str, list[int]]  # name -> [height, width]
    state_names: list[str]
    action: dict[str, Any]  # kind, size, low, high, names
    options: dict[str, Any] = field(default_factory=dict)  # the environment's options, for simulated ones
    episodes: list[DemoEpisode] = field(default_factory=list)
    format: str = FORMAT
    version: int = VERSION


class DemoWriter:
    """Writes one episode file at a time; ``close`` writes the description."""

    def __init__(self, folder: Path, meta: DemoMeta) -> None:
        self.folder = folder
        self.meta = meta
        (folder / EPISODES_DIR).mkdir(parents=True, exist_ok=True)

    def add(self, instruction: str, state: np.ndarray, action: np.ndarray, images: dict[str, np.ndarray],
            reward: np.ndarray | None = None, success: bool | None = None,
            carried_out: np.ndarray | None = None) -> DemoEpisode:  # fmt: skip
        steps = len(state)
        if len(action) != steps or (carried_out is not None and len(carried_out) != steps) or any(len(v) != steps for v in images.values()):
            raise DemonstrationsError("an episode's states, actions and pictures must have one row per step")
        if set(images) != set(self.meta.cameras):
            raise DemonstrationsError(
                f"an episode must have pictures of {sorted(self.meta.cameras)}, not {sorted(images)}"
            )
        index = len(self.meta.episodes)
        name = f"{EPISODES_DIR}/episode_{index:06d}.npz"
        arrays = {
            "state": np.asarray(state, dtype=np.float32).reshape(steps, -1),
            "action": np.asarray(action, dtype=np.float32).reshape(steps, -1),
            "reward": np.zeros(steps, np.float32) if reward is None else np.asarray(reward, dtype=np.float32),
            **{IMAGE_PREFIX + k: np.asarray(v, dtype=np.uint8) for k, v in images.items()},
        }
        if carried_out is not None:
            arrays["carried_out"] = np.asarray(carried_out, dtype=np.float32).reshape(steps, -1)
        np.savez_compressed(self.folder / name, **arrays)  # type: ignore[arg-type]
        entry = DemoEpisode(index, instruction, steps, success, name)
        self.meta.episodes.append(entry)
        return entry

    def close(self) -> None:
        (self.folder / META_FILE).write_text(json.dumps(asdict(self.meta), indent=2), encoding="utf-8")


def read_meta(folder: Path) -> DemoMeta:
    path = folder / META_FILE
    if not path.is_file():
        raise DemonstrationsError(f"{folder} holds no {META_FILE}: connect a step that makes demonstrations")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DemonstrationsError(f"{META_FILE} cannot be read: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("format") != FORMAT or raw.get("version") != VERSION:
        raise DemonstrationsError(f"{folder} is not a demonstrations dataset of version {VERSION}")
    try:
        return TypeAdapter(DemoMeta).validate_python(raw)
    except ValidationError as exc:
        problem = exc.errors()[0]
        raise DemonstrationsError(f"{META_FILE} is not valid: {problem['msg']} at {problem['loc']}") from exc


def episode_file(folder: Path, entry: DemoEpisode) -> Path:
    path = (folder / entry.file).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise DemonstrationsError(f"episode file {entry.file!r} lies outside the dataset")
    return path


def read_episode(folder: Path, entry: DemoEpisode) -> dict[str, np.ndarray]:
    """``state``, ``action``, ``reward``, ``image.<camera>`` and perhaps ``carried_out`` of one episode."""
    path = episode_file(folder, entry)
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}
