"""Simulated solutions as a dataset (the artifact kind ``solutions``).

The folder holds ``solutions.json`` (the system, its coefficients, the times, the axes and the start of each case) and
``solutions.npz``: ``solution`` as the solver computed it and ``observed``, the same with measurement noise, both
``[cases, times, channels, grid...]`` (pendulums: ``[cases, times, state]``). For a field, ``problem.json`` states the
first case as an equation with its conditions, so a physics-informed network can be trained on the same folder.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from modelwright_sciml.systems import SYSTEMS, System

KIND = "solutions"
META_FILE, ARRAYS_FILE = "solutions.json", "solutions.npz"


class SolutionsMeta(BaseModel):
    system: str
    coefficients: dict[str, float]
    times: list[float]
    axes: dict[str, list[float]] = Field(default_factory=dict)
    starts: list[str] = Field(default_factory=list, description="a field's start in each case, as text")
    noise: float = 0.0

    @property
    def spec(self) -> System:
        if self.system not in SYSTEMS:
            raise ValueError(f"the solutions are of an unknown system {self.system!r}")
        return SYSTEMS[self.system]


def write(folder: Path, meta: SolutionsMeta, solution: np.ndarray, observed: np.ndarray) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / META_FILE).write_text(meta.model_dump_json(indent=2), encoding="utf-8")
    np.savez_compressed(
        folder / ARRAYS_FILE, solution=solution.astype(np.float32), observed=observed.astype(np.float32)
    )


def read(folder: Path) -> tuple[SolutionsMeta, np.ndarray, np.ndarray]:
    """The description, the solver's solutions and the noisy ones."""
    if not (folder / META_FILE).is_file() or not (folder / ARRAYS_FILE).is_file():
        raise ValueError(f"{folder} holds no solutions: connect a Simulate physics step")
    meta = SolutionsMeta.model_validate(json.loads((folder / META_FILE).read_text(encoding="utf-8")))
    with np.load(folder / ARRAYS_FILE, allow_pickle=False) as arrays:
        return meta, arrays["solution"], arrays["observed"]
