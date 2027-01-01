"""Components for the assembled-run tests: points in a file, their scaling, and a small classifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from backend.core.engines.ml.runtime.parts import Part
from backend.core.engines.ml.runtime.values import ARRAY, CLASSES, IDS, ValueType

CLASS_NAMES = ("low", "high")


class Points(Part):
    """Lines of ``x y label``."""

    gives = {
        "x": ValueType(ARRAY, axes=("feature",), sizes=(2,)),
        "target": ValueType(IDS, refers=CLASSES, classes=CLASS_NAMES),
    }

    def examples(self, path: str, validation_split: float, seed: int) -> tuple[list[dict[str, Any]], ...]:
        rows = []
        for line in Path(path).read_text(encoding="utf-8").split("\n"):
            if line:
                x, y, label = line.split()
                rows.append({"x": torch.tensor([float(x), float(y)]), "target": torch.tensor(CLASS_NAMES.index(label))})
        held = int(len(rows) * validation_split)
        return rows[held:], rows[:held]


class Scale(Part):
    """Subtracts the mean of the training examples."""

    takes = {"x": ValueType(ARRAY)}
    gives = {"x": ValueType(ARRAY, axes=("feature",), sizes=(2,), normalization="centred")}

    def __init__(self) -> None:
        self.mean: list[float] = []

    def fit(self, examples: Any) -> None:
        if not self.mean:
            self.mean = torch.stack([examples[i]["x"] for i in range(len(examples))]).mean(dim=0).tolist()

    def __call__(self, example: dict[str, Any]) -> dict[str, Any]:
        return {"x": example["x"] - torch.tensor(self.mean)}

    def state_dict(self) -> dict[str, Any]:
        return {"mean": self.mean}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.mean = state["mean"]


class _Net(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(2, width), nn.ReLU(), nn.Linear(width, len(CLASS_NAMES)))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"scores": self.layers(x)}


class Classifier(Part):
    takes = {"x": ValueType(ARRAY, axes=("feature",), sizes=(2,), normalization="centred")}
    gives = {"scores": ValueType(ARRAY)}

    def __init__(self, width: int = 8) -> None:
        self.width = width

    def build(self) -> nn.Module:
        return _Net(self.width)


def write_points(path: Path, count: int = 80) -> str:
    rows = []
    for i in range(count):
        x, y = (i % 7) / 7, (i % 5) / 5
        rows.append(f"{x} {y} {CLASS_NAMES[int(x + y > 0.8)]}")
    path.write_text("\n".join(rows), encoding="utf-8")
    return str(path)


class Verdict(Part):
    """Answers with the likeliest class's name alone."""

    takes = {"scores": ValueType(ARRAY)}

    def __call__(self, scores: torch.Tensor) -> list[str]:
        return [CLASS_NAMES[i] for i in scores.argmax(dim=-1).tolist()]
