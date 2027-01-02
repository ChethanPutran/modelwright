"""The plugin of D29 §7: a file format and a model the platform knows nothing about, added without any core change.

A ``.rings`` file starts with ``#rings 1`` and the species' names; each further line is one tree, ``species: width width …``, and trees have
different numbers of rings. This one file is the whole plugin, so the model server can copy it into its image.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from backend.core.engines.ml.runtime.parts import Part
from backend.core.engines.ml.runtime.values import ARRAY, CLASSES, IDS, ValueType

HEADER = ["#rings", "1"]
RINGS = ValueType(ARRAY, axes=("ring",), sizes=(None,))
STANDARD = ValueType(ARRAY, axes=("ring",), sizes=(None,), normalization="standard")


class RingsFile(Part):
    """One ``.rings`` file or a folder of them, each file a shard, read a line at a time."""

    def __init__(self) -> None:
        self.species: list[str] = []
        self._declare()

    def _declare(self) -> None:
        target = ValueType(IDS, refers=CLASSES, classes=tuple(self.species))
        self.gives = {"widths": RINGS, "target": target}

    def shards(self, path: str) -> list[str]:
        files = sorted(str(f) for f in Path(path).glob("*.rings")) if Path(path).is_dir() else [path]
        if not files:
            raise ValueError(f"No .rings files in {path}")
        for file in files:
            with open(file, encoding="utf-8") as lines:
                header = lines.readline().split()
            if header[:2] != HEADER:
                raise ValueError(f"Not a rings file: {file} does not start with {' '.join(HEADER)!r}")
            if not self.species:
                self.species = header[2:]
                self._declare()
            elif header[2:] != self.species:
                raise ValueError(f"{file} names the species {header[2:]}, not {self.species}")
        return files

    def read(self, shard: str) -> Iterator[dict[str, Any]]:
        with open(shard, encoding="utf-8") as lines:
            next(lines)
            for line in lines:
                name, _, widths = line.partition(":")
                if widths.strip():
                    yield {
                        "widths": torch.tensor([float(w) for w in widths.split()]),
                        "target": torch.tensor(self.species.index(name)),
                    }

    def state_dict(self) -> dict[str, Any]:
        return {"species": self.species}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.species = list(state.get("species") or [])
        self._declare()


class StandardWidths(Part):
    """Subtracts the training rings' mean width and divides by their deviation."""

    takes: Mapping[str, ValueType] = {"widths": ValueType(ARRAY, axes=("ring",))}
    gives: Mapping[str, ValueType] = {"widths": STANDARD}

    def __init__(self) -> None:
        self.scale: list[float] = []

    def fit(self, examples: Iterable[dict[str, Any]]) -> None:
        if self.scale:
            return
        count, total, squares = 0, 0.0, 0.0  # running sums: nothing of the data is kept
        for example in examples:
            widths = example["widths"].double()
            count, total = count + len(widths), total + float(widths.sum())
            squares += float((widths * widths).sum())
        mean = total / count
        self.scale = [mean, max((squares / count - mean * mean) ** 0.5, 1e-6)]

    def __call__(self, example: dict[str, Any]) -> dict[str, Any]:
        mean, deviation = self.scale
        return {"widths": (example["widths"] - mean) / deviation}

    def state_dict(self) -> dict[str, Any]:
        return {"scale": self.scale}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.scale = list(state["scale"])


class _RingNet(nn.Module):
    """Reads each ring beside its neighbours, then averages over the rings that are there."""

    def __init__(self, channels: int, species: int) -> None:
        super().__init__()
        self.neighbours = nn.Conv1d(1, channels, kernel_size=3, padding=1)
        self.head = nn.Linear(channels, species)

    def forward(self, widths: torch.Tensor, widths_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        real = torch.ones_like(widths, dtype=torch.bool) if widths_mask is None else widths_mask
        seen = torch.relu(self.neighbours((widths * real).unsqueeze(1))) * real.unsqueeze(1)
        return {"scores": self.head(seen.sum(dim=2) / real.sum(dim=1, keepdim=True))}


class RingNet(Part):
    takes: Mapping[str, ValueType] = {"widths": STANDARD}
    gives: Mapping[str, ValueType] = {"scores": ValueType(ARRAY)}

    def __init__(self, channels: int = 8) -> None:
        self.channels = int(channels)
        self.species = 0  # taken from the data

    def size(self, types: Mapping[str, ValueType]) -> None:
        self.species = len(types["target"].classes)

    def state_dict(self) -> dict[str, Any]:
        return {"species": self.species}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.species = int(state["species"])

    def build(self) -> nn.Module:
        return _RingNet(self.channels, self.species)


def register(context: Any) -> None:
    from backend.core.engines.ml.components import ComponentSpec

    for name, kind, label, part in (
        ("rings_file", "source", "Rings file", RingsFile),
        ("standard_widths", "preprocess", "Standard ring widths", StandardWidths),
        ("ring_net", "model", "Ring network", RingNet),
    ):
        context.register_pipeline_component(ComponentSpec(name, kind, label, f"{__name__}:{part.__name__}"))
