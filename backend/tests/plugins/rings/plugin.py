"""The plugin of D29 §7: a file format and a model the platform knows nothing about, added without any core change.

A ``.rings`` file starts with ``#rings 1``; each further line is one tree, ``species: width width …``, and trees have
different numbers of rings. This one file is the whole plugin, so the model server can copy it into its image.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

from backend.core.engines.ml.runtime.parts import Part
from backend.core.engines.ml.runtime.values import ARRAY, CLASSES, IDS, ValueType

HEADER = "#rings 1"
RINGS = ValueType(ARRAY, axes=("ring",), sizes=(None,))
STANDARD = ValueType(ARRAY, axes=("ring",), sizes=(None,), normalization="standard")


class RingsFile(Part):
    def __init__(self) -> None:
        self.species: list[str] = []
        self._declare()

    def _declare(self) -> None:
        target = ValueType(IDS, refers=CLASSES, classes=tuple(self.species))
        self.gives = {"widths": RINGS, "target": target}

    def examples(self, path: str, validation_split: float, seed: int) -> tuple[list[dict[str, Any]], ...]:
        header, *lines = Path(path).read_text(encoding="utf-8").splitlines()
        if header != HEADER:
            raise ValueError(f"Not a rings file: it starts with {header!r}, not {HEADER!r}")
        trees = [(name, widths.split()) for name, _, widths in (line.partition(":") for line in lines if line)]
        if not self.species:
            self.species = sorted({name for name, _ in trees})
            self._declare()
        rows = [
            {"widths": torch.tensor([float(w) for w in widths]), "target": torch.tensor(self.species.index(name))}
            for name, widths in trees
        ]
        order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed)).tolist()
        held = int(len(rows) * validation_split)
        return [rows[i] for i in order[held:]], [rows[i] for i in order[:held]]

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

    def fit(self, examples: Sequence[dict[str, Any]]) -> None:
        if not self.scale:
            widths = torch.cat([examples[i]["widths"] for i in range(len(examples))])
            self.scale = [float(widths.mean()), float(widths.std().clamp_min(1e-6))]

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

    def __init__(self, channels: int = 8, species: int = 2) -> None:
        self.channels, self.species = int(channels), int(species)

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
