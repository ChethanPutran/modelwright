"""The per-batch transform of an image training loader, compiled from the dataset manifest (``dataset.json``).

A data pipeline records two things for the loader instead of baking them into the stored 8-bit files (ISS-0157):

- ``normalisation``: per-channel ``mean`` / ``std`` (e.g. ImageNet), applied to every batch, training and evaluation;
- ``online_augment``: ``hflip_p``, ``rotation_degrees`` and colour ``jitter`` amounts, drawn anew for every training
  batch (so each epoch sees different variants) and never applied to validation batches.

Augmentation runs on ``[B, C, H, W]`` tensors in ``[0, 1]`` before normalisation, with a seeded ``torch.Generator``
so a run is reproducible.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MANIFEST_FILE = "dataset.json"
RGB_CHANNELS = 3
# ITU-R BT.601 luma weights: the grey image saturation and contrast jitter blend towards.
LUMA = (0.299, 0.587, 0.114)


@dataclass
class OnlineAugment:
    """Random flip, rotation and colour jitter drawn per sample of a training batch."""

    hflip_p: float = 0.0
    rotation_degrees: float = 0.0
    jitter: dict[str, float] = field(default_factory=dict)

    @classmethod
    def parse(cls, raw: dict[str, Any]) -> OnlineAugment:
        jitter = {str(k): float(v) for k, v in (raw.get("jitter") or {}).items()}
        return cls(float(raw.get("hflip_p") or 0.0), float(raw.get("rotation_degrees") or 0.0), jitter)


@dataclass
class LoaderTransform:
    """What a loader does to each batch: online augmentation (training only), then normalisation."""

    mean: list[float] = field(default_factory=list)
    std: list[float] = field(default_factory=list)
    augment: OnlineAugment | None = None

    def __call__(self, batch: Any, train: bool, generator: Any = None) -> Any:
        if train and self.augment is not None:
            batch = _augment(batch, self.augment, generator)
        if self.mean and self.std:
            mean = batch.new_tensor(self.mean)[None, :, None, None]
            std = batch.new_tensor(self.std)[None, :, None, None]
            batch = (batch - mean) / std
        return batch


def read_manifest(root: Path) -> dict[str, Any]:
    """The ``dataset.json`` a data pipeline wrote beside the images ({} when there is none or it is unreadable)."""
    path = root / MANIFEST_FILE
    if not path.is_file():
        return {}
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Ignoring the unreadable dataset manifest %s: %s", path, exc)
        return {}
    return manifest if isinstance(manifest, dict) else {}


def from_manifest(manifest: dict[str, Any], channels: int) -> LoaderTransform:
    """Compile the manifest's normalisation and online augmentation for a ``channels``-channel graph input."""
    transform = LoaderTransform()
    norm = manifest.get("normalisation") or {}
    mean, std = [float(v) for v in norm.get("mean") or []], [float(v) for v in norm.get("std") or []]
    if mean and std:
        if len(mean) != channels:  # e.g. ImageNet statistics on a grey-scale input: their average
            mean, std = [sum(mean) / len(mean)] * channels, [sum(std) / len(std)] * channels
        transform.mean, transform.std = mean, std
    if manifest.get("online_augment"):
        transform.augment = OnlineAugment.parse(manifest["online_augment"])
    return transform


def _augment(batch: Any, aug: OnlineAugment, generator: Any) -> Any:
    import torch
    import torch.nn.functional as F

    n = batch.shape[0]
    device = batch.device

    def uniform(low: float, high: float) -> Any:
        return (torch.rand(n, generator=generator) * (high - low) + low).to(device)

    if aug.hflip_p > 0:
        flip = (torch.rand(n, generator=generator) < aug.hflip_p).to(device)
        batch = torch.where(flip[:, None, None, None], batch.flip(-1), batch)
    if aug.rotation_degrees > 0:
        angle = uniform(-aug.rotation_degrees, aug.rotation_degrees) * math.pi / 180
        cos, sin, zero = angle.cos(), angle.sin(), torch.zeros_like(angle)
        theta = torch.stack([torch.stack([cos, -sin, zero], -1), torch.stack([sin, cos, zero], -1)], 1)
        grid = F.affine_grid(theta.to(batch.dtype), list(batch.shape), align_corners=False)
        batch = F.grid_sample(batch, grid, padding_mode="zeros", align_corners=False)
    grey = None
    if batch.shape[1] == RGB_CHANNELS:
        grey = (batch * batch.new_tensor(LUMA)[None, :, None, None]).sum(1, keepdim=True)
    for name, amount in aug.jitter.items():
        if amount <= 0:
            continue
        factor = uniform(1 - amount, 1 + amount)[:, None, None, None]
        if name == "brightness":
            batch = batch * factor
        elif name == "contrast":
            centre = (grey if grey is not None else batch).mean(dim=(1, 2, 3), keepdim=True)
            batch = (batch - centre) * factor + centre
        elif name == "saturation" and grey is not None:
            batch = (batch - grey) * factor + grey
    return batch.clamp(0.0, 1.0)
