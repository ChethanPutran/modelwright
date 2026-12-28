"""The latent space of a trained autoencoder, for generators that work on codes instead of pixels (latent diffusion).

Any graph trained with the ``vae`` program will do. Its ``mu`` output is the code. To decode, the same graph runs with
the code put in at its sampling node (``pack.vae.Reparameterize``), so the encoder's result is replaced and a graph need
not be split in two."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch
from torch import nn

from backend.core.engines.ml.modalities.data import DataError
from backend.core.engines.ml.runtime import graph_runtime

FOLDER = "autoencoder"  # the copy a latent generator keeps in its own folder
SCALE_FILE = "latent.json"
SAMPLER = "MgirReparameterize"
BATCH = 64
TINY = 1e-6


class LatentSpace:
    """Encodes to codes with mean 0 and spread 1 per channel, the scale of the noise a generator starts from."""

    def __init__(self, folder: str, device: torch.device) -> None:
        self.folder = Path(folder)
        try:
            loaded = graph_runtime.load(folder)
        except (graph_runtime.GraphInputError, OSError, ValueError) as exc:
            raise DataError(f"The autoencoder {folder} cannot be loaded: {exc}") from exc
        kind = str(loaded.spec.get("kind", ""))
        samplers = [m for m in loaded.model.modules() if type(m).__name__ == SAMPLER]
        if not kind.startswith("vae_") or len(samplers) != 1:
            raise DataError(
                f"{folder} is not an autoencoder: train one with the VAE program and one Reparameterize node"
            )
        self.model: nn.Module = loaded.model.to(device).eval().requires_grad_(False)
        self.sampler, self.device = samplers[0], device
        self.pixel_shape = [int(v) for v in loaded.spec["sample_shape"]]
        self.mean = torch.zeros(1, device=device)
        self.std = torch.ones(1, device=device)

    @torch.no_grad()
    def fit(self, x: torch.Tensor) -> torch.Tensor:
        """The codes of ``x`` on the CPU, scaled; remembers the scale for ``decode``."""
        codes = torch.cat([self.model(x[i : i + BATCH].to(self.device))[1].cpu() for i in range(0, len(x), BATCH)])
        axes = [d for d in range(codes.dim()) if d != 1]
        mean, std = codes.mean(axes, keepdim=True), codes.std(axes, keepdim=True).clamp(min=TINY)
        self.mean, self.std = mean.to(self.device), std.to(self.device)
        return (codes - mean) / std

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        parts = []
        for i in range(0, len(codes), BATCH):
            z = codes[i : i + BATCH].to(self.device) * self.std + self.mean
            hook = self.sampler.register_forward_hook(lambda _module, _inputs, _output, z=z: z)
            try:
                parts.append(self.model(torch.zeros(len(z), *self.pixel_shape, device=self.device))[0])
            finally:
                hook.remove()
        return torch.cat(parts)

    def save(self, out_dir: Path) -> None:
        """A copy of the autoencoder and the scale, so the generator's folder is complete."""
        target = out_dir / FOLDER
        if target.resolve() != self.folder.resolve():
            shutil.copytree(
                self.folder,
                target,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("pictures", "checkpoint*", "*.part"),
            )
        scale: dict[str, Any] = {"mean": self.mean.flatten().tolist(), "std": self.std.flatten().tolist()}
        (out_dir / SCALE_FILE).write_text(json.dumps(scale), encoding="utf-8")
