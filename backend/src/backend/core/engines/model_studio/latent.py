"""The latent space of a trained autoencoder, for generators that work on codes instead of pixels (latent diffusion).

Any graph trained with the ``vae`` program will do. Its ``mu`` output is the code. To decode, the same graph runs with
the code put in at its sampling node (``pack.vae.Reparameterize``), so the encoder's result is replaced and a graph need
not be split in two. ``TokenSpace`` does the same for graphs with a quantizer in the middle, whose codes are tokens."""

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
SAMPLER, QUANTIZER = "MgirReparameterize", "MgirFiniteScalarQuantizer"
BATCH = 64
NOT_COPIED = shutil.ignore_patterns("pictures", "checkpoint*", "*.part")
TINY = 1e-6


class Codec:
    """A trained autoencoder graph and the node in its middle, where codes go in to be decoded."""

    kind, node = "vae_", SAMPLER
    needs = "train one with the VAE program and one Reparameterize node"

    def __init__(self, folder: str, device: torch.device) -> None:
        self.folder = Path(folder)
        try:
            loaded = graph_runtime.load(folder)
        except (graph_runtime.GraphInputError, OSError, ValueError) as exc:
            raise DataError(f"The autoencoder {folder} cannot be loaded: {exc}") from exc
        kind = str(loaded.spec.get("kind", ""))
        samplers = [m for m in loaded.model.modules() if type(m).__name__ == self.node]
        if not kind.startswith(self.kind) or len(samplers) != 1:
            raise DataError(f"{folder} is not an autoencoder for this program: {self.needs}")
        self.model: nn.Module = loaded.model.to(device).eval().requires_grad_(False)
        self.sampler, self.device = samplers[0], device
        self.pixel_shape = [int(v) for v in loaded.spec["sample_shape"]]

    @torch.no_grad()
    def _decoded(self, output: Any, n: int) -> torch.Tensor:
        """``n`` samples, with ``output`` in place of what the middle node gives."""
        hook = self.sampler.register_forward_hook(lambda _module, _inputs, _output: output)
        try:
            recon: torch.Tensor = self.model(torch.zeros(n, *self.pixel_shape, device=self.device))[0]
            return recon
        finally:
            hook.remove()

    def save(self, out_dir: Path, folder: str = FOLDER) -> None:
        """A copy of the autoencoder, so the generator's folder is complete."""
        target = out_dir / folder
        if target.resolve() != self.folder.resolve():
            shutil.copytree(self.folder, target, dirs_exist_ok=True, ignore=NOT_COPIED)


class LatentSpace(Codec):
    """Encodes to codes with mean 0 and spread 1 per channel, the scale of the noise a generator starts from."""

    def __init__(self, folder: str, device: torch.device) -> None:
        super().__init__(folder, device)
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
            parts.append(self._decoded(z, len(z)))
        return torch.cat(parts)

    def save(self, out_dir: Path, folder: str = FOLDER) -> None:
        super().save(out_dir, folder)
        scale: dict[str, Any] = {"mean": self.mean.flatten().tolist(), "std": self.std.flatten().tolist()}
        (out_dir / SCALE_FILE).write_text(json.dumps(scale), encoding="utf-8")


class TokenSpace(Codec):
    """Turns samples into rows of tokens and back, with a graph trained by the ``tokenizer`` program."""

    kind, node = "tokenizer_", QUANTIZER
    needs = "train one with the tokenizer program and one Finite scalar quantizer node"

    def __init__(self, folder: str, device: torch.device) -> None:
        super().__init__(folder, device)
        self.vocabulary = int(self.sampler.vocabulary)
        self.grid: list[int] = []  # how the tokens of a sample lie: [frames, rows, columns] for a clip

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Tokens ``[N, T]`` on the CPU: row by row, moment after moment."""
        codes = torch.cat([self.model(x[i : i + BATCH].to(self.device))[1].cpu() for i in range(0, len(x), BATCH)])
        self.grid = list(codes.shape[1:])
        return codes.flatten(1)

    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        parts = []
        for i in range(0, len(tokens), BATCH):
            codes = tokens[i : i + BATCH].to(self.device).reshape(-1, *self.grid)
            parts.append(self._decoded((self.sampler.values(codes), codes), len(codes)))
        return torch.cat(parts)
