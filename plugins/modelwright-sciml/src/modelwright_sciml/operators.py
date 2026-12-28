"""Neural operators: networks that carry a whole field one moment further, for any start (our own PyTorch code).

- **FNO** (Fourier neural operator): layers that mix the field's low frequencies with learned weights, beside a
  pointwise path. Its weights belong to frequencies, not grid points, so it also runs on a finer grid than it saw.
- **DeepONet**: one network reads the field at its grid points, another a place; their product is the field there.

Both predict the change of the field, which is zero at the edges, and are applied again and again to look further.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from modelwright_sciml.physics_model import mlp

METHODS = {"fno": "Fourier neural operator (FNO)", "deeponet": "DeepONet"}
PLATE = 2  # dimensions


class SpectralLayer(nn.Module):
    """Learned complex weights on the ``modes`` lowest frequencies of each axis (kept as pairs of real numbers)."""

    def __init__(self, width: int, modes: int, dims: int) -> None:
        super().__init__()
        self.modes, self.dims = modes, dims
        corners = 1 if dims == 1 else 2  # on a plate the first axis has positive and negative frequencies
        self.weight = nn.Parameter(torch.randn(corners, width, width, *([modes] * dims), 2) / width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        axes, m = tuple(range(-self.dims, 0)), self.modes
        found = torch.fft.rfftn(
            x, dim=axes, norm="forward"
        )  # "forward": the same field gives the same numbers on any grid
        weight = torch.view_as_complex(self.weight)
        out = torch.zeros_like(found)
        if self.dims == 1:
            out[..., :m] = torch.einsum("bix,iox->box", found[..., :m], weight[0])
        else:
            out[..., :m, :m] = torch.einsum("bixy,ioxy->boxy", found[..., :m, :m], weight[0])
            out[..., -m:, :m] = torch.einsum("bixy,ioxy->boxy", found[..., -m:, :m], weight[1])
        return torch.fft.irfftn(out, s=x.shape[-self.dims :], dim=axes, norm="forward")


def _pointwise(dims: int, inputs: int, outputs: int) -> nn.Module:
    return nn.Conv1d(inputs, outputs, 1) if dims == 1 else nn.Conv2d(inputs, outputs, 1)


def padded(resolution: int) -> int:
    """The grid with a quarter of empty space, since the Fourier transform sees a field as repeating."""
    return (resolution - 1) * 5 // 4


class FNO(nn.Module):
    def __init__(self, channels: int, dims: int, width: int, modes: int, layers: int) -> None:
        super().__init__()
        self.dims = dims
        self.lift = _pointwise(dims, channels + dims, width)
        self.spectral = nn.ModuleList(SpectralLayer(width, modes, dims) for _ in range(layers))
        self.local = nn.ModuleList(_pointwise(dims, width, width) for _ in range(layers))
        self.out = nn.Sequential(_pointwise(dims, width, 2 * width), nn.GELU(), _pointwise(dims, 2 * width, channels))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        size = state.shape[-1]
        x = self.lift(
            torch.cat([state, places(size, self.dims, state).expand(len(state), *([-1] * (self.dims + 1)))], 1)
        )
        x = F.pad(x, [0, padded(size) - size] * self.dims)
        for i, (spectral, local) in enumerate(zip(self.spectral, self.local, strict=True)):
            x = spectral(x) + local(x)
            if i < len(self.spectral) - 1:
                x = F.gelu(x)
        out: torch.Tensor = self.out(x[(..., *([slice(0, size)] * self.dims))])
        return out


class DeepONet(nn.Module):
    def __init__(self, channels: int, dims: int, resolution: int, width: int, layers: int) -> None:
        super().__init__()
        self.channels, self.dims, self.width = channels, dims, width
        self.branch = mlp(channels * resolution**dims, channels * width, width, layers)
        self.trunk = mlp(dims, width, width, layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        weights = self.branch(state.flatten(1)).view(len(state), self.channels, self.width)
        shapes = self.trunk(places(state.shape[-1], self.dims, state)[0].flatten(1).T)  # [grid points, width]
        return torch.einsum("bcw,gw->bcg", weights, shapes).view_as(state) / self.width**0.5


def places(size: int, dims: int, like: torch.Tensor) -> torch.Tensor:
    """Where each grid point is, from -1 to 1: ``[1, dims, grid]``."""
    line = torch.linspace(-1, 1, size, device=like.device, dtype=like.dtype)
    return torch.stack(torch.meshgrid(*([line] * dims), indexing="ij"))[None]


class FieldStepper(nn.Module):
    """A field's state a moment later, in physical units: the state plus the network's change, zero at the edges."""

    def __init__(self, net: nn.Module, dims: int, channels: int) -> None:
        super().__init__()
        self.net, self.dims = net, dims
        self.register_buffer("scale", torch.ones(channels))
        self.register_buffer("change", torch.ones(channels))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        shape = (1, -1, *([1] * self.dims))
        assert isinstance(self.scale, torch.Tensor) and isinstance(self.change, torch.Tensor)
        after = state + self.net(state / self.scale.view(shape)) * self.change.view(shape)
        inside = (..., *([slice(1, -1)] * self.dims))
        return F.pad(after[inside], [1, 1] * self.dims)


def build(config: dict[str, Any]) -> FieldStepper:
    channels, dims = config["channels"], config["dims"]
    if config["method"] == "fno":
        net: nn.Module = FNO(channels, dims, config["width"], config["modes"], config["layers"])
    else:
        net = DeepONet(channels, dims, config["resolution"], config["width"], config["layers"])
    return FieldStepper(net, dims, channels)
