"""Laws of motion learned from recorded movement: how fast each part of a state changes, given the state.

- **Neural ODE:** a network gives the rates; it learns by being carried forward in time and compared.
- **Hamiltonian network:** a network gives one number, the energy, and the rates are its derivatives. Whatever it
  learned, its movement keeps that energy, so it does not drift.
- **SINDy:** the rates are a short sum of known terms (1, p, sin(angle), ...), found by least squares that drops the
  smallest term again and again. The result is an equation one can read. It is fitted to integrals of the movement, not to its
  slopes, so that measurement noise averages out.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations_with_replacement
from typing import Any

import numpy as np
import torch
from torch import nn

from modelwright_sciml.physics_model import mlp

METHODS = {
    "hamiltonian": "Hamiltonian network (keeps energy)",
    "neural_ode": "Neural ODE",
    "sindy": "SINDy (finds the equation)",
}
SINDY_WINDOW = 8  # steps an integral spans; even, for Simpson's rule
MAX_TERMS = 200


class NeuralODE(nn.Module):
    def __init__(self, size: int, width: int, layers: int) -> None:
        super().__init__()
        self.net = mlp(size, size, width, layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(state)
        return out


class Hamiltonian(nn.Module):
    """``positions' = dH/d momenta``, ``momenta' = -dH/d positions``, for the energy H the network gives."""

    def __init__(self, size: int, width: int, layers: int) -> None:
        super().__init__()
        self.net = mlp(size, 1, width, layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            at = state if state.requires_grad else state.detach().requires_grad_()
            (slope,) = torch.autograd.grad(self.net(at).sum(), at, create_graph=self.training)
        positions, momenta = slope.chunk(2, dim=1)
        return torch.cat([momenta, -positions], dim=1)


def build(config: dict[str, Any]) -> nn.Module:
    kind = Hamiltonian if config["method"] == "hamiltonian" else NeuralODE
    return kind(len(config["state"]), config["width"], config["layers"])


def step[T: (np.ndarray, torch.Tensor)](rate: Callable[[T], T], state: T, span: float, substeps: int) -> T:
    """The state after ``span``, by fourth-order Runge-Kutta."""
    h = span / substeps
    for _ in range(substeps):
        a = rate(state)
        b = rate(state + h / 2 * a)
        c = rate(state + h / 2 * b)
        state = state + h / 6 * (a + 2 * b + 2 * c + rate(state + h * c))
    return state


def terms(names: list[str], degree: int) -> list[str]:
    """The candidate terms: 1, products of the state up to ``degree``, and the sine and cosine of each part."""
    products = ["*".join(c) for d in range(1, degree + 1) for c in combinations_with_replacement(names, d)]
    found = ["1", *products, *(f"{f}({n})" for n in names for f in ("sin", "cos"))]
    if len(found) > MAX_TERMS:
        raise ValueError("too many candidate terms; lower the degree")
    return found


def library(z: np.ndarray, names: list[str], degree: int) -> np.ndarray:
    """The value of each candidate term at each state (states on the last axis)."""
    columns = [np.ones(z.shape[:-1])]
    for d in range(1, degree + 1):
        columns += [
            np.prod([z[..., i] for i in c], axis=0) for c in combinations_with_replacement(range(len(names)), d)
        ]
    for i in range(len(names)):
        columns += [np.sin(z[..., i]), np.cos(z[..., i])]
    return np.stack(columns, axis=-1)


def sindy(movement: np.ndarray, span: float, names: list[str], degree: int, threshold: float) -> np.ndarray:
    """``[terms, state]`` coefficients from ``movement`` ``[cases, moments, state]``, those below ``threshold`` zero."""
    window = min(SINDY_WINDOW, (movement.shape[1] - 1) // 2 * 2)
    if window < 2:  # noqa: PLR2004
        raise ValueError("there are too few moments; keep at least 3")
    values = library(movement, names, degree)
    weights = np.ones(window + 1)
    weights[1:-1:2], weights[2:-1:2] = 4, 2
    weights *= span / 3  # Simpson's rule over the window
    count = movement.shape[1] - window
    integrals = sum(w * values[:, k : k + count] for k, w in enumerate(weights))
    a = np.asarray(integrals).reshape(-1, values.shape[-1])
    b = (movement[:, window:] - movement[:, :-window]).reshape(-1, len(names))
    found = np.zeros((a.shape[1], len(names)))
    for k in range(len(names)):
        keep = np.arange(a.shape[1])
        while keep.size:
            fitted = np.linalg.lstsq(a[:, keep], b[:, k], rcond=None)[0]
            # only the smallest goes: of terms that look alike (1 - cos(p) and p*p), the rest take over its part
            smallest = int(np.abs(fitted).argmin())
            if abs(fitted[smallest]) >= threshold:
                found[keep, k] = fitted
                break
            keep = np.delete(keep, smallest)
    return found


def written(found: np.ndarray, names: list[str], degree: int) -> list[str]:
    """The equations SINDy found, as text."""
    labels = terms(names, degree)
    lines = []
    for k, name in enumerate(names):
        parts = [
            f"{v:+.4g}{'' if label == '1' else '*' + label}" for v, label in zip(found[:, k], labels, strict=True) if v
        ]
        lines.append(f"{name}' = {' '.join(parts).lstrip('+') or '0'}")
    return lines
