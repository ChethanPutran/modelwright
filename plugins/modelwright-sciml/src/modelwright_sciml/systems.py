"""The physical systems the plugin knows, and the small solvers that compute them (numpy, no other package).

Fields on a line or a square (heat, waves, Burgers) are solved by finite differences on a grid finer than the one
asked for, stepped with fourth-order Runge-Kutta; pendulums by Runge-Kutta alone. A state is everything the next
moment depends on: a wave's is its height and its speed. Fields are zero at the edges.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from modelwright_sciml.expressions import parse

FINE_CELLS = {1: 256, 2: 64}  # cells a side the solver uses at least, by dimensions
ODE_STEP = 0.01
DIFFUSION_LIMIT, WAVE_LIMIT, FLOW_LIMIT = 2.5, 2.5, 1.0  # stable steps of RK4 on central differences, with a margin
SINES = 4  # the highest sine in a random start


@dataclass(frozen=True)
class System:
    id: str
    label: str
    kind: Literal["field", "pendulum"]
    laws: tuple[str, ...]  # as shown to the user; a field's first one is what a physics-informed network solves
    coefficients: dict[str, float]
    state: tuple[str, ...]  # the names of its state's channels
    space: dict[str, tuple[float, float]] = field(default_factory=dict)
    duration: float = 1.0
    start: str = ""  # a field's first case, zero at the edges
    canonical: bool = False  # its state is (positions, momenta), so it may be learned as a Hamiltonian


SYSTEMS: dict[str, System] = {
    s.id: s
    for s in (
        System("heat_plate", "Heat in a plate", "field", ("u_t = alpha*(u_xx + u_yy)",), {"alpha": 0.05}, ("u",),
               {"x": (0.0, 1.0), "y": (0.0, 1.0)}, start="16*x*(1-x)*y*(1-y)*exp(-20*((x-0.35)**2 + (y-0.6)**2))"),
        System("heat_rod", "Heat in a rod", "field", ("u_t = alpha*u_xx",), {"alpha": 0.1}, ("u",),
               {"x": (0.0, 1.0)}, start="4*x*(1-x)*exp(-20*(x-0.35)**2)"),
        System("wave", "Wave on a string", "field", ("u_tt = c**2*u_xx",), {"c": 1.0}, ("u", "u_t"),
               {"x": (0.0, 1.0)}, start="sin(pi*x) + 0.5*sin(2*pi*x)"),
        System("burgers", "Burgers' equation (a wave that steepens)", "field", ("u_t + u*u_x = nu*u_xx",),
               {"nu": 0.05}, ("u",), {"x": (-1.0, 1.0)}, start="-sin(pi*x)"),
        System("pendulum", "Pendulum", "pendulum", ("angle' = p", "p' = -gravity*sin(angle) - damping*p"),
               {"gravity": 1.0, "damping": 0.0}, ("angle", "p"), duration=10.0, canonical=True),
        System("double_pendulum", "Double pendulum (chaotic)", "pendulum",
               ("two rods of length 1 with masses of 1, one hanging from the other",), {"gravity": 1.0},
               ("angle1", "angle2", "p1", "p2"), duration=10.0, canonical=True),
    )
}  # fmt: skip


def fields_only() -> list[System]:
    return [s for s in SYSTEMS.values() if s.kind == "field"]


def with_defaults(system: System, given: dict[str, float]) -> dict[str, float]:
    """The system's coefficients with the ``given`` ones changed."""
    unknown = sorted(set(given) - set(system.coefficients))
    if unknown:
        raise ValueError(f"{system.label} has no coefficient {unknown[0]!r}; it has {', '.join(system.coefficients)}")
    values = {**system.coefficients, **given}
    if any(v < 0 for v in values.values()):
        raise ValueError("coefficients must not be negative")
    return values


def axes(system: System, resolution: int) -> dict[str, np.ndarray]:
    return {name: np.linspace(low, high, resolution) for name, (low, high) in system.space.items()}


def random_start(system: System, rng: np.random.Generator) -> str:
    """A field's random start as text: a few sines, zero at the edges, at most about 1 high."""
    waves = []
    for name, (low, high) in system.space.items():
        waves.append(
            [f"sin({k}*pi*({name} - {low:g})/{high - low:g})".replace("- -", "+ ") for k in range(1, SINES + 1)]
        )
    if len(waves) == 1:
        terms = [(rng.normal() / (i + 1), w) for i, w in enumerate(waves[0])]
    else:
        terms = [(rng.normal() / (i + j + 1), f"{a}*{b}") for i, a in enumerate(waves[0]) for j, b in enumerate(waves[1])
                 if i + j < SINES - 1]  # fmt: skip
    scale = max(sum(abs(a) for a, _ in terms) / 1.5, 1e-6)
    return " + ".join(f"({a / scale:.5f})*{w}" for a, w in terms)


def start_state(system: System, text: str, resolution: int) -> np.ndarray:
    """A field's state ``[channels, grid]`` from the text of its start (its speed, where it has one, is zero)."""
    names = list(system.space)
    grid = dict(zip(names, np.meshgrid(*axes(system, resolution).values(), indexing="ij"), strict=True))
    shape = next(iter(grid.values())).shape
    u = np.broadcast_to(np.asarray(parse(text, names).evaluate(grid, np), dtype=np.float64), shape)
    return clamp(np.stack([u, *(np.zeros(shape) for _ in system.state[1:])]), len(names))


def clamp(state: np.ndarray, dims: int) -> np.ndarray:
    """The state with its edges set to zero (the last ``dims`` axes are the grid)."""
    out = np.zeros_like(state)
    inside = (..., *(slice(1, -1) for _ in range(dims)))
    out[inside] = state[inside]
    return out


def _laplacian(u: np.ndarray, steps: list[float]) -> np.ndarray:
    out = np.zeros_like(u)
    if len(steps) == 1:
        out[..., 1:-1] = (u[..., 2:] - 2 * u[..., 1:-1] + u[..., :-2]) / steps[0] ** 2
    else:
        out[..., 1:-1, 1:-1] = (u[..., 2:, 1:-1] - 2 * u[..., 1:-1, 1:-1] + u[..., :-2, 1:-1]) / steps[0] ** 2 + (
            u[..., 1:-1, 2:] - 2 * u[..., 1:-1, 1:-1] + u[..., 1:-1, :-2]
        ) / steps[1] ** 2
    return out


def _field_rate(
    system: System, c: dict[str, float], steps: list[float]
) -> tuple[Callable[[np.ndarray], np.ndarray], float]:
    """How fast a field's state (channels on axis 1) changes, and the largest stable step in time."""
    dims, h = len(steps), min(steps)
    if system.id in ("heat_plate", "heat_rod"):
        return lambda s: c["alpha"] * _laplacian(s, steps), DIFFUSION_LIMIT * h**2 / (4 * dims * max(c["alpha"], 1e-9))
    if system.id == "wave":

        def wave(s: np.ndarray) -> np.ndarray:
            return np.stack([s[:, 1], c["c"] ** 2 * _laplacian(s[:, 0], steps)], axis=1)

        return wave, WAVE_LIMIT * h / (2 * max(c["c"], 1e-9))

    def burgers(s: np.ndarray) -> np.ndarray:
        out = c["nu"] * _laplacian(s, steps)
        out[..., 1:-1] -= (s[..., 2:] ** 2 - s[..., :-2] ** 2) / (4 * steps[0])  # the flow u*u_x as a flux
        return out

    return burgers, min(DIFFUSION_LIMIT * h**2 / (4 * max(c["nu"], 1e-9)), FLOW_LIMIT * h / 2)


def pendulum_rate(system: System, c: dict[str, float]) -> Callable[[np.ndarray], np.ndarray]:
    if system.id == "pendulum":
        return lambda z: np.stack([z[:, 1], -c["gravity"] * np.sin(z[:, 0]) - c["damping"] * z[:, 1]], axis=1)

    def double(z: np.ndarray) -> np.ndarray:
        a, b, p, q = z.T
        d, g = a - b, c["gravity"]
        bottom = 1 + np.sin(d) ** 2
        one = p * q * np.sin(d) / bottom
        two = (p**2 + 2 * q**2 - 2 * p * q * np.cos(d)) * np.sin(2 * d) / (2 * bottom**2)
        return np.stack([(p - q * np.cos(d)) / bottom, (2 * q - p * np.cos(d)) / bottom,
                         -2 * g * np.sin(a) - one + two, -g * np.sin(b) + one - two], axis=1)  # fmt: skip

    return double


def energy(system: System, c: dict[str, float], z: np.ndarray) -> np.ndarray:
    """A pendulum's energy at each state (states on the last axis); zero when it hangs still."""
    if system.id == "pendulum":
        return np.asarray(z[..., 1] ** 2 / 2 + c["gravity"] * (1 - np.cos(z[..., 0])))
    a, b, p, q = np.moveaxis(z, -1, 0)
    moving = (p**2 + 2 * q**2 - 2 * p * q * np.cos(a - b)) / (2 * (1 + np.sin(a - b) ** 2))
    return np.asarray(moving + c["gravity"] * (3 - 2 * np.cos(a) - np.cos(b)))


def random_pendulums(system: System, count: int, rng: np.random.Generator) -> np.ndarray:
    """Starts at rest or slowly moving, swinging but not going over the top."""
    half = len(system.state) // 2
    return np.concatenate([rng.uniform(-1.5, 1.5, (count, half)), rng.uniform(-0.5, 0.5, (count, half))], axis=1)


def _integrate(
    rate: Callable[[np.ndarray], np.ndarray], state: np.ndarray, times: np.ndarray, largest: float
) -> np.ndarray:
    out = [state]
    for span in np.diff(times):
        count = max(1, math.ceil(span / largest))
        h = span / count
        for _ in range(count):
            a = rate(state)
            b = rate(state + h / 2 * a)
            c = rate(state + h / 2 * b)
            state = state + h / 6 * (a + 2 * b + 2 * c + rate(state + h * c))
        out.append(state)
    return np.stack(out, axis=1)


def solve_pendulum(system: System, c: dict[str, float], starts: np.ndarray, times: np.ndarray) -> np.ndarray:
    """``[cases, times, state]``."""
    return _integrate(pendulum_rate(system, c), np.asarray(starts, dtype=np.float64), times, ODE_STEP)


def refinement(system: System, resolution: int) -> int:
    return max(1, math.ceil(FINE_CELLS[len(system.space)] / (resolution - 1)))


def solve_field(
    system: System, c: dict[str, float], starts: np.ndarray, times: np.ndarray, finer: int = 1
) -> np.ndarray:
    """``[cases, times, channels, grid]`` from starts ``[cases, channels, fine grid]``, every ``finer``-th point kept."""
    size = starts.shape[-1]
    steps = [(high - low) / (size - 1) for low, high in system.space.values()]
    rate, largest = _field_rate(system, c, steps)
    solved = _integrate(rate, np.asarray(starts, dtype=np.float64), times, largest)
    return solved[(..., *(slice(None, None, finer) for _ in steps))]


def solve_from_text(
    system: System, c: dict[str, float], starts: list[str], resolution: int, times: np.ndarray
) -> np.ndarray:
    finer = refinement(system, resolution)
    fine = (resolution - 1) * finer + 1
    return solve_field(system, c, np.stack([start_state(system, s, fine) for s in starts]), times, finer)


def _refine(field: np.ndarray, axis: int, size: int) -> np.ndarray:
    """The field on ``size`` points along ``axis``, as a sum of sines: exact for smooth fields that are zero at both
    ends, where a spline would bend them the wrong way."""
    from scipy.fft import dst, idst

    field = np.moveaxis(np.asarray(field, dtype=np.float64), axis, -1)
    waves = dst(field[..., 1:-1], type=1)
    padded = np.zeros((*waves.shape[:-1], size - 2))
    padded[..., : waves.shape[-1]] = waves * (size - 1) / (field.shape[-1] - 1)
    out = np.zeros((*waves.shape[:-1], size))
    out[..., 1:-1] = idst(padded, type=1)
    return np.moveaxis(out, -1, axis)


def advance(system: System, c: dict[str, float], states: np.ndarray, span: float) -> np.ndarray:
    """Each state after ``span`` of time, by the solver: what the equation says should follow it."""
    times = np.array([0.0, span])
    if system.kind == "pendulum":
        return solve_pendulum(system, c, states, times)[:, 1]
    resolution, dims = states.shape[-1], len(system.space)
    finer = refinement(system, resolution)
    fine = (resolution - 1) * finer + 1
    states = clamp(states, dims)
    for axis in range(-dims, 0):
        states = _refine(states, axis, fine)
    return solve_field(system, c, states, times, finer)[:, 1]
