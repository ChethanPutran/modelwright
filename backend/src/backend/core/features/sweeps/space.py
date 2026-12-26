"""Search spaces and the three strategies that pick a trial's parameters.

- **grid:** every combination of the parameters' values, in order. Only ``choice`` and ``int_uniform`` parameters
  have a finite set of values, so a continuous range is refused for a grid.
- **random:** each parameter drawn independently (log-uniform ranges in log space), seeded by sweep id and trial
  number so a resumed sweep draws the same values.
- **bayesian:** a Tree-structured Parzen Estimator with independent parameters (as Optuna's default TPE): after
  ``TPE_STARTUP_TRIALS`` random trials, finished trials are split into the best ``TPE_GAMMA`` share ("good") and the
  rest ("bad", pruned trials included); per parameter, ``TPE_CANDIDATES`` values are drawn from a Parzen density over
  the good values and the one with the highest good/bad density ratio is taken. Interactions between parameters are
  not modelled.
"""

from __future__ import annotations

import itertools
import math
import random
from typing import Any

from backend.core.features.sweeps.models import Parameter, ParameterKind, Strategy, SweepError

# Training settings a sweep does not vary: what the data is, where training starts, where it runs, how checkpoints are
# kept and how a trial is measured (a different validation split or fold count makes trials incomparable).
UNSEARCHABLE_KEYS = frozenset(
    {
        "modality",
        "learning_task",
        "graph_task",
        "target_column",
        "init",
        "resume_from",
        "validation_split",
        "data_seed",
        "cv_folds",
        "num_processes",
        "num_nodes",
        "node_rank",
        "master_addr",
        "master_port",
        "distributed_backend",
        "compute_pool",
        "compute_gpus",
        "compute_node",
        "run_if",
        "checkpoint_steps",
        "checkpoint_every_epochs",
        "save_total_limit",
        "checkpoint_retention",
        "keep_best",
        "keep_best_metric",
        "keep_last",
    }
)
MAX_GRID_POINTS = 1000
TPE_STARTUP_TRIALS = 4
TPE_GAMMA = 0.25
TPE_CANDIDATES = 24
TPE_MIN_BANDWIDTH = 0.05  # of the range, so one good value does not collapse the density to a point


def validate_space(space: list[Parameter], strategy: Strategy) -> None:
    """Refuse empty, duplicated or malformed parameters, and continuous ranges in a grid."""
    if not space:
        raise SweepError("The search space is empty: add at least one parameter")
    keys = [p.key for p in space]
    if len(set(keys)) != len(keys):
        raise SweepError("Each parameter may appear once in the search space")
    for p in space:
        if p.kind is ParameterKind.CHOICE:
            if not p.values:
                raise SweepError(f"{p.key}: a choice needs at least one value")
            continue
        if p.low is None or p.high is None or p.low > p.high:
            raise SweepError(f"{p.key}: a range needs low <= high")
        if p.kind is ParameterKind.LOG_UNIFORM and p.low <= 0:
            raise SweepError(f"{p.key}: a log-uniform range needs low > 0")
        if strategy is Strategy.GRID and p.kind is not ParameterKind.INT_UNIFORM:
            raise SweepError(f"{p.key}: a grid needs choice or int_uniform parameters (a {p.kind} range is endless)")
    if strategy is Strategy.GRID and grid_size(space) > MAX_GRID_POINTS:
        raise SweepError(f"The grid has {grid_size(space)} points; at most {MAX_GRID_POINTS}")


def _values(p: Parameter) -> list[Any]:
    if p.kind is ParameterKind.CHOICE:
        return list(p.values)
    return list(range(int(p.low or 0), int(p.high or 0) + 1))


def grid_size(space: list[Parameter]) -> int:
    return math.prod(len(_values(p)) for p in space)


def grid_point(space: list[Parameter], index: int) -> dict[str, Any] | None:
    """The ``index``-th combination (0-based), or None past the end of the grid."""
    point = next(itertools.islice(itertools.product(*(_values(p) for p in space)), index, None), None)
    return None if point is None else {p.key: v for p, v in zip(space, point, strict=True)}


def _draw(p: Parameter, rng: random.Random) -> Any:
    if p.kind is ParameterKind.CHOICE:
        return rng.choice(list(p.values))
    low, high = float(p.low or 0), float(p.high or 0)
    if p.kind is ParameterKind.LOG_UNIFORM:
        return float(f"{math.exp(rng.uniform(math.log(low), math.log(high))):.4g}")
    if p.kind is ParameterKind.INT_UNIFORM:
        return rng.randint(int(low), int(high))
    return float(f"{rng.uniform(low, high):.4g}")


def random_point(space: list[Parameter], rng: random.Random) -> dict[str, Any]:
    return {p.key: _draw(p, rng) for p in space}


# ---------------------------------------------------------------- TPE


def _to_unit(p: Parameter, value: float) -> float:
    """A numeric value mapped to 0..1 of its range (log space for log-uniform)."""
    low, high = float(p.low or 0), float(p.high or 0)
    if p.kind is ParameterKind.LOG_UNIFORM:
        low, high, value = math.log(low), math.log(high), math.log(max(value, 1e-300))
    return 0.5 if high == low else (value - low) / (high - low)


def _from_unit(p: Parameter, unit: float) -> Any:
    low, high = float(p.low or 0), float(p.high or 0)
    if p.kind is ParameterKind.LOG_UNIFORM:
        return float(f"{math.exp(math.log(low) + unit * (math.log(high) - math.log(low))):.4g}")
    value = low + unit * (high - low)
    return round(value) if p.kind is ParameterKind.INT_UNIFORM else float(f"{value:.4g}")


def _parzen(unit: float, centres: list[float]) -> float:
    """Density at ``unit`` of a mixture: one Gaussian per observation plus a uniform prior over 0..1."""
    width = max(TPE_MIN_BANDWIDTH, 1 / math.sqrt(len(centres) + 1))
    gauss = sum(math.exp(-0.5 * ((unit - c) / width) ** 2) / (width * math.sqrt(2 * math.pi)) for c in centres)
    return (gauss + 1.0) / (len(centres) + 1)


def _tpe_numeric(p: Parameter, good: list[Any], bad: list[Any], rng: random.Random) -> Any:
    good_u = [_to_unit(p, float(v)) for v in good]
    bad_u = [_to_unit(p, float(v)) for v in bad]
    width = max(TPE_MIN_BANDWIDTH, 1 / math.sqrt(len(good_u) + 1))
    candidates = []
    for _ in range(TPE_CANDIDATES):
        if not good_u or rng.random() < 1 / (len(good_u) + 1):
            candidates.append(rng.random())
        else:
            candidates.append(min(1.0, max(0.0, rng.gauss(rng.choice(good_u), width))))
    best = max(candidates, key=lambda u: _parzen(u, good_u) / _parzen(u, bad_u))
    return _from_unit(p, best)


def _tpe_choice(p: Parameter, good: list[Any], bad: list[Any], rng: random.Random) -> Any:
    options = list(p.values)

    def weight(option: Any, seen: list[Any]) -> float:
        return (seen.count(option) + 1) / (len(seen) + len(options))

    drawn = rng.choices(options, weights=[weight(o, good) for o in options], k=TPE_CANDIDATES)
    return max(drawn, key=lambda o: weight(o, good) / weight(o, bad))


def tpe_point(
    space: list[Parameter],
    finished: list[tuple[dict[str, Any], float]],
    pruned: list[dict[str, Any]],
    maximize: bool,
    rng: random.Random,
) -> dict[str, Any]:
    """Parameters for the next trial from ``finished`` (params, objective) and ``pruned`` trials' params."""
    if len(finished) < TPE_STARTUP_TRIALS:
        return random_point(space, rng)
    ranked = sorted(finished, key=lambda f: f[1], reverse=maximize)
    n_good = max(1, math.ceil(TPE_GAMMA * len(ranked)))
    good = [params for params, _ in ranked[:n_good]]
    bad = [params for params, _ in ranked[n_good:]] + pruned
    point = {}
    for p in space:
        good_v = [g[p.key] for g in good if p.key in g]
        bad_v = [b[p.key] for b in bad if p.key in b]
        sample = _tpe_choice if p.kind is ParameterKind.CHOICE else _tpe_numeric
        point[p.key] = sample(p, good_v, bad_v, rng)
    return point
