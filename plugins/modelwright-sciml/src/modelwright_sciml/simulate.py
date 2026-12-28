"""The "Simulate physics" stage: solutions of a system computed by a small solver, as data for the learning stages."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from pydantic import BaseModel, Field, field_validator

from backend.core.engines.ml.runtime.hooks import RunHooks, TrainingStopped
from backend.core.pipeline.engine.plugin_stages import PluginStage, StageContext
from modelwright_sciml import pictures, problem, solutions, systems
from modelwright_sciml.expressions import parse_numbers

BATCH = 8  # cases solved together
COLOR = "#0f766e"
SHOWN_TIMES = 4


class SimulatePhysicsSettings(BaseModel):
    system: str = "heat_plate"
    cases: int = Field(40, ge=1, le=2000)
    resolution: int = Field(33, ge=9, le=257, description="points along each side")
    snapshots: int = Field(21, ge=3, le=1001, description="moments kept, from the start to the end")
    duration: float = Field(0.0, ge=0, le=1000, description="0: the system's own")
    coefficients: str = Field("", max_length=200)
    noise: float = Field(0.0, ge=0, le=1, description="measurement noise, as a part of the values' spread")
    seed: int = Field(0, ge=0, le=2**31 - 1)

    @field_validator("system")
    @classmethod
    def _known(cls, value: str) -> str:
        if value not in systems.SYSTEMS:
            raise ValueError(f"the systems are {', '.join(systems.SYSTEMS)}")
        return value


def wait_or_stop(hooks: RunHooks, doing: str) -> None:
    while (state := hooks.control()) == "paused":
        time.sleep(0.5)
    if state == "stopped":
        raise TrainingStopped(f"stopped while {doing}")


def simulate(config: SimulatePhysicsSettings, context: StageContext) -> dict[str, Any]:
    system = systems.SYSTEMS[config.system]
    if len(system.space) == 2 and config.resolution > 129:  # noqa: PLR2004
        raise ValueError("a plate can have at most 129 points a side; lower the resolution")
    coefficients = systems.with_defaults(system, parse_numbers(config.coefficients))
    duration = config.duration or system.duration
    times = np.linspace(0, duration, config.snapshots)
    rng = np.random.default_rng(config.seed)
    starts: list[str] = []
    if system.kind == "field":  # the first case is the system's own start, the others random
        starts = [system.start, *(systems.random_start(system, rng) for _ in range(config.cases - 1))]
    else:
        pendulums = systems.random_pendulums(system, config.cases, rng)
    parts = []
    for begin in range(0, config.cases, BATCH):
        wait_or_stop(context.hooks, "simulating")
        end = min(begin + BATCH, config.cases)
        if system.kind == "field":
            parts.append(systems.solve_from_text(system, coefficients, starts[begin:end], config.resolution, times))
        else:
            parts.append(systems.solve_pendulum(system, coefficients, pendulums[begin:end], times))
        context.hooks.report(100 * end / config.cases, f"Case {end} of {config.cases}", {})
    solution = np.concatenate(parts)
    if not np.isfinite(solution).all():
        raise ValueError("the solver did not stay finite with these coefficients; make them smaller")
    observed = solution + config.noise * solution.std() * rng.normal(size=solution.shape)
    meta = solutions.SolutionsMeta(
        system=system.id, coefficients=coefficients, times=times.tolist(), starts=starts, noise=config.noise,
        axes={k: v.tolist() for k, v in systems.axes(system, config.resolution).items()},
    )  # fmt: skip
    folder = context.output_dir / solutions.KIND
    solutions.write(folder, meta, solution, observed)
    if system.kind == "field":
        problem.of_system(system, coefficients, starts[0], duration).save(folder)
    return {
        "artifacts": {solutions.KIND: str(folder), "data": str(folder)},
        "summary": f"{config.cases} cases of {system.label.lower()}, {config.snapshots} moments each",
        "metrics": {"cases": config.cases, "snapshots": config.snapshots, "largest_value": round(float(np.abs(solution).max()), 6)},
        "views": _views(system, meta, observed, context),
    }  # fmt: skip


def _views(
    system: systems.System, meta: solutions.SolutionsMeta, data: np.ndarray, context: StageContext
) -> list[dict[str, Any]]:
    law = {"viewer": "table", "title": "The system", "columns": ["what", "value"],
           "rows": [*(["law", law] for law in system.laws), *([k, v] for k, v in meta.coefficients.items())]}  # fmt: skip
    first = data[0]
    if len(system.space) == 2:  # noqa: PLR2004
        picks = np.linspace(0, len(first) - 1, SHOWN_TIMES).round().astype(int)
        limit = float(np.abs(first).max())
        files = [pictures.draw(first[i, 0], limit, context.output_dir, f"case_1/{i}.png") for i in picks]
        return [{"viewer": "image_grid", "title": "The first case over time", "files": files,
                 "captions": [f"t = {meta.times[i]:.2f}" for i in picks]}, law]  # fmt: skip
    if system.kind == "field":
        x, picks = next(iter(meta.axes.values())), np.linspace(0, len(first) - 1, SHOWN_TIMES).round().astype(int)
        series = [{"name": f"t = {meta.times[i]:.2f}", "points": [[a, float(b)] for a, b in zip(x, first[i, 0], strict=True)]}
                  for i in picks]  # fmt: skip
        return [
            {"viewer": "chart", "title": "The first case over time", "x_label": "x", "y_label": "u", "series": series},
            law,
        ]
    series = [{"name": name, "points": [[t, float(v)] for t, v in zip(meta.times, first[:, k], strict=True)]}
              for k, name in enumerate(system.state)]  # fmt: skip
    return [
        {
            "viewer": "chart",
            "title": "The first case over time",
            "x_label": "time",
            "y_label": "value",
            "series": series,
        },
        law,
    ]


def stage() -> PluginStage:
    fields = [
        {"key": "system", "label": "System", "type": "select", "default": "heat_plate",
         "options": [{"value": s.id, "label": s.label} for s in systems.SYSTEMS.values()]},
        {"key": "cases", "label": "Cases", "type": "number", "min": 1, "max": 2000, "default": 40,
         "helperText": "Each starts differently"},
        {"key": "noise", "label": "Measurement noise", "type": "number", "min": 0, "max": 1, "step": 0.01, "default": 0,
         "helperText": "As a part of the values' spread: 0.05 is 5 %"},
    ]  # fmt: skip
    advanced = [
        {"key": "coefficients", "label": "Coefficients", "type": "text", "default": "",
         "helperText": "Such as alpha=0.1; the system's own when empty"},
        {"key": "resolution", "label": "Points along each side", "type": "number", "min": 9, "max": 257, "default": 33},
        {"key": "snapshots", "label": "Moments kept", "type": "number", "min": 3, "max": 1001, "default": 21},
        {"key": "duration", "label": "Duration", "type": "number", "min": 0, "max": 1000, "step": 0.5, "default": 0,
         "helperText": "0: the system's own (1 for fields, 10 for pendulums)"},
        {"key": "seed", "label": "Seed", "type": "number", "min": 0, "default": 0},
    ]  # fmt: skip
    return PluginStage(
        id="simulate_physics", name="Simulate physics", config=SimulatePhysicsSettings, run=simulate, fields=fields,
        advanced_fields=advanced, produces=[solutions.KIND, "data"], color=COLOR,
    )  # fmt: skip
