"""The "Solve an equation" stage: a physics-informed network for a built-in or a typed-in equation. Connected to
Simulate physics, it learns that step's first case, and can find coefficients of the equation from its measurements."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from backend.core.engines.ml.runtime.hooks import TrainingStopped
from backend.core.engines.ml.training.programs import ProgramParams, run_program
from backend.core.pipeline.engine.plugin_stages import PluginStage, StageContext, StageInput
from modelwright_sciml import physics_model, pinn, problem, solutions, systems
from modelwright_sciml.expressions import parse_domain, parse_numbers
from modelwright_sciml.problem import Problem
from modelwright_sciml.simulate import COLOR

CUSTOM = "custom"
CHART_POINTS = 2000


class SolveEquationSettings(BaseModel):
    solutions_path: str = ""  # filled from a Simulate physics step before it, when there is one
    problem: str = "heat_plate"
    equation: str = Field("u_xx + u_yy = -1", max_length=1000)
    domain: str = Field("x=0..1, y=0..1", max_length=200)
    coefficients: str = Field("", max_length=200)
    initial: str = Field("", max_length=1000)
    initial_rate: str = Field("0", max_length=1000)
    boundary: str = Field("0", max_length=1000)
    unknown: str = Field("", max_length=200, description="coefficients to find, with first guesses")
    steps: int = Field(3000, ge=10, le=200_000)
    points: int = Field(8192, ge=64, le=1_000_000)
    batch_size: int = Field(512, ge=16, le=65_536)
    learning_rate: float = Field(3e-3, gt=0, le=0.1)
    hidden: int = Field(48, ge=4, le=512)
    layers: int = Field(3, ge=1, le=8)
    conditions: Literal["exact", "learned"] = "exact"
    seed: int = Field(0, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def _solvable(self) -> SolveEquationSettings:
        """A mistake in a typed equation is found when the pipeline is checked, not when the step runs."""
        parse_numbers(self.unknown)
        self.stated()
        return self

    def stated(self) -> Problem:
        if self.problem == CUSTOM:
            return Problem(
                equation=self.equation, coordinates=parse_domain(self.domain), coefficients=parse_numbers(self.coefficients),
                boundary=self.boundary, initial=self.initial, initial_rate=self.initial_rate,
            )  # fmt: skip
        system = systems.SYSTEMS.get(self.problem)
        if system is None or system.kind != "field":
            raise ValueError(f"the problem is {CUSTOM} or one of {', '.join(s.id for s in systems.fields_only())}")
        return problem.of_system(
            system, systems.with_defaults(system, parse_numbers(self.coefficients)), system.start, system.duration
        )


def solve(config: SolveEquationSettings, context: StageContext) -> dict[str, Any]:
    guesses = parse_numbers(config.unknown)
    if config.solutions_path:
        folder = Path(config.solutions_path)
        solutions.read(folder)  # a readable message when it holds something else
        stated = problem.read(folder)
    else:
        if guesses:
            raise ValueError("unknown coefficients are found from measurements: connect a Simulate physics step")
        folder, stated = context.output_dir / "problem", config.stated()
        stated.save(folder)
    out = context.output_dir / physics_model.KIND
    options: dict[str, Any] = {"points": config.points, "conditions": config.conditions}
    if guesses:
        options["unknown"] = "|".join(f"{k}:{v}" for k, v in guesses.items())
    batches = math.ceil(config.points / config.batch_size)
    result = run_program(
        ProgramParams(
            program=pinn.PROGRAM, dataset_path=str(folder), output_dir=str(out),
            package=pinn.network("physics_informed", len(stated.names), config.hidden, config.layers),
            learning_rate=config.learning_rate, batch_size=config.batch_size, max_steps=config.steps,
            num_epochs=math.ceil(config.steps / batches), scheduler="cosine", seed=config.seed, options=options,
        ),
        context.hooks,
    )  # fmt: skip
    if result["stopped_early"]:
        raise TrainingStopped("stopped while solving an equation")
    history, found = result["history"], result["coefficients_found"]
    stride = max(1, len(history) // CHART_POINTS)

    def line(key: str) -> list[list[float]]:
        return [[h["step"], h[key]] for h in history[::stride]]

    views: list[dict[str, Any]] = [
        {"viewer": "chart", "title": "How far the equation is from holding", "x_label": "Step", "y_label": "log10 of the squared error",
         "series": [{"name": "equation", "points": [[s, math.log10(max(v, 1e-12))] for s, v in line("train_equation")]}]},
        *({"viewer": "chart", "title": f"The coefficient {name}", "x_label": "Step", "y_label": name,
           "series": [{"name": name, "points": line(f"train_{name}")}]} for name in found),
    ]  # fmt: skip
    metrics = {"equation_error": round(result["metrics"]["final_equation"], 8), "parameters": result["parameters"]["total"],
               "seconds": result["seconds"], **{f"found_{k}": round(v, 6) for k, v in found.items()}}  # fmt: skip
    told = "; ".join(f"found {k} = {v:.4g}" for k, v in found.items())
    return {
        "artifacts": {physics_model.KIND: str(out)},
        "summary": f"{stated.equation}: squared equation error {metrics['equation_error']:.2e}"
        + (f"; {told}" if told else ""),
        "metrics": metrics,
        "views": views,
    }


def stage() -> PluginStage:
    custom = {"problem": [CUSTOM]}
    fields = [
        {"key": "problem", "label": "Problem", "type": "select", "default": "heat_plate",
         "options": [*({"value": s.id, "label": s.label} for s in systems.fields_only()),
                     {"value": CUSTOM, "label": "An equation of my own"}],
         "helperText": "Connected to Simulate physics, the step solves that system instead"},
        {"key": "equation", "label": "Equation for u", "type": "text", "default": "u_xx + u_yy = -1", "showWhen": custom,
         "helperText": "u_t, u_xx, u_xy are derivatives; + - * / **, sin cos tan tanh exp log sqrt abs, pi"},
        {"key": "domain", "label": "Where it holds", "type": "text", "default": "x=0..1, y=0..1", "showWhen": custom,
         "helperText": "The range of each of x, y and t, such as x=0..1, t=0..2"},
        {"key": "boundary", "label": "u at the edges", "type": "text", "default": "0", "showWhen": custom,
         "helperText": "A number or an expression of x, y and t"},
        {"key": "initial", "label": "u at the start", "type": "text", "default": "", "showWhen": custom,
         "helperText": "For equations with t, such as sin(pi*x)"},
        {"key": "unknown", "label": "Coefficients to find", "type": "text", "default": "",
         "helperText": "With a first guess, such as alpha=0.2; needs a Simulate physics step before this one"},
        {"key": "steps", "label": "Training steps", "type": "number", "min": 10, "max": 200000, "default": 3000},
    ]  # fmt: skip
    advanced = [
        {"key": "coefficients", "label": "Coefficients", "type": "text", "default": "",
         "helperText": "Such as alpha=0.1; a built-in problem's own when empty"},
        {"key": "initial_rate", "label": "u_t at the start", "type": "text", "default": "0", "showWhen": custom,
         "helperText": "For equations with u_tt"},
        {"key": "conditions", "label": "Edges and start", "type": "select", "default": "exact",
         "options": [{"value": "exact", "label": "Built into the answer"}, {"value": "learned", "label": "Learned, as part of the loss"}]},
        {"key": "hidden", "label": "Neurons per layer", "type": "number", "min": 4, "max": 512, "default": 48},
        {"key": "layers", "label": "Layers", "type": "number", "min": 1, "max": 8, "default": 3},
        {"key": "learning_rate", "label": "Learning rate", "type": "number", "min": 0.00001, "max": 0.1, "step": 0.0001, "default": 0.003},
        {"key": "points", "label": "Points the equation is checked at", "type": "number", "min": 64, "max": 1000000, "default": 8192},
        {"key": "batch_size", "label": "Points per step", "type": "number", "min": 16, "max": 65536, "default": 512},
        {"key": "seed", "label": "Seed", "type": "number", "min": 0, "default": 0},
    ]  # fmt: skip
    return PluginStage(
        id="solve_equation", name="Solve an equation", config=SolveEquationSettings, run=solve, fields=fields,
        advanced_fields=advanced, inputs=[StageInput("solutions_path", solutions.KIND, False)],
        produces=[physics_model.KIND], color=COLOR,
    )  # fmt: skip
