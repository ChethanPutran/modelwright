"""The "Evaluate physics model" stage, and the evaluator the platform's Evaluation step uses for these models.

What is measured depends on the model:

- a **physics-informed network**: its error against the solver (built-in systems), how far its equation is from holding,
  and the coefficients it found;
- a **neural operator** or **learned laws of motion**: its error against the solver on new starts, after one moment, at
  the end of the time it learned and at several times that (does it stay stable?); how far each of its steps is from what
  the equation says should follow (the solver is started from the model's own state); how far a pendulum's
  energy has drifted from what it should be.

All of them are timed against the solver on the same questions. The solvers here are small and fast, so a network is
not always faster; the number says so.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pydantic import BaseModel, Field

from backend.core.engines.ml.evaluation.evaluators import Evaluator
from backend.core.pipeline.engine.plugin_stages import PluginStage, StageContext, StageInput
from modelwright_sciml import dynamics, operators, physics_model, pictures, pinn, systems
from modelwright_sciml.simulate import COLOR, wait_or_stop

REPORT = "report"
FIRST_SEED = 100_000  # no start repeats one it learned from
GRID, MOMENTS = 33, 21  # where a physics-informed network is compared with the solver
CHUNK = 65_536  # points at once
PLATE = 2
LIMIT = 1e6  # a prediction beyond this has blown up
Report = Callable[[float, str], None]


class EvaluatePhysicsSettings(BaseModel):
    model_path: str = ""  # filled from the step before it
    cases: int = Field(10, ge=1, le=500, description="new starts")
    longer: float = Field(3.0, ge=1, le=20, description="how many times the learned duration to look ahead")


def relative(found: np.ndarray, true: np.ndarray) -> float:
    return float(np.linalg.norm(found - true) / max(np.linalg.norm(true), 1e-12))


def _timed(run: Callable[[], np.ndarray]) -> tuple[np.ndarray, float]:
    begin = time.perf_counter()
    result = run()
    return result, time.perf_counter() - begin


def evaluate_model(folder: Path, config: EvaluatePhysicsSettings, report: Report, out: Path | None) -> dict[str, Any]:
    """The metrics, a summary and the views; pictures only when there is a folder ``out`` for them."""
    model = physics_model.read_config(folder)
    if model["method"] == pinn.METHOD:
        return _evaluate_network(folder, report, out)
    return _evaluate_stepper(folder, model, config, report, out)


def _evaluate_network(folder: Path, report: Report, out: Path | None) -> dict[str, Any]:
    model = pinn.load(folder).to(physics_model.device())
    device, stated = physics_model.device(), model.problem
    points = pinn.random_points(stated, 4096, torch.Generator().manual_seed(FIRST_SEED)).to(device)
    left, known = pinn.residual(model, points)
    size = max([float(d.detach().square().mean().sqrt()) for d in known.values()], default=1.0)
    off = float(left.detach().square().mean().sqrt())
    metrics: dict[str, Any] = {
        "equation_error": round(off, 8),
        "equation_error_relative": round(off / max(size, 1e-12), 6),
    }
    report(30, "Checked the equation")
    found = {k: float(v) for k, v in model.coefficients().items() if k in model.guess}
    rows: list[list[Any]] = []
    for name, number in found.items():
        true = stated.coefficients[name]
        metrics[f"found_{name}"] = round(number, 6)
        rows.append([name, round(number, 6), true, round(abs(number - true) / max(abs(true), 1e-12), 4)])
    views: list[dict[str, Any]] = []
    if rows:
        views.append({"viewer": "table", "title": "Coefficients it found", "columns": ["coefficient", "found", "true", "relative error"],
                      "rows": rows})  # fmt: skip
    told = [f"the equation is {metrics['equation_error_relative']:.2%} from holding"]
    told += [f"{r[0]} = {r[1]:.4g} (true {r[2]:g})" for r in rows]
    field, axes, seconds = _on_grid(model, device)
    if stated.system:
        system = systems.SYSTEMS[stated.system]
        times = axes["t"]
        true, solver = _timed(
            lambda: systems.solve_from_text(system, stated.coefficients, [stated.initial], GRID, times)[0, :, 0]
        )
        error = relative(field, true)
        metrics |= {"error_against_solver": round(error, 6), "speed_up": round(solver / max(seconds, 1e-9), 3)}
        told.insert(0, f"{error:.2%} from the solver's solution")
        scale = max(float(np.sqrt((true**2).mean())), 1e-12)
        over_time = [
            [float(t), float(np.sqrt(((a - b) ** 2).mean())) / scale]
            for t, a, b in zip(times, field, true, strict=True)
        ]
        views.append({"viewer": "chart", "title": "Error against the solver over time", "x_label": "t", "y_label": "Relative error",
                      "series": [{"name": "error", "points": over_time}]})  # fmt: skip
        views += _compare(field, true, times, stated.space, axes, out)
    elif stated.has_time:
        views += _compare(field, None, axes["t"], stated.space, axes, out)
    else:
        views += _compare(field[None], None, np.zeros(1), stated.space, axes, out)
    report(100, "Evaluated")
    return {"metrics": metrics, "summary": "; ".join(told), "views": views}


def _on_grid(model: pinn.PhysicsNet, device: torch.device) -> tuple[np.ndarray, dict[str, np.ndarray], float]:
    """The network's answer on a grid, ``[times, space...]``, and how long it took."""
    stated = model.problem
    axes = {n: np.linspace(*stated.coordinates[n], MOMENTS if n == "t" else GRID) for n in stated.names}
    grid = np.stack([a.ravel() for a in np.meshgrid(*axes.values(), indexing="ij")], axis=1).astype(np.float32)

    def answer() -> np.ndarray:
        with torch.no_grad():
            return torch.cat([model(p.to(device)).cpu() for p in torch.from_numpy(grid).split(CHUNK)]).numpy()

    values, seconds = _timed(answer)
    field = values.reshape([len(a) for a in axes.values()])
    return (np.moveaxis(field, -1, 0) if stated.has_time else field), axes, seconds


def _compare(field: np.ndarray, true: np.ndarray | None, times: np.ndarray, space: list[str], axes: dict[str, np.ndarray],
             out: Path | None) -> list[dict[str, Any]]:  # fmt: skip
    """The model's answer next to the solver's: pictures of a plate, curves of a line."""
    picks = sorted({0, len(times) // 4, len(times) // 2, len(times) - 1})
    if len(space) == PLATE:
        if out is None:
            return []
        limit = float(np.abs(field if true is None else true).max())
        rows = [("model", field, limit)]
        if true is not None:
            rows += [("solver", true, limit), ("difference x10", 10 * (field - true), limit)]
        files, captions = [], []
        for name, values, top in rows:
            for i in picks:
                files.append(pictures.draw(values[i], top, out, f"pictures/{name.replace(' ', '_')}_{i}.png"))
                captions.append(f"{name}, t = {times[i]:.2f}" if len(times) > 1 else name)
        return [{"viewer": "image_grid", "title": "The model's answer" + (" and the solver's" if true is not None else ""),
                 "files": files, "captions": captions}]  # fmt: skip
    line, wide = (axes[space[0]], field) if space else (times, field.reshape(1, -1))
    shown = picks if space else [0]
    series = [{"name": f"model, t = {times[i]:.2f}" if space else "model", "points": [[float(a), float(b)] for a, b in zip(line, wide[i], strict=True)]}
              for i in shown]  # fmt: skip
    if true is not None:
        series += [{"name": f"solver, t = {times[i]:.2f}", "points": [[float(a), float(b)] for a, b in zip(line, true[i], strict=True)]}
                   for i in shown]  # fmt: skip
    return [{"viewer": "chart", "title": "The model's answer" + (" and the solver's" if true is not None else ""),
             "x_label": space[0] if space else "t", "y_label": "u", "series": series[:8]}]  # fmt: skip


def _stepper(folder: Path, model: dict[str, Any]) -> Callable[[np.ndarray], np.ndarray]:
    """One moment of the model: states in, the states a moment later out."""
    if model["method"] == "sindy":
        found, names, degree = np.asarray(model["found"]), model["state"], model["degree"]
        return lambda z: dynamics.step(lambda s: dynamics.library(s, names, degree) @ found, z, model["span"], 4)
    device = physics_model.device()
    net = (operators if model["method"] in operators.METHODS else dynamics).build(model)
    physics_model.load_weights(folder, net)
    net.to(device)

    def advance(z: np.ndarray) -> np.ndarray:
        state = torch.from_numpy(z.astype(np.float32)).to(device)
        with torch.no_grad():
            after = net(state) if model["method"] in operators.METHODS else dynamics.step(net, state, model["span"], 2)
        return after.cpu().numpy()

    return advance


def _roll(advance: Callable[[np.ndarray], np.ndarray], starts: np.ndarray, moments: int) -> np.ndarray:
    states = [starts]
    for _ in range(moments):
        with np.errstate(over="ignore", invalid="ignore"):
            states.append(
                np.clip(np.nan_to_num(advance(states[-1]), nan=LIMIT, posinf=LIMIT, neginf=-LIMIT), -LIMIT, LIMIT)
            )
    return np.stack(states, axis=1)


def _evaluate_stepper(
    folder: Path, model: dict[str, Any], config: EvaluatePhysicsSettings, report: Report, out: Path | None
) -> dict[str, Any]:
    system, c, span = systems.SYSTEMS[model["system"]], model["coefficients"], model["span"]
    learned = model["moments"] - 1
    total = max(learned, round(learned * config.longer))
    times = np.arange(total + 1) * span
    rng = np.random.default_rng(FIRST_SEED)
    advance = _stepper(folder, model)
    is_field = system.kind == "field"
    texts = [systems.random_start(system, rng) for _ in range(config.cases)] if is_field else []

    def solver(resolution: int) -> np.ndarray:
        if is_field:
            return systems.solve_from_text(system, c, texts, resolution, times)
        return systems.solve_pendulum(system, c, starts, times)

    starts = np.empty(0) if is_field else systems.random_pendulums(system, config.cases, rng)
    true, solver_seconds = _timed(lambda: solver(model.get("resolution", 0)))
    report(30, "Solved the new cases")
    found, seconds = _timed(lambda: _roll(advance, true[:, 0], total))
    report(60, "Predicted the new cases")
    scale = max(
        float(np.sqrt((true[:, : learned + 1] ** 2).mean())), 1e-12
    )  # a field that fades keeps a fixed yardstick
    axes = (0, *range(2, true.ndim))
    errors = np.sqrt(((found - true) ** 2).mean(axis=axes)) / scale
    picks = np.unique(np.linspace(0, total - 1, 5).round().astype(int))
    offs = []
    for i in picks:  # what should follow the model's own state, by the solver
        should = (
            systems.advance(system, c, found[:, i], span)
            if np.abs(found[:, i]).max() < LIMIT
            else np.full_like(found[:, i], np.inf)
        )
        offs.append(min(float(np.sqrt(((found[:, i + 1] - should) ** 2).mean())) / scale, LIMIT))
    metrics: dict[str, Any] = {
        "error_one_moment": round(float(errors[1]), 6), "error_learned_time": round(float(errors[learned]), 6),
        "error_longer": round(float(errors[-1]), 6), "equation_error": round(float(np.mean(offs)), 6),
        "stable": bool(np.abs(found).max() < 10 * np.abs(true).max()), "speed_up": round(solver_seconds / max(seconds, 1e-9), 3),
    }  # fmt: skip
    rows: list[list[Any]] = [["after one moment", metrics["error_one_moment"]], ["at the end of the time it learned", metrics["error_learned_time"]],
                             [f"at {config.longer:g} times that", metrics["error_longer"]],
                             ["each step, against the equation", metrics["equation_error"]]]  # fmt: skip
    views: list[dict[str, Any]] = [{"viewer": "chart", "title": "Error against the solver over time", "x_label": "time", "y_label": "Relative error",
                                    "series": [{"name": "error", "points": [[float(t), min(float(e), LIMIT)] for t, e in zip(times, errors, strict=True)]}]}]  # fmt: skip
    if model["method"] == "fno":
        fine = 2 * model["resolution"] - 1
        finer = solver(fine)[:, : learned + 1]
        metrics["error_finer_grid"] = round(
            float(np.sqrt(((_roll(advance, finer[:, 0], learned)[:, -1] - finer[:, -1]) ** 2).mean()) / scale), 6
        )
        rows.append(
            [f"the time it learned, on a grid of {fine} points a side it never saw", metrics["error_finer_grid"]]
        )
    if is_field:
        views += _compare(found[0, : learned + 1, 0], true[0, : learned + 1, 0], times[: learned + 1], list(system.space),
                          systems.axes(system, model["resolution"]), out)  # fmt: skip
    else:
        energies = [("model", systems.energy(system, c, found[0])), ("solver", systems.energy(system, c, true[0]))]
        # against the solver's energy, not the start's: a damped pendulum is right to lose some
        drift = np.abs(systems.energy(system, c, found[:, -1]) - systems.energy(system, c, true[:, -1])).mean()
        metrics["energy_error"] = round(min(float(drift / systems.energy(system, c, true[:, 0]).mean()), LIMIT), 6)
        rows.append(["the energy it has then", metrics["energy_error"]])
        for title, pairs in (
            ("Energy over time", energies),
            (f"The {system.state[0]} over time", [("model", found[0, :, 0]), ("solver", true[0, :, 0])]),
        ):
            views.append({"viewer": "chart", "title": title, "x_label": "time", "y_label": title.split()[0 if title[0] == "E" else 1],
                          "series": [{"name": n, "points": [[float(t), float(np.clip(v, -LIMIT, LIMIT))] for t, v in zip(times, vs, strict=True)]}
                                     for n, vs in pairs]})  # fmt: skip
    views.insert(
        0,
        {
            "viewer": "table",
            "title": f"Relative errors on {config.cases} new starts",
            "columns": ["what", "relative error"],
            "rows": rows,
        },
    )
    report(100, "Evaluated")
    summary = (f"{metrics['error_learned_time']:.2%} from the solver at the end of the time it learned, "
               f"{metrics['error_longer']:.2%} at {config.longer:g} times that; {metrics['speed_up']:.3g}x the solver's speed")  # fmt: skip
    return {"metrics": metrics, "summary": summary, "views": views}


def evaluate(config: EvaluatePhysicsSettings, context: StageContext) -> dict[str, Any]:
    if not config.model_path:
        raise ValueError("no model to evaluate: connect a step that learns physics")

    def report(percent: float, message: str) -> None:
        wait_or_stop(context.hooks, "evaluating a physics model")
        context.hooks.report(percent, message, {})

    context.output_dir.mkdir(parents=True, exist_ok=True)
    result = evaluate_model(Path(config.model_path), config, report, context.output_dir)
    path = context.output_dir / "evaluation.json"
    path.write_text(
        json.dumps({"model": config.model_path, "summary": result["summary"], "metrics": result["metrics"]}, indent=2),
        encoding="utf-8",
    )
    return {"artifacts": {REPORT: str(path)}, **result}


def _for_the_platform(
    model_path: str, dataset_path: str, report: Report, may_read: Callable[[str], bool]
) -> dict[str, Any]:
    """The Evaluation step's call: new cases are simulated, so its dataset is not used."""
    result = evaluate_model(Path(model_path), EvaluatePhysicsSettings(), report, None)
    return {"metrics": result["metrics"], "summary": result["summary"]}


EVALUATOR = Evaluator("physics_model", "Physics model", physics_model.is_physics_model, _for_the_platform)


def stage() -> PluginStage:
    fields = [
        {"key": "cases", "label": "New starts", "type": "number", "min": 1, "max": 500, "default": 10,
         "helperText": "For learned simulators and laws of motion"},
        {"key": "longer", "label": "Look ahead, times the learned duration", "type": "number", "min": 1, "max": 20, "step": 0.5, "default": 3,
         "helperText": "Does it stay stable beyond the time it learned?"},
    ]  # fmt: skip
    return PluginStage(
        id="evaluate_physics_model", name="Evaluate physics model", config=EvaluatePhysicsSettings, run=evaluate, fields=fields,
        inputs=[StageInput("model_path", physics_model.KIND, True)], produces=[REPORT], color=COLOR,
    )  # fmt: skip
