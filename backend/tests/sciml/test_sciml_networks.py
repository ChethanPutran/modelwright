"""The ``modelwright-sciml`` plugin, second part: physics-informed networks, neural operators, learned laws of motion
and their evaluation. Budgets are small: the tests ask for learning, not for the best result."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from first_party_plugins import registered

from backend.core.engines.ml.evaluation.evaluators import evaluator_for, run_evaluator
from backend.core.engines.ml.runtime.hooks import RunHooks, TrainingStopped
from backend.core.engines.ml.training.programs import PROGRAMS, ProgramError, ProgramParams, run_program
from backend.core.pipeline.engine.plugin_stages import PLUGIN_STAGES, StageContext
from backend.core.pipeline.engine.viewers import check_views


@pytest.fixture(autouse=True)
def plugin() -> Iterator[Any]:
    with registered("modelwright-sciml") as module:
        yield module


def _run(stage_id: str, out: Path, settings: dict[str, Any], control: Any = lambda: None) -> dict[str, Any]:
    stage = PLUGIN_STAGES.get(stage_id)
    result: dict[str, Any] = stage.run(
        stage.config.model_validate(settings), StageContext(out, RunHooks(control=control), "default")
    )
    check_views(result["views"], out)
    return result


def _simulated(tmp_path_factory: pytest.TempPathFactory, settings: dict[str, Any]) -> str:
    with registered("modelwright-sciml"):
        out = tmp_path_factory.mktemp("solutions")
        return str(_run("simulate_physics", out, settings)["artifacts"]["solutions"])


@pytest.fixture(scope="module")
def fields(tmp_path_factory: pytest.TempPathFactory) -> str:
    return _simulated(tmp_path_factory, {"system": "burgers", "cases": 20, "resolution": 17, "snapshots": 11})


@pytest.fixture(scope="module")
def swings(tmp_path_factory: pytest.TempPathFactory) -> str:
    return _simulated(tmp_path_factory, {"system": "pendulum", "cases": 20, "snapshots": 51, "duration": 5})


def test_a_network_solves_the_heat_equation_without_data(tmp_path: Path) -> None:
    solved = _run("solve_equation", tmp_path / "s", {"problem": "heat_rod", "steps": 400, "points": 2048, "hidden": 32})
    folder = Path(solved["artifacts"]["physics_model"])
    report = _run("evaluate_physics_model", tmp_path / "e", {"model_path": str(folder)})
    assert report["metrics"]["error_against_solver"] < 0.05, report["summary"]
    assert (folder / "graph.json").is_file() and json.loads((folder / "spec.json").read_text())[
        "kind"
    ] == "physics_informed"


def test_a_network_finds_an_unknown_coefficient(tmp_path: Path) -> None:
    simulated = _run("simulate_physics", tmp_path / "d", {"system": "heat_rod", "cases": 1, "noise": 0.02})
    path = simulated["artifacts"]["solutions"]
    solved = _run("solve_equation", tmp_path / "s", {"solutions_path": path, "unknown": "alpha=0.3", "steps": 600,
                                                     "points": 2048, "hidden": 32})  # fmt: skip
    assert solved["metrics"]["found_alpha"] == pytest.approx(0.1, rel=0.15)
    report = _run("evaluate_physics_model", tmp_path / "e", {"model_path": solved["artifacts"]["physics_model"]})
    assert report["views"][0]["rows"][0][:1] == ["alpha"] and report["views"][0]["rows"][0][2] == 0.1


@pytest.mark.parametrize("conditions", ["exact", "learned"])
def test_a_typed_equation_is_solved(tmp_path: Path, conditions: str) -> None:
    """u'' = -pi**2 sin(pi x) with u = 1 at both ends has the solution 1 + sin(pi x)."""
    from modelwright_sciml import pinn

    settings = {"problem": "custom", "equation": "u_xx = -pi**2*sin(pi*x)", "domain": "x=0..1", "boundary": "1",
                "steps": 500, "points": 1024, "batch_size": 256, "hidden": 24, "conditions": conditions}  # fmt: skip
    solved = _run("solve_equation", tmp_path / "s", settings)
    x = torch.linspace(0, 1, 21)[:, None]
    with torch.no_grad():
        u = pinn.load(Path(solved["artifacts"]["physics_model"]))(x)
    assert float((u - 1 - torch.sin(torch.pi * x[:, 0])).abs().max()) < 0.1
    report = _run("evaluate_physics_model", tmp_path / "e", {"model_path": solved["artifacts"]["physics_model"]})
    assert "error_against_solver" not in report["metrics"]  # there is no solver for it


def test_built_in_conditions_hold_before_any_training() -> None:
    from modelwright_sciml import pinn
    from modelwright_sciml.problem import Problem

    stated = Problem(equation="u_tt = u_xx", coordinates={"x": (0, 1), "t": (0, 2)}, boundary="0",
                     initial="sin(pi*x)", initial_rate="x*(1-x)")  # fmt: skip
    net = pinn.PhysicsNet(
        torch.nn.Sequential(torch.nn.Linear(2, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1)), stated, True, {}
    )
    x = torch.linspace(0, 1, 9)
    start = torch.stack([x, torch.zeros(9)], 1)
    torch.testing.assert_close(net(start), torch.sin(torch.pi * x))
    at = {"x": x, "t": torch.zeros(9, requires_grad=True)}
    rate = pinn.differentiate(net(torch.stack(list(at.values()), 1)), at, "t", {})
    torch.testing.assert_close(rate, x * (1 - x))
    edge = torch.stack([torch.tensor([0.0, 1.0] * 4), torch.linspace(0, 2, 8)], 1)
    torch.testing.assert_close(net(edge), torch.zeros(8), atol=1e-5, rtol=0)


def _program(folder: str, out: Path, package: dict[str, Any], **options: Any) -> ProgramParams:
    return ProgramParams(program="physics_informed", dataset_path=folder, output_dir=str(out), package=package,
                         max_steps=4, num_epochs=1, options=options)  # fmt: skip


def test_the_training_program_checks_its_graph_and_options(tmp_path: Path, fields: str, swings: str) -> None:
    from modelwright_sciml.pinn import network

    good = network("g", 2, 8, 2)
    assert run_program(_program(fields, tmp_path / "ok", good, points=256))["program"] == "physics_informed"
    straight = json.loads(json.dumps(good).replace("core.act.Tanh@1", "core.act.ReLU@1"))
    for package, options, message in [
        (straight, {}, "zero everywhere: use smooth"),
        (network("g", 3, 8, 2), {}, r"from \[B, 2\]"),
        (good, {"unknown": "beta:1"}, "no coefficient 'beta'"),
        (good, {"unknown": "nu:0"}, "first guess"),
        (good, {"conditions": "loose"}, "exact or learned"),
    ]:
        with pytest.raises(ProgramError, match=message):
            run_program(_program(fields, tmp_path / "bad", package, **options))
    with pytest.raises(ProgramError, match="holds no equation"):
        run_program(_program(swings, tmp_path / "bad", good))
    assert "physics_informed" in PROGRAMS


def test_the_evaluation_step_takes_a_physics_model(tmp_path: Path, fields: str) -> None:
    from modelwright_sciml.pinn import network

    run_program(_program(fields, tmp_path / "m", network("g", 2, 8, 2), points=256))
    evaluator = evaluator_for(str(tmp_path / "m"))
    assert evaluator is not None and evaluator.id == "physics_model" and evaluator_for(fields) is None
    result = run_evaluator(evaluator, str(tmp_path / "m"), fields, lambda p, m: None, lambda p: True)
    assert "error_against_solver" in result["metrics"]


@pytest.mark.parametrize(("method", "limit"), [("fno", 0.15), ("deeponet", 0.4)])
def test_an_operator_learns_and_is_tested_on_new_starts(tmp_path: Path, fields: str, method: str, limit: float) -> None:
    settings = {
        "solutions_path": fields,
        "method": method,
        "epochs": 12,
        "batch_size": 8,
        "width": 16 if method == "fno" else 48,
        "modes": 6,
        "layers": 2,
    }
    learned = _run("learn_operator", tmp_path / "l", settings)
    report = _run(
        "evaluate_physics_model", tmp_path / "e", {"model_path": learned["artifacts"]["physics_model"], "cases": 3}
    )
    assert report["metrics"]["error_one_moment"] < limit and report["metrics"]["stable"], report["metrics"]
    assert ("error_finer_grid" in report["metrics"]) == (method == "fno")


@pytest.mark.parametrize("dims", [1, 2])
def test_an_fno_gives_the_same_field_on_a_finer_grid(dims: int) -> None:
    from modelwright_sciml.operators import SpectralLayer

    torch.manual_seed(0)
    layer = SpectralLayer(2, 3, dims)

    def wave(n: int) -> torch.Tensor:
        line = torch.arange(n) * 2 * torch.pi / n
        field = torch.sin(line) if dims == 1 else torch.sin(line)[:, None] * torch.cos(line)[None]
        return field.expand(1, 2, *([n] * dims)).contiguous()

    fine = layer(wave(32))[(..., *([slice(None, None, 2)] * dims))]
    torch.testing.assert_close(fine, layer(wave(16)), atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("method", ["hamiltonian", "neural_ode"])
def test_a_network_learns_to_swing(tmp_path: Path, swings: str, method: str) -> None:
    learned = _run(
        "learn_dynamics", tmp_path / "l", {"solutions_path": swings, "method": method, "steps": 250, "hidden": 32}
    )
    report = _run(
        "evaluate_physics_model", tmp_path / "e", {"model_path": learned["artifacts"]["physics_model"], "cases": 3}
    )
    assert report["metrics"]["error_one_moment"] < 0.05 and report["metrics"]["energy_error"] < 0.3, report["metrics"]


def test_sindy_finds_the_equation_of_a_damped_pendulum_in_noise(tmp_path: Path) -> None:
    data = _run("simulate_physics", tmp_path / "d", {"system": "pendulum", "cases": 20, "snapshots": 101, "noise": 0.02,
                                                     "coefficients": "damping=0.2"})["artifacts"]["solutions"]  # fmt: skip
    learned = _run("learn_dynamics", tmp_path / "l", {"solutions_path": data, "method": "sindy"})
    model = json.loads((Path(learned["artifacts"]["physics_model"]) / "physics.json").read_text())
    from modelwright_sciml.dynamics import terms

    kept = {(t, s): v for t, row in zip(terms(["angle", "p"], 2), model["found"], strict=True)
            for s, v in zip(["angle", "p"], row, strict=True) if v}  # fmt: skip
    assert kept == {("p", "angle"): pytest.approx(1, abs=0.02), ("p", "p"): pytest.approx(-0.2, abs=0.02),
                    ("sin(angle)", "p"): pytest.approx(-1, abs=0.02)}  # fmt: skip
    report = _run(
        "evaluate_physics_model", tmp_path / "e", {"model_path": learned["artifacts"]["physics_model"], "cases": 3}
    )
    assert report["metrics"]["error_longer"] < 0.05


def test_mistakes_are_named(tmp_path: Path, fields: str, swings: str) -> None:
    config = PLUGIN_STAGES.get("solve_equation").config
    for settings, message in [
        ({"problem": "custom", "equation": "u_t = u_xx", "domain": "x=0..1, t=0..1"}, "give u at the start"),
        ({"problem": "custom", "equation": "u_xx = __import__('os')", "domain": "x=0..1"}, "unknown function"),
        ({"problem": "custom", "domain": "z=0..1"}, "a range of x, y or t"),
        ({"problem": "pendulum"}, "the problem is custom or one of"),
        ({"unknown": "alpha"}, "as name=number"),
    ]:
        with pytest.raises(ValueError, match=message):
            config.model_validate(settings)
    for stage, settings, message in [
        ("solve_equation", {"unknown": "alpha=1"}, "connect a Simulate physics step"),
        ("learn_operator", {"solutions_path": swings}, "Learn the laws of motion"),
        ("learn_dynamics", {"solutions_path": fields}, "Learn a simulator"),
        ("learn_operator", {}, "no solutions"),
        ("learn_dynamics", {}, "no movement"),
        ("evaluate_physics_model", {}, "no model"),
        ("evaluate_physics_model", {"model_path": str(tmp_path)}, "holds no physics model"),
    ]:
        with pytest.raises(ValueError, match=message):
            _run(stage, tmp_path / "x", settings)
    damped = _run("simulate_physics", tmp_path / "d", {"system": "pendulum", "cases": 2, "coefficients": "damping=0.1"})
    with pytest.raises(ValueError, match="loses energy"):
        _run("learn_dynamics", tmp_path / "x", {"solutions_path": damped["artifacts"]["solutions"]})


@pytest.mark.parametrize(
    ("stage", "data", "settings"),
    [("solve_equation", None, {"steps": 50}), ("learn_operator", "fields", {}), ("learn_dynamics", "swings", {})],
)
def test_learning_stops(
    tmp_path: Path, request: pytest.FixtureRequest, stage: str, data: str | None, settings: dict[str, Any]
) -> None:
    path = {"solutions_path": request.getfixturevalue(data)} if data else {}
    with pytest.raises(TrainingStopped):
        _run(stage, tmp_path, {**settings, **path}, control=lambda: "stopped")


def test_a_prediction_that_blows_up_is_reported_not_raised(tmp_path: Path, swings: str) -> None:
    from modelwright_sciml import physics_model

    found = np.zeros((10, 2))
    found[1, 0] = found[2, 1] = 50.0  # both parts grow without end
    config = {"method": "sindy", "system": "pendulum", "coefficients": {"gravity": 1.0, "damping": 0.0}, "span": 0.1,
              "moments": 51, "state": ["angle", "p"], "degree": 2, "found": found.tolist(), "equations": []}  # fmt: skip
    physics_model.save(tmp_path / "m", config, {})
    report = _run("evaluate_physics_model", tmp_path / "e", {"model_path": str(tmp_path / "m"), "cases": 2})
    assert report["metrics"]["stable"] is False
    json.dumps(report["metrics"], allow_nan=False)
