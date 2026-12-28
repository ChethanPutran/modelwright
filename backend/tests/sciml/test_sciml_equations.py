"""The ``modelwright-sciml`` plugin, first part: equations typed by a user, the solvers and the simulated data."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from first_party_plugins import registered

from backend.core.engines.ml.runtime.hooks import RunHooks, TrainingStopped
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
    return result


@pytest.mark.parametrize(
    "text",
    [
        "__import__('os').system('ls')",
        "x.__class__",
        "[x for x in (1, 2)]",
        "lambda: 1",
        "x if x else 1",
        "open('a')",
        "sin(x, x)",
        "sin(x=1)",
        "'text'",
        "True",
        "1j",
        "x[0]",
        "y",
        "x**x",
        "x**99",
        "9**9**9",
        "(" * 300 + "x" + ")" * 300,
        "x +",
        "",
        "x" * 2000,
        "1e999",
        "x; x",
    ],
)
def test_only_arithmetic_on_known_names_is_read(text: str) -> None:
    from modelwright_sciml.expressions import EquationError, parse

    with pytest.raises(EquationError):
        parse(text, ["x"])


def test_an_expression_has_the_value_of_its_arithmetic() -> None:
    from modelwright_sciml.expressions import EquationError, parse

    x = np.linspace(0.1, 1, 5)
    expression = parse("-2*sin(pi*x)^2 + exp(-x)/3 - sqrt(4)", ["x"])
    np.testing.assert_allclose(expression.evaluate({"x": x}, np), -2 * np.sin(np.pi * x) ** 2 + np.exp(-x) / 3 - 2)
    with pytest.raises(EquationError, match="no finite value"):
        parse("1/0", []).evaluate({}, np)


def test_an_equation_names_its_derivatives() -> None:
    from modelwright_sciml.expressions import EquationError, parse_equation

    left, used = parse_equation("u_t + u*u_x = nu*u_yx", "u", ["x", "y", "t"], ["nu"])
    assert used == {"t", "x", "xy"}
    assert left.evaluate({"u_t": 1.0, "u": 2.0, "u_x": 3.0, "nu": 0.5, "u_yx": 4.0}, np) == pytest.approx(5.0)
    for bad, message in [("u = 1", "no derivative"), ("u_t = 1 = 2", "one equation"), ("u_xxxxx = 0", "order above"),
                         ("u_t = beta", "unknown name 'beta'"), ("u_t =", "both sides")]:  # fmt: skip
        with pytest.raises(EquationError, match=message):
            parse_equation(bad, "u", ["x", "t"], [])


def test_the_solvers_agree_with_exact_solutions() -> None:
    from modelwright_sciml.systems import SYSTEMS, solve_from_text

    t, x = np.linspace(0, 1, 5), np.linspace(0, 1, 33)
    rod = solve_from_text(SYSTEMS["heat_rod"], {"alpha": 0.1}, ["sin(pi*x)"], 33, t)[0, :, 0]
    np.testing.assert_allclose(rod, np.exp(-(np.pi**2) * 0.1 * t)[:, None] * np.sin(np.pi * x), atol=1e-3)
    plate = solve_from_text(SYSTEMS["heat_plate"], {"alpha": 0.05}, ["sin(pi*x)*sin(pi*y)"], 17, t)[0, :, 0, 8, 8]
    np.testing.assert_allclose(plate, np.exp(-2 * np.pi**2 * 0.05 * t), atol=1e-3)
    wave = solve_from_text(SYSTEMS["wave"], {"c": 1.0}, ["sin(pi*x)"], 33, t)[0, :, 0]
    np.testing.assert_allclose(wave, np.cos(np.pi * t)[:, None] * np.sin(np.pi * x), atol=1e-3)


@pytest.mark.parametrize("name", ["pendulum", "double_pendulum"])
def test_an_undamped_pendulum_keeps_its_energy(name: str) -> None:
    from modelwright_sciml.systems import SYSTEMS, energy, random_pendulums, solve_pendulum

    system = SYSTEMS[name]
    moved = solve_pendulum(
        system, system.coefficients, random_pendulums(system, 4, np.random.default_rng(0)), np.linspace(0, 10, 21)
    )
    kept = energy(system, system.coefficients, moved)
    np.testing.assert_allclose(kept, np.repeat(kept[:, :1], 21, axis=1), atol=1e-5)
    assert np.abs(moved[:, -1] - moved[:, 0]).max() > 0.1


@pytest.mark.parametrize("name", ["heat_plate", "heat_rod", "wave", "burgers"])
def test_advancing_a_state_agrees_with_solving_through(name: str) -> None:
    from modelwright_sciml.systems import SYSTEMS, advance, solve_from_text

    system = SYSTEMS[name]
    solved = solve_from_text(system, system.coefficients, [system.start], 33, np.linspace(0, 0.5, 6))
    after = advance(system, system.coefficients, solved[:, 2], 0.1)
    assert np.linalg.norm(after - solved[:, 3]) < 0.01 * np.linalg.norm(solved[:, 3])


@pytest.mark.parametrize("name", ["heat_plate", "heat_rod", "wave", "burgers", "pendulum", "double_pendulum"])
def test_every_system_is_simulated_with_views(tmp_path: Path, name: str) -> None:
    from modelwright_sciml import problem, solutions

    settings = {"system": name, "cases": 3, "resolution": 17, "snapshots": 5, "noise": 0.1}
    result = _run("simulate_physics", tmp_path, settings)
    check_views(result["views"], tmp_path)
    folder = Path(result["artifacts"]["solutions"])
    meta, clean, noisy = solutions.read(folder)
    assert clean.shape[:2] == (3, 5) and np.isfinite(clean).all() and not np.allclose(clean, noisy)
    assert np.allclose(_read_again(tmp_path / "again", settings), noisy)  # the same seed gives the same data
    if meta.spec.kind == "field":
        assert problem.read(folder).equation == meta.spec.laws[0]
        assert np.abs(clean[..., 0]).max() == 0  # zero at an edge
    else:
        with pytest.raises(ValueError, match="holds no equation"):
            problem.read(folder)


def _read_again(out: Path, settings: dict[str, Any]) -> np.ndarray:
    from modelwright_sciml import solutions

    return solutions.read(Path(_run("simulate_physics", out, settings)["artifacts"]["solutions"]))[2]


def test_simulation_settings_are_checked_and_it_stops(tmp_path: Path) -> None:
    config = PLUGIN_STAGES.get("simulate_physics").config
    with pytest.raises(ValueError, match="the systems are"):
        config.model_validate({"system": "weather"})
    with pytest.raises(ValueError, match="no coefficient 'beta'"):
        _run("simulate_physics", tmp_path, {"coefficients": "beta=1"})
    with pytest.raises(ValueError, match="as name=number"):
        _run("simulate_physics", tmp_path, {"coefficients": "alpha"})
    with pytest.raises(TrainingStopped):
        _run("simulate_physics", tmp_path, {"system": "pendulum"}, control=lambda: "stopped")
