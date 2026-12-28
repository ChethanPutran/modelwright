"""The ``modelwright-rl`` plugin's conservative Q-learning: from random episodes alone it finds the way that behaviour
cloning of the same episodes cannot."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from first_party_plugins import registered

from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.pipeline.engine.plugin_stages import PLUGIN_STAGES, StageContext

BEST_GRID_RETURN = 1.0 - 0.01 * 9


@pytest.fixture(autouse=True)
def plugin() -> Iterator[Any]:
    with registered("modelwright-rl") as module:
        yield module


def _run(stage_id: str, out: Path, settings: dict[str, Any]) -> dict[str, Any]:
    stage = PLUGIN_STAGES.get(stage_id)
    result: dict[str, Any] = stage.run(stage.config.model_validate(settings), StageContext(out, RunHooks(), "default"))
    return result


@pytest.fixture
def random_episodes(tmp_path: Path) -> str:
    recorded = _run("record_episodes", tmp_path / "record", {"environment": "gridworld", "policy": "random",
                                                              "episodes": 100, "max_steps": 100, "replay": False})  # fmt: skip
    assert recorded["metrics"]["mean_return"] < 0, "random walking is a poor teacher"
    return str(recorded["artifacts"]["episodes"])


def _success(tmp_path: Path, name: str, learned: dict[str, Any]) -> dict[str, Any]:
    report = _run("evaluate_policy", tmp_path / name, {"policy_path": learned["artifacts"]["policy"],
                                                       "variations": "0", "episodes": 5, "replay": False})  # fmt: skip
    return report["metrics"]


def test_cql_learns_the_best_way_from_random_episodes(tmp_path: Path, random_episodes: str) -> None:
    learned = _run("learn_from_episodes", tmp_path / "cql", {"episodes_path": random_episodes, "method": "cql",
                                                              "only_finished": False, "epochs": 30})  # fmt: skip
    assert learned["metrics"]["episodes_used"] == 100
    metrics = _success(tmp_path, "eval_cql", learned)
    assert metrics["success_rate"] == 1.0 and metrics["mean_return"] == pytest.approx(BEST_GRID_RETURN)
    cloned = _run("learn_from_episodes", tmp_path / "bc", {"episodes_path": random_episodes, "epochs": 30})
    assert _success(tmp_path, "eval_bc", cloned)["mean_return"] < metrics["mean_return"]


def test_transitions_leave_out_steps_cut_by_the_limit() -> None:
    from modelwright_rl.offline import transitions

    def row(episode: int, t: int, terminated: bool = False) -> dict[str, Any]:
        return {"episode": episode, "t": t, "observation": [float(t)], "action": 0, "reward": -0.01,
                "terminated": terminated, "truncated": False}  # fmt: skip

    data = transitions([row(0, 0), row(0, 1), row(1, 0), row(1, 1, terminated=True)])
    assert data["observation"][:, 0].tolist() == [0.0, 0.0, 1.0]  # episode 0's last step was cut: left out
    assert data["next_observation"][:, 0].tolist() == [1.0, 1.0, 1.0]
    assert data["done"].tolist() == [0.0, 0.0, 1.0]


def test_cql_refuses_continuous_actions(tmp_path: Path) -> None:
    recorded = _run("record_episodes", tmp_path / "record", {"environment": "rover", "policy": "random",
                                                              "episodes": 2, "max_steps": 20, "replay": False})  # fmt: skip
    with pytest.raises(ValueError, match="CQL here is for discrete actions"):
        _run("learn_from_episodes", tmp_path / "cql", {"episodes_path": recorded["artifacts"]["episodes"],
                                                        "method": "cql", "only_finished": False})  # fmt: skip
