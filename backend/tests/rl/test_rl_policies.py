"""The ``modelwright-rl`` plugin, second part: DQN and PPO train policies that are Model Studio graphs, and the
"Evaluate policy" stage measures them over unseen seeds and variations."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from first_party_plugins import registered

from backend.core.engines.ml.runtime.hooks import RunHooks, TrainingStopped
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.pipeline.engine.plugin_stages import PLUGIN_STAGES, StageContext
from backend.core.pipeline.engine.viewers import check_views

BEST_GRID_RETURN = 1.0 - 0.01 * 9  # 10 moves on the open 6 x 6 grid


@pytest.fixture(autouse=True)
def plugin() -> Iterator[Any]:
    with registered("modelwright-rl") as module:
        yield module


def _run(stage_id: str, out: Path, settings: dict[str, Any], control: Any = lambda: None) -> dict[str, Any]:
    stage = PLUGIN_STAGES.get(stage_id)
    hooks = RunHooks(control=control)
    result: dict[str, Any] = stage.run(stage.config.model_validate(settings), StageContext(out, hooks, "default"))
    return result


@pytest.mark.parametrize(("algorithm", "steps"), [("dqn", 5000), ("ppo", 8000)])  # solve it for seeds 0 to 4
def test_dqn_and_ppo_learn_the_gridworld(tmp_path: Path, algorithm: str, steps: int) -> None:
    from modelwright_rl.policy import Policy

    trained = _run("train_policy", tmp_path / "train", {"environment": "gridworld", "algorithm": algorithm,
                                                         "steps": steps})  # fmt: skip
    assert trained["metrics"]["success_rate_last_20"] == 1.0
    assert trained["metrics"]["mean_return_last_20"] > BEST_GRID_RETURN - 0.1
    folder = Path(trained["artifacts"]["policy"])
    ModelPackage.model_validate_json((folder / "graph.json").read_text())  # opens in Model Studio
    spec = json.loads((folder / "spec.json").read_text())
    assert spec["kind"] == "policy" and spec["algorithm"] == algorithm and spec["observation_size"] == 4
    assert Policy(folder).act([0.0, 0.0, 1.0, 1.0]) in (1, 2)  # right or down, toward the goal corner
    [chart] = check_views(trained["views"], tmp_path / "train")
    assert chart["viewer"] == "chart" and len(chart["series"]) == 2

    report = _run("evaluate_policy", tmp_path / "eval", {"policy_path": str(folder), "variations": "0, 1",
                                                          "episodes": 5})  # fmt: skip
    written = json.loads(Path(report["artifacts"]["report"]).read_text())
    results = written["results"]
    assert written["task"] == "policy" and [s["metrics"]["success_rate"] for s in written["slices"]] == [
        r["success_rate"] for r in results
    ]
    assert [r["variation"] for r in results] == [0.0, 1.0]
    assert results[0]["success_rate"] == 1.0 and results[0]["mean_return"] == pytest.approx(BEST_GRID_RETURN)
    assert results[1]["mean_return"] < results[0]["mean_return"], "walls and slipping it never saw cost it"
    views = check_views(report["views"], tmp_path / "eval")
    assert [v["viewer"] for v in views] == ["chart", "table", "episode"]


def test_ppo_drives_the_rover_with_continuous_actions(tmp_path: Path) -> None:
    from modelwright_rl.policy import Policy

    trained = _run("train_policy", tmp_path, {"environment": "rover", "algorithm": "ppo", "steps": 600,
                                              "hidden": 16, "layers": 1})  # fmt: skip
    acting = Policy(Path(trained["artifacts"]["policy"]))
    assert acting.actions.kind == "continuous" and len(acting.spec["log_std"]) == 2
    action = acting.act([0.2, 0.2, 1.0, 0.0, 0.6, 0.6])
    assert len(action) == 2 and all(-1.0 <= a <= 1.0 for a in action)


def test_dqn_refuses_continuous_actions_and_settings_are_checked(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="DQN needs discrete actions"):
        _run("train_policy", tmp_path, {"environment": "rover", "algorithm": "dqn", "steps": 100})
    evaluate = PLUGIN_STAGES.get("evaluate_policy").config
    assert evaluate.model_validate({"variations": " 0,0.25 , 1"}).variation_list() == [0.0, 0.25, 1.0]
    for bad in ("", "0, 2", "a, b", ", ".join(["0.1"] * 11)):
        with pytest.raises(ValueError):
            evaluate.model_validate({"variations": bad})
    with pytest.raises(ValueError, match="connect a Train policy step"):
        _run("evaluate_policy", tmp_path, {})


def test_training_stops_when_asked(tmp_path: Path) -> None:
    with pytest.raises(TrainingStopped):
        _run("train_policy", tmp_path, {"environment": "gridworld", "algorithm": "ppo", "steps": 1000},
             control=lambda: "stopped")  # fmt: skip


def test_the_evaluation_reads_its_policy_from_the_training_step_before_it(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from backend.core.pipeline.engine.artifact_resolver import resolve_job_inputs
    from backend.core.pipeline.engine.job_builder import build_job
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    entry = next(s for s in stage_catalog() if s["id"] == "evaluate_policy")
    assert entry["requires"] == ["policy"]
    assert next(s for s in stage_catalog() if s["id"] == "train_policy")["produces"][0]["kind"] == "policy"
    trained = {"produced": ["policy"], "policy": str(tmp_path / "policy")}
    pipeline = SimpleNamespace(
        nodes={"train": SimpleNamespace(name="train", type="plugin_stage", metadata={"output": trained}),
               "eval": SimpleNamespace(name="eval", type="plugin_stage", metadata={})},
        get_dependencies=lambda n: ["train"] if n == "eval" else [],
    )  # fmt: skip
    job = build_job("evaluate_policy", {"episodes": 3})
    resolve_job_inputs(job, pipeline, "eval")  # type: ignore[arg-type]
    assert job.config.settings["policy_path"] == str(tmp_path / "policy")
