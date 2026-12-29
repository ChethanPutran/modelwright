"""The ``modelwright-rl`` plugin, first part: its environments follow the reset/step protocol and vary as asked, and
the "Record episodes" stage saves episodes as a dataset with views the core can show."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from first_party_plugins import registered

from backend.core.engines.ml.environments import ENVIRONMENTS, environment_options, make_environment, rollout
from backend.core.engines.ml.runtime.hooks import RunHooks, TrainingStopped
from backend.core.pipeline.engine.plugin_stages import PLUGIN_STAGES, StageContext
from backend.core.pipeline.engine.viewers import check_views


@pytest.fixture(autouse=True)
def plugin() -> Iterator[Any]:
    with registered("modelwright-rl") as module:
        yield module


def _scripted(env_id: str, options: dict[str, Any] | None = None, seed: int = 0, steps: int = 300) -> Any:
    env: Any = make_environment(env_id, options)
    observation, _ = env.reset(seed=seed)
    total, done = 0.0, False
    for _ in range(steps):
        observation, reward, done, truncated, _ = env.step(env.scripted_action(observation))
        total += reward
        if done or truncated:
            break
    return env, total, done


def test_the_environments_are_listed_and_gymnasium_waits_for_its_package() -> None:
    listed = {o["value"]: o for o in environment_options()}
    assert {"gridworld", "rover", "gymnasium"} <= set(listed)
    assert listed["gymnasium"]["disabled"] is (ENVIRONMENTS.get("gymnasium").available is False)
    assert not listed["gridworld"]["disabled"] and not listed["rover"]["disabled"]


def test_the_scripted_policies_reach_their_goal_and_random_ones_mostly_do_not() -> None:
    env, total, done = _scripted("gridworld", {"size": 6})
    assert done and round(total, 2) == round(1.0 - 0.01 * 9, 2)  # 10 moves on an open 6 x 6 grid
    assert env.render().shape == (72, 72, 3)
    env, total, done = _scripted("rover")
    assert done and total > 1.0 and env.render().shape == (96, 96, 3)
    rng = np.random.default_rng(0)
    random_grid: Any = make_environment("gridworld", {"size": 10})
    wandering = rollout(random_grid, lambda o: random_grid.sample_action(rng), max_steps=20, seed=0)
    assert not wandering.finished and wandering.steps == 20


def test_variation_changes_the_world_between_seeds_and_zero_keeps_it_the_same() -> None:
    plain: Any = make_environment("gridworld", {"variation": 0.0})
    varied: Any = make_environment("gridworld", {"variation": 1.0, "size": 10})
    layouts = set()
    for seed in range(4):
        plain.reset(seed=seed)
        assert not plain.walls.any()
        varied.reset(seed=seed)
        layouts.add(varied.walls.tobytes())
        assert varied.shortest_path((0, 0)) is not None, "walls never block the way to the goal"
    assert len(layouts) > 1
    rover: Any = make_environment("rover", {"variation": 1.0})
    starts = {tuple(rover.reset(seed=s)[0][:2]) for s in range(3)}
    assert len(starts) == 3 and rover.wind.any()
    with pytest.raises(ValueError, match="variation"):
        make_environment("rover", {"variation": 2})
    with pytest.raises(ValueError, match="actions are 0-3"):
        plain.step(7)


def _run(tmp_path: Path, settings: dict[str, Any], control: Any = lambda: None) -> tuple[dict[str, Any], list]:
    stage = PLUGIN_STAGES.get("record_episodes")
    reports: list[tuple[Any, str]] = []
    hooks = RunHooks(report=lambda p, m, x: reports.append((p, m)), control=control)
    result = stage.run(stage.config.model_validate(settings), StageContext(tmp_path, hooks, "default"))
    return result, reports


def test_record_episodes_saves_a_dataset_and_views(tmp_path: Path) -> None:
    from backend.core.engines.datasets.episode_steps import read_meta, read_steps

    result, reports = _run(tmp_path, {"environment": "gridworld", "episodes": 3, "variation": 0.5})
    folder = Path(result["artifacts"]["episodes"])
    meta = read_meta(folder)
    assert meta.environment == "gridworld" and meta.options == {"variation": 0.5} and len(meta.episodes) == 3
    assert meta.actions["kind"] == "discrete" and meta.observation_shape == [4]
    steps = list(read_steps(folder))
    assert len(steps) == sum(e.length for e in meta.episodes)
    assert steps[0]["t"] == 0 and len(steps[0]["observation"]) == 4 and steps[-1]["terminated"]
    assert result["metrics"]["success_rate"] == 1.0 and len(reports) == 3
    views = check_views(result["views"], tmp_path)  # what the stage handler does with them
    assert [v["viewer"] for v in views] == ["chart", "table", "episode"]
    replay = views[2]["steps"]
    assert len(replay) == meta.episodes[0].length + 1 and replay[-1]["action"] == "end"
    assert (tmp_path / replay[0]["frame"]).is_file()


def test_record_episodes_with_random_continuous_actions_and_no_replay(tmp_path: Path) -> None:
    result, _ = _run(tmp_path, {"environment": "rover", "policy": "random", "episodes": 2, "max_steps": 15,
                                "replay": False})  # fmt: skip
    from backend.core.engines.datasets.episode_steps import read_steps

    steps = list(read_steps(Path(result["artifacts"]["episodes"])))
    assert len(steps) == 30 and all(len(s["action"]) == 2 for s in steps)
    assert [v["viewer"] for v in result["views"]] == ["chart", "table"]


def test_record_episodes_stops_when_asked_and_keeps_what_it_wrote(tmp_path: Path) -> None:
    from backend.core.engines.datasets.episode_steps import read_meta

    calls = iter([None, None, "stopped"])
    with pytest.raises(TrainingStopped):
        _run(tmp_path, {"environment": "gridworld", "episodes": 5}, control=lambda: next(calls, "stopped"))
    assert len(read_meta(tmp_path / "episodes").episodes) == 2


def test_the_stage_runs_through_the_platform_handler(tmp_path: Path) -> None:
    from backend.common.job_models import PluginStageJob
    from backend.core.features.stages import build_node_handlers
    from backend.core.pipeline.engine.handlers.registry import JOB_TYPE_TO_NODE_TYPE
    from backend.core.pipeline.engine.job_builder import build_job

    job = build_job("record_episodes", {"environment": "rover", "episodes": 1, "max_steps": 5})
    assert isinstance(job, PluginStageJob)
    job.metadata["project_id"] = "default"
    result = asyncio.run(build_node_handlers()[JOB_TYPE_TO_NODE_TYPE["plugin_stage"]].execute(job))
    assert result["produced"] == ["episodes"] and Path(result["episodes"]).is_dir()
    assert [v["viewer"] for v in result["views"]] == ["chart", "table", "episode"]
