"""The "Learn world model" stage of ``modelwright-robotics``: it learns what actions lead to, and plans with it."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from first_party_plugins import registered

from backend.core.engines.datasets import demonstrations as demos
from backend.core.engines.ml.runtime.hooks import RunHooks, TrainingStopped
from backend.core.pipeline.engine.plugin_stages import PLUGIN_STAGES, StageContext
from backend.core.pipeline.engine.viewers import check_views


@pytest.fixture(scope="module", autouse=True)
def plugin() -> Iterator[Any]:
    with registered("modelwright-robotics") as module:
        yield module


def _run(stage_id: str, out: Path, settings: dict[str, Any], control: Any = lambda: None) -> dict[str, Any]:
    stage = PLUGIN_STAGES.get(stage_id)
    result: dict[str, Any] = stage.run(
        stage.config.model_validate(settings), StageContext(out, RunHooks(control=control), "default")
    )
    return result


@pytest.fixture(scope="module")
def recorded(plugin: Any, tmp_path_factory: pytest.TempPathFactory) -> str:
    settings = {"episodes": 20, "image_size": 16, "replay": False, "action_noise": 0.8}
    out = tmp_path_factory.mktemp("demos")
    return str(_run("record_demonstrations", out, settings)["artifacts"]["demonstrations"])


def test_noisy_demonstrations_keep_what_the_robot_did(plugin: Any, recorded: str, tmp_path: Path) -> None:
    """Replaying what was carried out leads to the states recorded; replaying what was shown does not."""
    from modelwright_robotics.envs.pusher import SPEC

    folder = Path(recorded)
    entry = demos.read_meta(folder).episodes[0]
    data = demos.read_episode(folder, entry)
    for name, same in (("carried_out", True), ("action", False)):
        env = SPEC.make(None)
        env.reset(seed=0)
        states = [env.step(a)[0] for a in data[name][:20]]
        assert np.allclose(states, data["state"][1:21], atol=1e-4) is same
    quiet = _run("record_demonstrations", tmp_path, {"episodes": 1, "image_size": 16, "action_noise": 0})
    folder = Path(quiet["artifacts"]["demonstrations"])
    assert "carried_out" not in demos.read_episode(folder, demos.read_meta(folder).episodes[0])


def test_windows_stop_at_the_end_of_an_episode(recorded: str) -> None:
    from modelwright_robotics.imagine import Windows
    from modelwright_robotics.imitate import prepare
    from modelwright_robotics.networks import instruction_vector

    windows = Windows(Path(recorded), prepare(recorded, "world_model", "all", 4, 1, instruction_vector))
    last = int(windows.ends[0]) - 1
    batch = windows.batch(torch.tensor([0, last - 1, last]), 3, torch.Generator().manual_seed(0))
    assert batch["mask"].tolist() == [[1, 1, 1], [1, 0, 0], [0, 0, 0]]
    assert batch["rewarded"].tolist() == [[1, 1, 1], [1, 1, 0], [1, 0, 0]]  # the last action has a reward
    assert torch.equal(batch["next_states"][0], windows.prepared.state[1:4])
    assert batch["drawn"].shape == (3, 2, 3, 32, 32)


def test_the_search_finds_what_pays_and_keeps_to_the_habit_when_nothing_does() -> None:
    from modelwright_robotics.world_model import REACH, WorldModel

    torch.manual_seed(0)
    net = WorldModel(2, 1, 0, 16)
    state, words, limit = torch.zeros(1, 2), torch.zeros(1, 64), torch.tensor([5.0])

    def paying(worth: float) -> torch.Tensor:
        def step(latent: Any, now: Any, action: Any, told: Any) -> Any:
            return latent, now, worth * action

        net.step = step  # type: ignore[method-assign]
        return net.plan(state, [], words, 4, -limit, limit, torch.Generator().manual_seed(0))

    told = net.told(words)
    habit = net.act_by_habit(net.look(state, [], told), told).item()
    net.usual.fill_(0.5)
    net.doubt.fill_(0.3)
    assert paying(0.0).sub(habit).abs().max() < 0.15
    assert paying(5.0).mean() > habit + 0.5 and paying(5.0).max() <= habit + REACH * 0.5 + 1e-5
    assert paying(-5.0).mean() < habit - 0.5


@pytest.mark.parametrize("observation", ["all", "state"])
def test_it_predicts_better_than_no_change_and_plans_in_simulation(
    tmp_path: Path, recorded: str, observation: str
) -> None:
    settings = {"demonstrations_path": recorded, "observation": observation, "epochs": 3, "imagined": 8, "horizon": 4}
    learned = _run("learn_world_model", tmp_path / "learn", settings)
    assert learned["metrics"]["prediction_error"] < learned["metrics"]["no_change_error"]
    views = check_views(learned["views"], tmp_path / "learn")
    assert [v["viewer"] for v in views] == ["chart", "chart"] + ["episode"] * (observation == "all")
    folder = Path(learned["artifacts"]["robot_policy"])
    config = json.loads((folder / "config.json").read_text())
    assert (config["method"], config["chunk"], config["execute"]) == ("world_model", 4, 2)
    report = _run("evaluate_robot_policy", tmp_path / "eval", {"policy_path": str(folder), "episodes": 1,
                                                               "conditions": "seen", "replay": False})  # fmt: skip
    assert "success_seen" in report["metrics"]


def test_one_demonstration_no_rewards_and_a_stop(tmp_path: Path, recorded: str) -> None:
    with pytest.raises(TrainingStopped):
        _run("learn_world_model", tmp_path / "stop", {"demonstrations_path": recorded}, control=lambda: "stopped")
    source = Path(recorded)
    meta = demos.read_meta(source)
    for count in (1, 3):  # as imported from a dataset that has no rewards
        writer = demos.DemoWriter(tmp_path / f"d{count}", demos.DemoMeta("arm", "lerobot:arm", 10.0, {},
                                                                           meta.state_names, meta.action))  # fmt: skip
        for entry in meta.episodes[:count]:
            data = demos.read_episode(source, entry)
            writer.add(entry.instruction, data["state"], data["action"], {})
        writer.close()
    settings = {"observation": "state", "epochs": 1, "imagined": 4}
    with pytest.raises(ValueError, match="at least two demonstrations"):
        _run("learn_world_model", tmp_path / "one", {**settings, "demonstrations_path": str(tmp_path / "d1")})
    learned = _run("learn_world_model", tmp_path / "three", {**settings, "demonstrations_path": str(tmp_path / "d3")})
    assert "have no rewards" in learned["summary"]
