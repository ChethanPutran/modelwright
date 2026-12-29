"""The ``modelwright-robotics`` plugin, second part: imitation learning (behaviour cloning, ACT, Diffusion Policy,
flow matching) from demonstrations, and evaluation of the policies in simulation under seen and new conditions."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from first_party_plugins import registered

from backend.core.engines.ml.runtime.hooks import RunHooks, TrainingStopped
from backend.core.pipeline.engine.plugin_stages import PLUGIN_STAGES, StageContext
from backend.core.pipeline.engine.viewers import check_views

METHODS = ["bc", "act", "diffusion", "flow", "vla"]


@pytest.fixture(autouse=True)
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
def demonstrations(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    with registered("modelwright-robotics"):
        out = tmp_path_factory.mktemp("demos")
        yield _run("record_demonstrations", out, {"episodes": 60, "image_size": 16, "replay": False})["artifacts"][
            "demonstrations"
        ]


@pytest.mark.parametrize("method", METHODS)
def test_each_method_fits_a_batch_of_its_chunks(method: str) -> None:
    from modelwright_robotics.networks import MAX_WORDS, VOCABULARY, Policy

    torch.manual_seed(0)
    net = Policy(method, 4, 2, 2, 1 if method == "bc" else 4, image_size=16)
    state, images = torch.randn(16, 4), [torch.rand(16, 3, 16, 16) for _ in range(2)]
    words = torch.randint(0, VOCABULARY, (16, MAX_WORDS)).float() if method == "vla" else torch.zeros(16, 64)
    target = torch.randn(16, 1 if method == "bc" else 4, 2)
    mask = torch.ones(target.shape[:2])
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-3)
    losses = []
    for _ in range(60):
        loss = net.loss(state, images, words, target, mask)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    # diffusion and flow draw noise and times at random, so part of their loss cannot go away
    assert sum(losses[-5:]) < (0.5 if method in {"bc", "act", "vla"} else 0.65) * sum(losses[:5]), losses[::10]
    assert net.act(state[:2], [i[:2] for i in images], words[:2]).shape == (2, target.shape[1], 2)


@pytest.mark.parametrize("method", METHODS)
def test_every_method_learns_and_is_evaluated_through_the_stages(
    tmp_path: Path, demonstrations: str, method: str
) -> None:
    from modelwright_robotics.robot_policy import RobotPolicy

    learned = _run("learn_from_demonstrations", tmp_path / "learn", {"demonstrations_path": demonstrations,
                                                                      "method": method, "epochs": 1})  # fmt: skip
    folder = Path(learned["artifacts"]["robot_policy"])
    config = json.loads((folder / "config.json").read_text())
    assert config["kind"] == "robot_policy" and config["cameras"] == ["top", "wrist"] and config["image_size"] == 16
    assert config["chunk"] == (1 if method == "bc" else 8) and (folder / "weights.safetensors").is_file()
    RobotPolicy(folder)  # loads
    report = _run("evaluate_robot_policy", tmp_path / "eval", {"policy_path": str(folder), "episodes": 1,
                                                               "conditions": "seen, phrasings"})  # fmt: skip
    written = json.loads(Path(report["artifacts"]["report"]).read_text())
    rows = written["results"]
    assert written["task"] == "policy" and [s["metrics"]["success_rate"] for s in written["slices"]] == [
        r["success_rate"] for r in rows
    ]
    assert [r["condition"] for r in rows] == ["seen", "phrasings"]
    views = check_views(report["views"], tmp_path / "eval")
    assert [v["viewer"] for v in views] == ["chart", "table", "episode"]


def test_the_vla_reads_the_words_in_order_and_a_pretrained_vla_is_coming_soon() -> None:
    from modelwright_robotics.networks import MAX_WORDS, instruction_input

    first, second = "push the red block to the green circle", "push the green block to the red circle"
    assert instruction_input(first, "bc") == instruction_input(second, "bc")  # a bag of words cannot tell them apart
    assert instruction_input(first, "vla") != instruction_input(second, "vla")
    assert len(instruction_input("a " * 40, "vla")) == MAX_WORDS
    method = next(f for f in PLUGIN_STAGES.get("learn_from_demonstrations").fields if f["key"] == "method")
    assert {o["value"]: o.get("disabled", False) for o in method["options"]} == {
        "bc": False,
        "act": False,
        "diffusion": False,
        "flow": False,
        "vla": False,
        "smolvla": True,
    }
    with pytest.raises(ValueError):
        PLUGIN_STAGES.get("learn_from_demonstrations").config.model_validate({"method": "smolvla"})


def test_behaviour_cloning_of_noisy_demonstrations_pushes_the_block(tmp_path: Path, demonstrations: str) -> None:
    learned = _run("learn_from_demonstrations", tmp_path / "learn", {"demonstrations_path": demonstrations,
                                                                      "observation": "state", "epochs": 40})  # fmt: skip
    report = _run("evaluate_robot_policy", tmp_path / "eval", {"policy_path": learned["artifacts"]["robot_policy"],
                                                               "conditions": "seen", "episodes": 10,
                                                               "replay": False})  # fmt: skip
    assert report["metrics"]["success_seen"] >= 0.5, report["summary"]


def test_settings_are_checked_and_training_stops(tmp_path: Path, demonstrations: str) -> None:
    evaluate = PLUGIN_STAGES.get("evaluate_robot_policy").config
    assert evaluate.model_validate({"conditions": "seen,lighting, seen"}).names() == ["seen", "lighting"]
    with pytest.raises(ValueError, match="comma-separated choice"):
        evaluate.model_validate({"conditions": "seen, gravity"})
    with pytest.raises(ValueError, match="connect a Record demonstrations"):
        _run("learn_from_demonstrations", tmp_path / "none", {})
    with pytest.raises(TrainingStopped):
        _run("learn_from_demonstrations", tmp_path / "stop", {"demonstrations_path": demonstrations, "epochs": 3},
             control=lambda: "stopped")  # fmt: skip


def test_a_policy_from_a_real_robot_s_data_is_not_evaluated_in_a_simulation_it_has_not(tmp_path: Path) -> None:
    from modelwright_robotics import robot_policy
    from modelwright_robotics.robot_policy import PolicyConfig

    config = PolicyConfig("bc", 1, 1, "state", [], 16, [0], [0.0], [1.0], [0.0], [1.0], None, None, "lerobot:koch_demo")
    robot_policy.save(tmp_path / "p", config, robot_policy.build(config, 1))
    with pytest.raises(ValueError, match="not from a simulated robot"):
        _run("evaluate_robot_policy", tmp_path / "e", {"policy_path": str(tmp_path / "p")})
