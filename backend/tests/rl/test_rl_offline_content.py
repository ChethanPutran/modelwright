"""The ``modelwright-rl`` plugin, third part: SAC, behaviour cloning from recorded episodes, and the ready pipelines
and samples in the template gallery's "Agents" group."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from first_party_plugins import registered

from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.features.samples.library import SAMPLES
from backend.core.pipeline.engine.plugin_stages import PLUGIN_STAGES, StageContext
from backend.core.pipeline.engine.templates import MODALITY_LABELS, TEMPLATES, check_templates, instantiate


@pytest.fixture(autouse=True)
def plugin() -> Iterator[Any]:
    with registered("modelwright-rl") as module:
        yield module


def _run(stage_id: str, out: Path, settings: dict[str, Any]) -> dict[str, Any]:
    stage = PLUGIN_STAGES.get(stage_id)
    result: dict[str, Any] = stage.run(stage.config.model_validate(settings), StageContext(out, RunHooks(), "default"))
    return result


def test_sac_trains_a_squashed_policy_for_the_rover(tmp_path: Path) -> None:
    from modelwright_rl.policy import Policy

    trained = _run("train_policy", tmp_path, {"environment": "rover", "algorithm": "sac", "steps": 700,
                                              "hidden": 16, "layers": 1})  # fmt: skip
    acting = Policy(Path(trained["artifacts"]["policy"]))
    assert acting.spec["squash"] is True and acting.spec["algorithm"] == "sac"
    action = acting.act([0.2, 0.2, 1.0, 0.0, 0.6, 0.6])
    assert len(action) == 2 and all(-1.0 < a < 1.0 for a in action)
    with pytest.raises(ValueError, match="SAC needs continuous actions"):
        _run("train_policy", tmp_path / "grid", {"environment": "gridworld", "algorithm": "sac", "steps": 100})


def test_behaviour_cloning_copies_the_scripted_expert(tmp_path: Path) -> None:
    recorded = _run("record_episodes", tmp_path / "record", {"environment": "gridworld", "policy": "scripted",
                                                              "episodes": 40, "replay": False})  # fmt: skip
    cloned = _run("learn_from_episodes", tmp_path / "learn", {"episodes_path": recorded["artifacts"]["episodes"],
                                                              "epochs": 40})  # fmt: skip
    assert cloned["metrics"]["episodes_used"] == 40 and cloned["metrics"]["final_loss"] < 0.3
    report = _run("evaluate_policy", tmp_path / "eval", {"policy_path": cloned["artifacts"]["policy"],
                                                         "variations": "0", "episodes": 5})  # fmt: skip
    assert report["metrics"]["success_rate"] == 1.0, "the copy walks to the goal like the expert"


def test_the_episodes_to_learn_from_can_be_the_best_ones(tmp_path: Path) -> None:
    from modelwright_rl import episodes
    from modelwright_rl.offline import chosen_episodes

    recorded = _run("record_episodes", tmp_path, {"environment": "gridworld", "policy": "random", "episodes": 20,
                                                  "max_steps": 30, "replay": False})  # fmt: skip
    meta = episodes.read_meta(Path(recorded["artifacts"]["episodes"]))
    finished = {e.episode for e in meta.episodes if e.finished}
    assert chosen_episodes(meta, True, 1.0) == finished
    best = chosen_episodes(meta, False, 0.25)
    assert len(best) == 5
    worst_kept = min(e.total_return for e in meta.episodes if e.episode in best)
    assert all(e.total_return <= worst_kept for e in meta.episodes if e.episode not in best)
    if not finished:
        with pytest.raises(ValueError, match="no recorded episode reached the end"):
            _run("learn_from_episodes", tmp_path / "learn", {"episodes_path": recorded["artifacts"]["episodes"]})


def test_the_ready_pipelines_and_samples_are_in_the_agents_group() -> None:
    from modelwright_rl import content

    ids = [t.id for t in content.PIPELINE_TEMPLATES]
    assert MODALITY_LABELS["agents"] == "Agents"
    assert set(ids) <= {t.id for t in TEMPLATES} and check_templates(list(content.PIPELINE_TEMPLATES)) == []
    stages = [s.type for s in instantiate("rl_copy_the_expert").stages]
    assert stages == ["record_episodes", "learn_from_episodes", "evaluate_policy"]
    assert {f"{i}_sample" for i in ids} <= {s.id for s in SAMPLES}


def test_disabling_the_plugin_removes_its_gallery_group(plugin: Any) -> None:
    from backend.core.features.plugins.content import ContentError, add_content

    with pytest.raises(ContentError, match="modality 'agents' is already registered"):
        add_content([], [], [], [], {"agents": "Agents again"})
    undo = add_content([], [], [], [], {"swarms": "Swarms"})
    assert MODALITY_LABELS["swarms"] == "Swarms"
    undo()
    assert "swarms" not in MODALITY_LABELS


def test_a_trained_policy_s_episodes_can_be_recorded(tmp_path: Path) -> None:
    from modelwright_rl import episodes

    trained = _run("train_policy", tmp_path / "train", {"environment": "gridworld", "algorithm": "ppo", "steps": 8000})
    recorded = _run("record_episodes", tmp_path / "record", {"environment": "rover", "policy": "trained",
                                                              "policy_path": trained["artifacts"]["policy"],
                                                              "episodes": 5, "replay": False})  # fmt: skip
    meta = episodes.read_meta(Path(recorded["artifacts"]["episodes"]))
    assert meta.environment == "gridworld", "the environment comes from the policy"
    assert meta.policy == "trained" and all(e.finished for e in meta.episodes)
    with pytest.raises(ValueError, match="connect one"):
        _run("record_episodes", tmp_path / "none", {"policy": "trained"})
