"""The "Learn from episodes" stage: a policy learned offline from recorded episodes.

It reads an ``episodes`` dataset (from "Record episodes", or one kept on the Datasets screen) and keeps the episodes chosen (by default the ones that
reached the end; optionally only the best part by return). Behaviour cloning trains the policy graph to take the
recorded action in each observation; conservative Q-learning (CQL, discrete actions) learns the value of each action
from the rewards, so it can do better than mixed or random episodes. No environment is run while learning. The result is a ``policy`` like the one
"Train policy" makes, for "Evaluate policy".
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from backend.core.engines.datasets import episode_steps as episodes
from backend.core.engines.ml.environments import ENVIRONMENTS
from backend.core.engines.ml.runtime.hooks import TrainingStopped
from backend.core.pipeline.engine.plugin_stages import PluginStage, StageContext, StageInput
from modelwright_rl import algorithms, policy

METHODS = {"behaviour_cloning": "Behaviour cloning", "cql": "Conservative Q-learning"}


class LearnFromEpisodesSettings(BaseModel):
    episodes_path: str = ""  # empty: from the "Record episodes" step before it
    method: Literal["behaviour_cloning", "cql"] = "behaviour_cloning"
    only_finished: bool = True
    best_fraction: float = Field(1.0, gt=0.0, le=1.0, description="keep this share of the episodes, best return first")
    epochs: int = Field(30, ge=1, le=1000)
    learning_rate: float = Field(1e-3, gt=0, le=0.1)
    gamma: float = Field(0.9, ge=0.5, le=1.0, description="CQL: the discount")
    cql_alpha: float = Field(
        0.1, ge=0.0, le=10.0, description="CQL: how hard actions the data never took are pushed down"
    )
    hidden: int = Field(64, ge=4, le=512)
    layers: int = Field(2, ge=1, le=4)
    seed: int = Field(0, ge=0, le=2**31 - 1)


def chosen_episodes(meta: episodes.EpisodesMeta, only_finished: bool, best_fraction: float) -> set[int]:
    pool = [e for e in meta.episodes if e.finished or not only_finished]
    pool.sort(key=lambda e: e.total_return, reverse=True)
    return {e.episode for e in pool[: max(1, round(len(pool) * best_fraction))]} if pool else set()


def learn(config: LearnFromEpisodesSettings, context: StageContext) -> dict[str, Any]:
    if not config.episodes_path:
        raise ValueError("no episodes to learn from: connect a Record episodes step before this one, or choose a dataset")
    folder = Path(config.episodes_path)
    meta = episodes.read_meta(folder)
    keep = chosen_episodes(meta, config.only_finished, config.best_fraction)
    if not keep:
        raise ValueError("no recorded episode reached the end; turn off 'Only episodes that reached the end'")
    rows = [s for s in episodes.read_steps(folder) if s["episode"] in keep]
    observations = np.asarray([policy.flat(s["observation"]) for s in rows], dtype=np.float32)
    actions = policy.Actions(**meta.actions)
    if actions.size < 1:
        raise ValueError("the recorded episodes do not say how many actions there are")
    taken = np.asarray([s["action"] for s in rows])
    size = observations.shape[1]
    package = policy.mlp_package(f"{meta.environment}_cloned_policy", size, actions.size, config.hidden, config.layers)
    import torch

    torch.manual_seed(config.seed)  # the starting weights too, so a run repeats
    net, source = policy.build(package)
    losses: list[list[float]] = []

    def on_epoch(epoch: int, loss: float) -> None:
        while (state := context.hooks.control()) == "paused":
            time.sleep(0.5)
        if state == "stopped":
            raise TrainingStopped("stopped while learning from episodes")
        losses.append([epoch, loss])
        context.hooks.report(100 * epoch / config.epochs, f"Epoch {epoch} of {config.epochs}: loss {loss:.4f}",
                             {"loss": loss})  # fmt: skip

    if config.method == "cql":
        trained = algorithms.conservative_q(net, transitions(rows), actions, config.epochs, config.learning_rate,
                                            config.gamma, config.cql_alpha, config.seed, on_epoch)  # fmt: skip
    else:
        trained = algorithms.behaviour_cloning(net, observations, taken, actions, config.epochs, config.learning_rate,
                                               config.seed, on_epoch)  # fmt: skip
    metrics = {"episodes_used": len(keep), "steps_used": len(rows), "final_loss": round(losses[-1][1], 6)}
    out = context.output_dir / "policy"
    spec = {
        "algorithm": config.method,
        "environment": meta.environment,
        "options": meta.options,
        "observation_size": size,
        "actions": meta.actions,
        "log_std": None,
        "learned_from": str(folder),
    }
    policy.save(out, package, source, trained.net, spec, metrics)
    label = ENVIRONMENTS.get(meta.environment).label if meta.environment in ENVIRONMENTS else meta.environment
    return {
        "artifacts": {policy.KIND: str(out)},
        "summary": f"{METHODS[config.method]} on {label}: {len(keep)} episodes ({len(rows)} steps), loss {losses[-1][1]:.4f}",
        "metrics": metrics,
        "views": [
            {
                "viewer": "chart",
                "title": "Loss per epoch",
                "x_label": "Epoch",
                "y_label": "Loss",
                "series": [{"name": "loss", "points": losses}],
            }
        ],
    }


def transitions(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """``(observation, action, reward, next observation, done)`` of each step. A step the step limit cut has no next
    observation and is left out; a step that ended the episode has none and needs none."""
    out: dict[str, list[Any]] = {k: [] for k in ("observation", "action", "reward", "next_observation", "done")}
    for row, after in zip(rows, [*rows[1:], None], strict=True):
        same = after is not None and after["episode"] == row["episode"]
        if not row["terminated"] and not same:
            continue
        out["observation"].append(policy.flat(row["observation"]))
        out["action"].append(row["action"])
        out["reward"].append(row["reward"])
        out["next_observation"].append(policy.flat(after["observation"] if same and after else row["observation"]))
        out["done"].append(float(row["terminated"]))
    return {k: np.asarray(v) for k, v in out.items()}


def stage() -> PluginStage:
    fields = [
        {"key": "episodes_path", "label": "Episodes", "type": "artifact", "accept": [episodes.KIND],
         "helperText": "Empty: from the step before it"},
        {"key": "method", "label": "Method", "type": "select", "default": "behaviour_cloning",
         "options": [{"value": "behaviour_cloning", "label": "Behaviour cloning (copy the episodes)"},
                     {"value": "cql", "label": "Conservative Q-learning (discrete actions; learns from rewards)"}]},
        {"key": "only_finished", "label": "Only episodes that reached the end", "type": "boolean", "default": True},
        {"key": "best_fraction", "label": "Share of episodes to keep (best first)", "type": "number", "min": 0.05,
         "max": 1, "step": 0.05, "default": 1.0},
        {"key": "epochs", "label": "Epochs", "type": "number", "min": 1, "max": 1000, "default": 30},
    ]  # fmt: skip
    advanced = [
        {"key": "learning_rate", "label": "Learning rate", "type": "number", "min": 0.00001, "max": 0.1,
         "step": 0.0001, "default": 0.001},
        {"key": "hidden", "label": "Hidden units per layer", "type": "number", "min": 4, "max": 512, "default": 64},
        {"key": "layers", "label": "Hidden layers", "type": "number", "min": 1, "max": 4, "default": 2},
        {"key": "gamma", "label": "Discount (gamma, CQL)", "type": "number", "min": 0.5, "max": 1, "step": 0.01,
         "default": 0.9},
        {"key": "cql_alpha", "label": "Conservatism (CQL)", "type": "number", "min": 0, "max": 10, "step": 0.05,
         "default": 0.1},
        {"key": "seed", "label": "Seed", "type": "number", "min": 0, "default": 0},
    ]  # fmt: skip
    return PluginStage(
        id="learn_from_episodes",
        name="Learn from episodes",
        config=LearnFromEpisodesSettings,
        run=learn,
        fields=fields,
        advanced_fields=advanced,
        inputs=[StageInput("episodes_path", episodes.KIND, True)],
        produces=[policy.KIND],
        color="#0f766e",
        icon="plugins",
    )
