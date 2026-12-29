"""The "Train policy" stage: DQN, PPO or SAC in one of the plugin's environments, for a budget of environment steps.

The policy network is a Model Studio graph (an MLP sized to the environment), saved with its weights as a ``policy``
for the "Evaluate policy" stage. The Runs screen shows the return of each training episode.
"""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from backend.core.engines.ml.environments import ENVIRONMENTS, environment_options, make_environment
from backend.core.engines.ml.runtime.hooks import TrainingStopped
from backend.core.pipeline.engine.plugin_stages import PluginStage, StageContext
from modelwright_rl import algorithms, policy
from modelwright_rl.generate import environment_settings

REPORT_EVERY = 0.02  # report progress every 2 % of the steps
CHART_POINTS = 500


class TrainPolicySettings(BaseModel):
    environment: str = Field("gridworld", pattern=r"^[a-z][a-z0-9_-]{0,63}$")
    gym_env_id: str = Field("CartPole-v1", pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}-v\d+$")
    variation: float = Field(0.0, ge=0.0, le=1.0)
    algorithm: Literal["ppo", "dqn", "sac"] = "ppo"
    steps: int = Field(5000, ge=100, le=500_000)
    learning_rate: float = Field(1e-3, gt=0, le=0.1)
    gamma: float = Field(0.99, ge=0.5, le=1.0)
    hidden: int = Field(64, ge=4, le=512)
    layers: int = Field(2, ge=1, le=4)
    seed: int = Field(0, ge=0, le=2**31 - 1)


def train(config: TrainPolicySettings, context: StageContext) -> dict[str, Any]:
    spec = ENVIRONMENTS.get(config.environment)
    options = environment_settings(config)

    def make() -> Any:
        return make_environment(config.environment, options)

    size, actions = policy.describe(make(), config.environment)
    if config.algorithm == "dqn" and actions.kind != "discrete":
        raise ValueError(f"DQN needs discrete actions and the {spec.label} environment's are continuous; use PPO")
    if config.algorithm == "sac" and actions.kind != "continuous":
        raise ValueError(f"SAC needs continuous actions and the {spec.label} environment's are discrete; use PPO")
    outputs = 2 * actions.size if config.algorithm == "sac" else actions.size  # SAC: a mean and a spread each
    package = policy.mlp_package(f"{config.environment}_policy", size, outputs, config.hidden, config.layers)
    import torch

    torch.manual_seed(config.seed)  # the starting weights too, so a run repeats
    net, source = policy.build(package)
    returns: list[float] = []
    finished: list[bool] = []
    every = max(1, int(config.steps * REPORT_EVERY))

    def on_episode(total: float, length: int, done: bool) -> None:
        returns.append(total)
        finished.append(done)

    def checkpoint(step: int) -> None:
        if step % every and step != config.steps:
            return
        while (state := context.hooks.control()) == "paused":
            time.sleep(0.5)
        if state == "stopped":
            raise TrainingStopped("stopped while training a policy")
        recent = returns[-10:]
        mean = float(np.mean(recent)) if recent else None
        message = f"Step {step} of {config.steps}" + (
            f": mean return {mean:.3f} (last {len(recent)})" if recent else ""
        )
        context.hooks.report(100 * step / config.steps, message, {"mean_return": mean, "episodes": len(returns)})

    hyper = algorithms.Hyper(config.steps, config.learning_rate, config.gamma, config.seed, spec.max_episode_steps)
    if config.algorithm == "dqn":
        trained = algorithms.dqn(make, net, actions, hyper, on_episode, checkpoint)
    elif config.algorithm == "sac":
        critic = policy.mlp_package("critic", size + actions.size, 1, config.hidden, config.layers)
        critics = (policy.build(critic)[0], policy.build(critic)[0])
        trained = algorithms.sac(make, net, critics, actions, hyper, on_episode, checkpoint)
    else:
        critic, _ = policy.build(policy.mlp_package("critic", size, 1, config.hidden, config.layers))
        trained = algorithms.ppo(make, net, critic, actions, hyper, on_episode, checkpoint)
    recent = returns[-20:]
    metrics = {
        "episodes": len(returns),
        "mean_return_last_20": round(float(np.mean(recent)), 6) if recent else None,
        "success_rate_last_20": round(sum(finished[-20:]) / len(recent), 6) if recent else None,
    }
    folder = context.output_dir / "policy"
    saved_spec = {
        "algorithm": config.algorithm,
        "environment": config.environment,
        "options": options,
        "observation_size": size,
        "actions": {"kind": actions.kind, "size": actions.size, "low": actions.low, "high": actions.high},
        "log_std": trained.log_std,
        "squash": config.algorithm == "sac",
        "steps": config.steps,
    }
    policy.save(folder, package, source, trained.net, saved_spec, metrics)
    return {
        "artifacts": {policy.KIND: str(folder)},
        "summary": f"{config.algorithm.upper()} on {spec.label}: {len(returns)} episodes, "
        + (
            f"mean return {metrics['mean_return_last_20']:.3f} over the last {len(recent)}"
            if recent
            else "no episode ended"
        ),
        "metrics": metrics,
        "views": [_chart(returns)],
    }


def _chart(returns: list[float]) -> dict[str, Any]:
    stride = max(1, len(returns) // CHART_POINTS)
    points = [[i + 1, r] for i, r in enumerate(returns)][::stride] or [[0, 0.0]]
    window = [float(np.mean(returns[max(0, i - 9) : i + 1])) for i in range(len(returns))]
    smooth = [[i + 1, r] for i, r in enumerate(window)][::stride] or [[0, 0.0]]
    return {
        "viewer": "chart",
        "title": "Return per training episode",
        "x_label": "Episode",
        "y_label": "Return",
        "series": [{"name": "return", "points": points}, {"name": "mean of the last 10", "points": smooth}],
    }


def stage() -> PluginStage:
    fields = [
        {"key": "environment", "label": "Environment", "type": "select", "default": "gridworld",
         "options": environment_options()},
        {"key": "algorithm", "label": "Algorithm", "type": "select", "default": "ppo",
         "options": [{"value": "ppo", "label": "PPO (discrete or continuous actions)"},
                     {"value": "dqn", "label": "DQN (discrete actions)"},
                     {"value": "sac", "label": "SAC (continuous actions)"}]},
        {"key": "steps", "label": "Environment steps", "type": "number", "min": 100, "max": 500000, "default": 5000},
        {"key": "variation", "label": "Variation", "type": "number", "min": 0, "max": 1, "step": 0.1, "default": 0.0,
         "helperText": "How much the world changes between training episodes"},
    ]  # fmt: skip
    advanced = [
        {"key": "learning_rate", "label": "Learning rate", "type": "number", "min": 0.00001, "max": 0.1,
         "step": 0.0001, "default": 0.001},
        {"key": "gamma", "label": "Discount (gamma)", "type": "number", "min": 0.5, "max": 1, "step": 0.01,
         "default": 0.99},
        {"key": "hidden", "label": "Hidden units per layer", "type": "number", "min": 4, "max": 512, "default": 64},
        {"key": "layers", "label": "Hidden layers", "type": "number", "min": 1, "max": 4, "default": 2},
        {"key": "seed", "label": "Seed", "type": "number", "min": 0, "default": 0},
        {"key": "gym_env_id", "label": "Gymnasium environment", "type": "text", "default": "CartPole-v1",
         "helperText": "Used when the environment is Gymnasium"},
    ]  # fmt: skip
    return PluginStage(
        id="train_policy",
        name="Train policy",
        config=TrainPolicySettings,
        run=train,
        fields=fields,
        advanced_fields=advanced,
        produces=[policy.KIND],
        color="#0f766e",
        icon="plugins",
    )
