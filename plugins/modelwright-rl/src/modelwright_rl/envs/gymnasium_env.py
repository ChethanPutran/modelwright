"""Gymnasium's environments, when Gymnasium is installed (``uv sync --extra plugin-rl`` with the plugin's
``gymnasium`` extra, or ``pip install gymnasium``). Otherwise the environment is listed as "coming soon".

Gymnasium already follows the reset/step protocol; the adapter adds ``render()``, ``sample_action`` and a scripted
action (none: it falls back to random actions).
"""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from backend.core.engines.ml.environments import ActionSpace, EnvironmentSpec

# Environments that need only Gymnasium itself (no Box2D or MuJoCo), offered as the choices of `env_id`.
CLASSIC = ("CartPole-v1", "MountainCar-v0", "Acrobot-v1", "Pendulum-v1", "FrozenLake-v1", "CliffWalking-v1")


class GymOptions(BaseModel):
    env_id: str = Field("CartPole-v1", pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}-v\d+$")


def installed() -> bool:
    return importlib.util.find_spec("gymnasium") is not None


class GymAdapter:
    def __init__(self, options: GymOptions) -> None:
        gymnasium = importlib.import_module("gymnasium")
        self.env = gymnasium.make(options.env_id, render_mode="rgb_array")

    @staticmethod
    def _plain(value: Any) -> Any:
        return value.tolist() if isinstance(value, np.ndarray) else value

    def reset(self, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        observation, info = self.env.reset(seed=seed)
        if seed is not None:
            self.env.action_space.seed(seed)
        return self._plain(observation), dict(info)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        if isinstance(action, list):
            action = np.asarray(action, dtype=np.float32)
        observation, reward, terminated, truncated, info = self.env.step(action)
        return self._plain(observation), float(reward), bool(terminated), bool(truncated), dict(info)

    def sample_action(self, rng: np.random.Generator) -> Any:
        return self._plain(self.env.action_space.sample())

    def scripted_action(self, observation: Any) -> Any:
        return self._plain(self.env.action_space.sample())

    def action_info(self) -> dict[str, Any]:
        """The action space, read from the environment (it differs between Gymnasium's environments)."""
        space = self.env.action_space
        if hasattr(space, "n"):
            return {"kind": "discrete", "size": int(space.n)}
        return {"kind": "continuous", "size": int(np.prod(space.shape)), "low": float(np.min(space.low)),
                "high": float(np.max(space.high))}  # fmt: skip

    def render(self) -> np.ndarray:
        return np.asarray(self.env.render(), dtype=np.uint8)


SPEC = EnvironmentSpec(
    id="gymnasium",
    label="Gymnasium",
    description=f"An environment of Gymnasium by id ({', '.join(CLASSIC[:3])}, ...).",
    observation_shape=(),  # depends on the chosen environment
    actions=ActionSpace("discrete", 0),  # depends on the chosen environment
    make=lambda options: GymAdapter(options if isinstance(options, GymOptions) else GymOptions()),
    options_model=GymOptions,
    max_episode_steps=500,
    tags=["control", "gymnasium"],
    available=installed(),
)
