"""Environments for policies (D27 §5, kind ``environment``): what a reinforcement-learning or robotics plugin trains
and evaluates its policies in.

An environment follows the reset/step protocol most simulators share (Gymnasium's), without the core depending on any
of them: ``reset(seed)`` gives ``(observation, info)`` and ``step(action)`` gives ``(observation, reward, terminated,
truncated, info)``. A plugin registers an ``EnvironmentSpec`` that says what the observations and actions look like and
how to make one; stages and programs find it by id and list it with ``environment_options``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from pydantic import BaseModel

from backend.core.engines.ml.registry import Registry


class EnvironmentProtocolError(RuntimeError):
    """An environment broke the reset/step protocol or its options are invalid."""


class Environment(Protocol):
    def reset(self, seed: int | None = None) -> tuple[Any, dict[str, Any]]: ...

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]: ...


@dataclass(frozen=True)
class ActionSpace:
    kind: Literal["discrete", "continuous"]
    size: int  # the number of choices (discrete) or of values (continuous)
    low: float | None = None  # bounds of a continuous action
    high: float | None = None


@dataclass(frozen=True)
class EnvironmentSpec:
    """``make(options)`` returns a fresh environment; ``options`` is ``options_model`` checked from a step's settings."""

    id: str
    label: str
    observation_shape: tuple[int, ...]
    actions: ActionSpace
    make: Callable[[BaseModel | None], Environment]
    description: str = ""
    options_model: type[BaseModel] | None = None
    max_episode_steps: int = 1000
    tags: list[str] = field(default_factory=list)  # e.g. control, robotics, games, sparse reward
    available: bool = True  # False: listed as "coming soon"


ENVIRONMENTS: Registry[EnvironmentSpec] = Registry("environment")


def make_environment(env_id: str, options: dict[str, Any] | None = None) -> Environment:
    """A fresh environment of ``env_id``, its options checked by the spec's model."""
    spec = ENVIRONMENTS.get(env_id)
    if not spec.available:
        raise EnvironmentProtocolError(f"The {spec.label} environment is not available yet")
    checked = spec.options_model.model_validate(options or {}) if spec.options_model else None
    return spec.make(checked)


def environment_options() -> list[dict[str, Any]]:
    """The environments as a stage field's select options."""
    specs = [ENVIRONMENTS.get(name) for name in ENVIRONMENTS]
    return [{"value": s.id, "label": s.label, "disabled": not s.available} for s in specs]


@dataclass
class Episode:
    total_reward: float = 0.0
    steps: int = 0
    finished: bool = False  # ended by the environment (terminated), not by the step limit
    rewards: list[float] = field(default_factory=list)


def rollout(
    env: Environment,
    policy: Callable[[Any], Any],
    max_steps: int,
    seed: int | None = None,
    on_step: Callable[[Any, Any, float], None] | None = None,
) -> Episode:
    """Run one episode of ``policy`` (observation -> action) for at most ``max_steps`` steps."""
    observation, _info = env.reset(seed=seed)
    episode = Episode()
    for _ in range(max_steps):
        action = policy(observation)
        result = env.step(action)
        if not isinstance(result, tuple) or len(result) != 5:  # noqa: PLR2004 (the protocol's five values)
            raise EnvironmentProtocolError("step() must return (observation, reward, terminated, truncated, info)")
        observation, reward, terminated, truncated, _info = result
        episode.total_reward += float(reward)
        episode.rewards.append(float(reward))
        episode.steps += 1
        if on_step is not None:
            on_step(observation, action, float(reward))
        if terminated or truncated:
            episode.finished = bool(terminated)
            break
    return episode
