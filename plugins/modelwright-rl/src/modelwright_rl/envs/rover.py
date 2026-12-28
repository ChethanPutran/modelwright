"""The rover world: steer a rover on a square field to a target.

Observation: the rover's position, its heading (cosine and sine) and the offset to the target. Action: steering and
throttle, each from -1 to 1. The reward is the distance gained toward the target (times 10), less 0.01 a step, and 1
on arrival. ``variation`` (0 to 1) moves the start and the target between episodes and adds a wind that pushes the
rover sideways.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from backend.core.engines.ml.environments import ActionSpace, EnvironmentSpec

TURN, TOP_SPEED, ARRIVED = 0.3, 0.04, 0.05
AIMED = 0.6  # the scripted driver drives ahead only when it points within this angle (radians) of the target
STEP_COST, ARRIVAL_REWARD = 0.01, 1.0
PIXELS = 96


class RoverOptions(BaseModel):
    variation: float = Field(0.0, ge=0.0, le=1.0, description="how much the start, the target and the wind vary")


class Rover:
    def __init__(self, options: RoverOptions) -> None:
        self.options = options
        self.position = np.array([0.2, 0.2])
        self.heading = 0.0
        self.target = np.array([0.8, 0.8])
        self.wind = np.zeros(2)

    def _distance(self) -> float:
        return float(np.linalg.norm(self.target - self.position))

    def _observation(self) -> list[float]:
        offset = self.target - self.position
        x, y = self.position
        return [float(x), float(y), math.cos(self.heading), math.sin(self.heading), float(offset[0]), float(offset[1])]

    def reset(self, seed: int | None = None) -> tuple[list[float], dict[str, Any]]:
        rng = np.random.default_rng(seed)
        v = self.options.variation
        self.position = np.array([0.2, 0.2]) + v * rng.uniform(-0.15, 0.15, 2)
        self.target = np.array([0.8, 0.8]) + v * rng.uniform(-0.15, 0.15, 2)
        self.heading = v * float(rng.uniform(-math.pi, math.pi))
        self.wind = v * rng.uniform(-0.006, 0.006, 2)
        return self._observation(), {}

    def step(self, action: Any) -> tuple[list[float], float, bool, bool, dict[str, Any]]:
        steer, throttle = (float(np.clip(a, -1.0, 1.0)) for a in np.asarray(action, dtype=float).reshape(2))
        before = self._distance()
        self.heading = (self.heading + TURN * steer + math.pi) % (2 * math.pi) - math.pi
        speed = TOP_SPEED * (throttle + 1) / 2
        move = speed * np.array([math.cos(self.heading), math.sin(self.heading)]) + self.wind
        self.position = np.clip(self.position + move, 0.0, 1.0)
        after = self._distance()
        arrived = after < ARRIVED
        reward = 10 * (before - after) - STEP_COST + (ARRIVAL_REWARD if arrived else 0.0)
        return self._observation(), reward, arrived, False, {}

    def scripted_action(self, observation: Any) -> list[float]:
        dx, dy = observation[4], observation[5]
        turn = (math.atan2(dy, dx) - self.heading + math.pi) % (2 * math.pi) - math.pi
        return [float(np.clip(turn / TURN, -1, 1)), 1.0 if abs(turn) < AIMED else -0.5]

    def sample_action(self, rng: np.random.Generator) -> list[float]:
        return [float(v) for v in rng.uniform(-1, 1, 2)]

    def render(self) -> np.ndarray:
        picture = np.full((PIXELS, PIXELS, 3), 236, dtype=np.uint8)
        rows, cols = np.mgrid[0:PIXELS, 0:PIXELS]

        def disc(centre: np.ndarray, radius: float, colour: tuple[int, int, int]) -> None:
            r, c = (1 - centre[1]) * (PIXELS - 1), centre[0] * (PIXELS - 1)  # y up
            picture[(rows - r) ** 2 + (cols - c) ** 2 <= radius**2] = colour

        disc(self.target, ARRIVED * PIXELS, (40, 170, 90))
        disc(self.position, 4, (240, 140, 30))
        nose = self.position + 0.05 * np.array([math.cos(self.heading), math.sin(self.heading)])
        disc(nose, 2, (60, 70, 90))
        return picture


SPEC = EnvironmentSpec(
    id="rover",
    label="Rover world",
    description="Steer a rover to a target; variation moves both and adds wind.",
    observation_shape=(6,),
    actions=ActionSpace("continuous", 2, low=-1.0, high=1.0),
    make=lambda options: Rover(options if isinstance(options, RoverOptions) else RoverOptions()),
    options_model=RoverOptions,
    max_episode_steps=300,
    tags=["control", "continuous", "dense reward"],
)
