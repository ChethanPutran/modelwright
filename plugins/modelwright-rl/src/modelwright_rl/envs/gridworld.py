"""A gridworld: walk from the top-left corner to the goal in the bottom-right one.

Each step costs 0.01 and reaching the goal pays 1. ``variation`` (0 to 1) changes the world from one episode (seed) to
the next: walls on up to 20 % of the cells, and a chance of up to 20 % that a move slips to a side. At 0 every episode
is the same open grid, which is what a policy is trained on before it is tested on variations it never saw.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from backend.core.engines.ml.environments import ActionSpace, EnvironmentSpec

MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))  # up, right, down, left
ACTION_NAMES = ("up", "right", "down", "left")
STEP_COST, GOAL_REWARD = 0.01, 1.0
CELL = 12  # pixels per cell in render()


class GridworldOptions(BaseModel):
    size: int = Field(6, ge=3, le=16, description="cells per side")
    variation: float = Field(0.0, ge=0.0, le=1.0, description="how much walls and slipping vary between episodes")


class Gridworld:
    def __init__(self, options: GridworldOptions) -> None:
        self.options = options
        self.size = options.size
        self.walls = np.zeros((self.size, self.size), dtype=bool)
        self.position = (0, 0)
        self.goal = (self.size - 1, self.size - 1)
        self.rng = np.random.default_rng(0)

    def _observation(self) -> list[float]:
        n = self.size - 1
        return [self.position[0] / n, self.position[1] / n, self.goal[0] / n, self.goal[1] / n]

    def reset(self, seed: int | None = None) -> tuple[list[float], dict[str, Any]]:
        self.rng = np.random.default_rng(seed)
        density = 0.2 * self.options.variation
        for _ in range(20):  # walls that still leave a way to the goal
            self.walls = self.rng.random((self.size, self.size)) < density
            self.walls[0, 0] = self.walls[self.goal] = False
            if self.shortest_path((0, 0)) is not None:
                break
        else:
            self.walls[:] = False
        self.position = (0, 0)
        return self._observation(), {}

    def _moved(self, cell: tuple[int, int], action: int) -> tuple[int, int]:
        dr, dc = MOVES[action]
        r, c = cell[0] + dr, cell[1] + dc
        if 0 <= r < self.size and 0 <= c < self.size and not self.walls[r, c]:
            return (r, c)
        return cell

    def step(self, action: Any) -> tuple[list[float], float, bool, bool, dict[str, Any]]:
        action = int(action)
        if not 0 <= action < len(MOVES):
            raise ValueError(f"gridworld actions are 0-3 ({', '.join(ACTION_NAMES)}), not {action}")
        if self.rng.random() < 0.2 * self.options.variation:  # slip to a side
            action = (action + int(self.rng.choice((1, 3)))) % 4
        self.position = self._moved(self.position, action)
        done = self.position == self.goal
        return self._observation(), (GOAL_REWARD if done else -STEP_COST), done, False, {}

    def shortest_path(self, start: tuple[int, int]) -> list[int] | None:
        """The actions of a shortest way from ``start`` to the goal, or None when walls block it."""
        previous: dict[tuple[int, int], tuple[tuple[int, int], int] | None] = {start: None}
        queue = deque([start])
        while queue:
            cell = queue.popleft()
            if cell == self.goal:
                actions: list[int] = []
                while (back := previous[cell]) is not None:
                    cell, action = back
                    actions.append(action)
                return actions[::-1]
            for action in range(4):
                nxt = self._moved(cell, action)
                if nxt not in previous:
                    previous[nxt] = (cell, action)
                    queue.append(nxt)
        return None

    def scripted_action(self, observation: Any) -> int:
        path = self.shortest_path(self.position)
        return path[0] if path else 0

    def sample_action(self, rng: np.random.Generator) -> int:
        return int(rng.integers(0, 4))

    def render(self) -> np.ndarray:
        picture = np.full((self.size, self.size, 3), 236, dtype=np.uint8)
        picture[self.walls] = (90, 96, 110)
        picture[self.goal] = (40, 170, 90)
        picture[self.position] = (240, 140, 30)
        return np.kron(picture, np.ones((CELL, CELL, 1), dtype=np.uint8))


SPEC = EnvironmentSpec(
    id="gridworld",
    label="Gridworld",
    description="Walk to the goal corner of a grid; variation adds walls and slipping.",
    observation_shape=(4,),
    actions=ActionSpace("discrete", 4),
    make=lambda options: Gridworld(options if isinstance(options, GridworldOptions) else GridworldOptions()),
    options_model=GridworldOptions,
    max_episode_steps=200,
    tags=["control", "discrete", "sparse reward"],
)
