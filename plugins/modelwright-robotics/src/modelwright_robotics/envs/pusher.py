"""The block pusher: a two-joint arm, seen from above, pushes the block an instruction names onto a circle.

The table is the unit square; the arm's base stands just beyond the middle of its near edge. On it lie a red and a blue block and
a green circle; the instruction ("push the red block onto the circle", ...) says which block goes there. The arm moves
by joint speeds; its tip pushes the blocks it touches (no friction model: a block moves exactly as far as it is
pushed).

State (12 numbers): the two joint angles (divided by pi), the tip, the red block, the blue block and the circle
(x and y each), and which block the instruction names (red, blue). Action: the two joint speeds, each from -1 to 1.
The reward is the distance the named block gains toward the circle (times 10), less 0.01 a step, and 1 when it is on
the circle, which ends the episode.

Two cameras, ``top`` (the whole table) and ``wrist`` (a close view around the tip, turning with the arm's reach), see
what evaluation varies: ``variation`` spreads where the blocks and the circle start, ``lighting`` changes the light,
and ``new_phrasings`` words the instruction in ways the training phrases never did.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from backend.core.engines.ml.environments import ActionSpace, EnvironmentSpec

BASE = np.array([0.5, -0.25])  # beyond the near edge, so the whole table is in easy reach
LINKS = (0.65, 0.6)
MAX_TURN = 0.08  # radians a step at full speed
TIP, BLOCK, GOAL = 0.035, 0.045, 0.07  # radii
STEP_COST, SUCCESS_REWARD = 0.01, 1.0
MAX_STEPS = 250
COLOURS = {"red": (215, 60, 60), "blue": (60, 110, 220)}
TRAIN_PHRASES = ("push the {c} block onto the circle", "move the {c} block to the green circle")
NEW_PHRASES = ("slide the {c} one into the ring", "get the {c} cube onto the green spot")
STATE_NAMES = ["joint_1", "joint_2", "tip_x", "tip_y", "red_x", "red_y", "blue_x", "blue_y", "goal_x", "goal_y",
               "wants_red", "wants_blue"]  # fmt: skip
CAMERAS = ("top", "wrist")
WRIST_VIEW = 0.4  # the wrist camera sees a square of this side around the tip
SPEED = 0.025  # the scripted arm's tip speed a step
IN_LINE = 0.012  # how far off the push line the scripted arm may be and still push
TINY = 1e-9


class PusherOptions(BaseModel):
    variation: float = Field(
        0.5, ge=0.0, le=1.0, description="how far apart the starts of the blocks and circle spread"
    )
    lighting: float = Field(0.0, ge=0.0, le=1.0, description="how much the light changes between episodes")
    new_phrasings: bool = Field(False, description="word instructions in ways the training phrases never did")


def tip_of(q: np.ndarray) -> np.ndarray:
    elbow = BASE + LINKS[0] * np.array([math.cos(q[0]), math.sin(q[0])])
    return elbow + LINKS[1] * np.array([math.cos(q[0] + q[1]), math.sin(q[0] + q[1])])


def jacobian(q: np.ndarray) -> np.ndarray:
    a, b = q[0], q[0] + q[1]
    return np.array([
        [-LINKS[0] * math.sin(a) - LINKS[1] * math.sin(b), -LINKS[1] * math.sin(b)],
        [LINKS[0] * math.cos(a) + LINKS[1] * math.cos(b), LINKS[1] * math.cos(b)],
    ])  # fmt: skip


class BlockPusher:
    cameras = CAMERAS
    state_names = STATE_NAMES

    def __init__(self, options: PusherOptions) -> None:
        self.options = options
        self.q = np.array([math.pi / 2, 0.6])
        self.blocks = {"red": np.array([0.35, 0.5]), "blue": np.array([0.65, 0.5])}
        self.goal = np.array([0.5, 0.7])
        self.wanted = "red"
        self.instruction = ""
        self.light = (1.0, np.zeros(3))

    # -- the protocol ---------------------------------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> tuple[list[float], dict[str, Any]]:
        rng = np.random.default_rng(seed)
        spread = 0.08 + 0.22 * self.options.variation
        centres = {"red": (0.35, 0.45), "blue": (0.65, 0.45), "goal": (0.5, 0.68)}
        for _ in range(100):  # starts that do not overlap
            at = {k: np.clip(np.array(c) + rng.uniform(-spread, spread, 2), [0.2, 0.3], [0.8, 0.8])
                  for k, c in centres.items()}  # fmt: skip
            gaps = [np.linalg.norm(at[a] - at[b]) for a, b in (("red", "blue"), ("red", "goal"), ("blue", "goal"))]
            if min(gaps) > 2 * BLOCK + GOAL:
                break
        self.blocks = {"red": at["red"], "blue": at["blue"]}
        self.goal = at["goal"]
        self.wanted = "red" if rng.random() < 0.5 else "blue"  # noqa: PLR2004
        phrases = NEW_PHRASES if self.options.new_phrasings else TRAIN_PHRASES
        self.instruction = phrases[int(rng.integers(len(phrases)))].format(c=self.wanted)
        self.q = np.array([math.pi / 2, 0.6])
        for _ in range(100):  # a start pose with the tip well on the table
            q = np.array([math.pi / 2 + rng.uniform(-0.2, 0.2), 0.6 + rng.uniform(-0.2, 0.2)])
            if np.all((tip_of(q) > 0.1) & (tip_of(q) < 0.9)):  # noqa: PLR2004
                self.q = q
                break
        lit = self.options.lighting
        self.light = (1.0 + lit * float(rng.uniform(-0.45, 0.25)), lit * rng.uniform(-30, 30, 3))
        return self._state(), {"instruction": self.instruction}

    def step(self, action: Any) -> tuple[list[float], float, bool, bool, dict[str, Any]]:
        turn = np.clip(np.asarray(action, dtype=float).reshape(2), -1.0, 1.0) * MAX_TURN
        before = self._distance()
        q = self.q + turn
        q[1] = np.clip(q[1], 0.15, math.pi - 0.15)  # the elbow does not fold through itself
        if np.all((tip_of(q) >= 0.0) & (tip_of(q) <= 1.0)):
            self.q = q
        self._push()
        after = self._distance()
        done = after < GOAL - BLOCK / 2
        reward = 10 * (before - after) - STEP_COST + (SUCCESS_REWARD if done else 0.0)
        return self._state(), reward, done, False, {"instruction": self.instruction}

    def _distance(self) -> float:
        return float(np.linalg.norm(self.blocks[self.wanted] - self.goal))

    def _push(self) -> None:
        """The tip pushes blocks out of its way, and a pushed block pushes the other."""
        tip = tip_of(self.q)
        for name in ("red", "blue"):
            self.blocks[name] = _out_of(self.blocks[name], tip, TIP + BLOCK)
        red, blue = self.blocks["red"], self.blocks["blue"]
        if np.linalg.norm(red - blue) < 2 * BLOCK:
            moved = "blue" if np.linalg.norm(tip - red) < np.linalg.norm(tip - blue) else "red"
            other = "red" if moved == "blue" else "blue"
            self.blocks[moved] = _out_of(self.blocks[moved], self.blocks[other], 2 * BLOCK)
        for name in self.blocks:
            self.blocks[name] = np.clip(self.blocks[name], BLOCK, 1 - BLOCK)

    def _state(self) -> list[float]:
        tip = tip_of(self.q)
        values = [self.q[0] / math.pi, self.q[1] / math.pi, *tip, *self.blocks["red"], *self.blocks["blue"], *self.goal]
        return [float(v) for v in values] + [float(self.wanted == "red"), float(self.wanted == "blue")]

    # -- the scripted arm -----------------------------------------------------------------------------------------
    def scripted_action(self, observation: Any = None) -> list[float]:
        """Go behind the named block (round it if on the wrong side), then push it straight at the circle."""
        tip, block = tip_of(self.q), self.blocks[self.wanted]
        towards = self.goal - block
        line = towards / (np.linalg.norm(towards) + 1e-9)
        side = np.array([-line[1], line[0]])
        reach = TIP + BLOCK
        along, across = float(np.dot(tip - block, line)), float(np.dot(tip - block, side))
        behind = block - line * (reach + 0.01)
        if (
            along > -reach * 0.5 and abs(across) < reach + 0.03
        ):  # in front of or beside it: go round, to its back corner
            aim = block + side * math.copysign(reach + 0.05, across or 1.0) - line * (reach + 0.03)
        elif along > -reach - 0.03 and abs(across) < IN_LINE:  # behind and in line: push
            aim = block + line * 0.05 - side * across
        else:
            aim = behind
        move = aim - tip
        distance = float(np.linalg.norm(move))
        velocity = move if distance <= SPEED else move / distance * SPEED
        j = jacobian(self.q)
        turn = j.T @ np.linalg.solve(j @ j.T + 1e-3 * np.eye(2), velocity)  # damped least squares
        return [float(v) for v in np.clip(turn / MAX_TURN, -1.0, 1.0)]

    def sample_action(self, rng: np.random.Generator) -> list[float]:
        return [float(v) for v in rng.uniform(-1, 1, 2)]

    # -- pictures ---------------------------------------------------------------------------------------------------
    def render(self) -> np.ndarray:
        return self.camera("top", 96)

    def camera(self, name: str, size: int = 64) -> np.ndarray:
        if name == "top":
            low, high = np.zeros(2), np.ones(2)
        elif name == "wrist":
            centre = tip_of(self.q)
            low, high = centre - WRIST_VIEW / 2, centre + WRIST_VIEW / 2
        else:
            raise ValueError(f"No camera {name!r}; the block pusher has {', '.join(CAMERAS)}")
        scale = size / (high[0] - low[0])
        rows, cols = np.mgrid[0:size, 0:size]
        x = low[0] + (cols + 0.5) / scale
        y = high[1] - (rows + 0.5) / scale
        picture = np.zeros((size, size, 3), dtype=np.float32)
        picture[:] = (205, 190, 165)  # the table
        picture[(x < 0) | (x > 1) | (y < 0) | (y > 1)] = (70, 70, 80)  # beyond it
        picture[(x - self.goal[0]) ** 2 + (y - self.goal[1]) ** 2 <= GOAL**2] = (70, 175, 95)
        for colour, centre in ((COLOURS["red"], self.blocks["red"]), (COLOURS["blue"], self.blocks["blue"])):
            picture[(abs(x - centre[0]) <= BLOCK) & (abs(y - centre[1]) <= BLOCK)] = colour
        elbow = BASE + LINKS[0] * np.array([math.cos(self.q[0]), math.sin(self.q[0])])
        for start, end in ((BASE, elbow), (elbow, tip_of(self.q))):
            picture[_near_segment(x, y, start, end, 0.018)] = (90, 95, 110)
        tip = tip_of(self.q)
        picture[(x - tip[0]) ** 2 + (y - tip[1]) ** 2 <= TIP**2] = (40, 40, 45)
        brightness, tint = self.light
        return np.clip(picture * brightness + tint, 0, 255).astype(np.uint8)


def _out_of(block: np.ndarray, pusher: np.ndarray, gap: float) -> np.ndarray:
    offset = block - pusher
    distance = float(np.linalg.norm(offset))
    if distance >= gap:
        return block
    direction = offset / distance if distance > TINY else np.array([0.0, 1.0])
    return pusher + direction * gap


def _near_segment(x: np.ndarray, y: np.ndarray, a: np.ndarray, b: np.ndarray, width: float) -> np.ndarray:
    ab = b - a
    t = np.clip(((x - a[0]) * ab[0] + (y - a[1]) * ab[1]) / float(ab @ ab), 0, 1)
    return (x - a[0] - t * ab[0]) ** 2 + (y - a[1] - t * ab[1]) ** 2 <= width**2


SPEC = EnvironmentSpec(
    id="block_pusher",
    label="Block pusher (arm)",
    description="A two-joint arm pushes the block an instruction names onto a circle; two cameras.",
    observation_shape=(len(STATE_NAMES),),
    actions=ActionSpace("continuous", 2, low=-1.0, high=1.0),
    make=lambda options: BlockPusher(options if isinstance(options, PusherOptions) else PusherOptions()),
    options_model=PusherOptions,
    max_episode_steps=MAX_STEPS,
    tags=["robotics", "manipulation", "language", "cameras"],
)
