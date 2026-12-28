"""A trained robot policy as an artifact (kind ``robot_policy``), and the policy acting step by step.

The folder holds ``config.json`` (the method, the chunk it predicts and how much of it is carried out before it
looks again, the observation it uses, the cameras and picture size, the normalization of states and actions, the
robot or dataset it learned from) and ``weights.safetensors``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from modelwright_robotics.networks import Policy, instruction_input

KIND = "robot_policy"
CONFIG_FILE, WEIGHTS_FILE = "config.json", "weights.safetensors"
OBSERVATIONS = ("all", "cameras_and_joints", "state")


@dataclass
class PolicyConfig:
    method: str
    chunk: int
    execute: int  # actions carried out from each chunk before the policy looks again
    observation: str  # all, cameras_and_joints or state
    cameras: list[str]
    image_size: int
    state_columns: list[int]  # which state numbers it reads
    state_mean: list[float]
    state_std: list[float]
    action_mean: list[float]
    action_std: list[float]
    action_low: float | None
    action_high: float | None
    source: str  # where the demonstrations came from, such as simulation:block_pusher
    options: dict[str, Any] = field(default_factory=dict)  # the simulated robot's options in the demonstrations
    metrics: dict[str, Any] = field(default_factory=dict)


def state_columns(names: list[str], observation: str) -> list[int]:
    """The state numbers an observation reads: all, the joints only (names starting with ``joint``, or all when no
    name does) or none."""
    if observation == "all" or observation == "state":
        return list(range(len(names)))
    joints = [i for i, n in enumerate(names) if n.lower().startswith("joint")]
    return joints or list(range(len(names)))


def build(config: PolicyConfig, action_size: int) -> Policy:
    cameras = 0 if config.observation == "state" else len(config.cameras)
    return Policy(config.method, len(config.state_columns), action_size, cameras, config.chunk, config.image_size)


def save(folder: Path, config: PolicyConfig, net: Policy) -> None:
    from safetensors.torch import save_file

    folder.mkdir(parents=True, exist_ok=True)
    (folder / CONFIG_FILE).write_text(json.dumps({"kind": KIND, **asdict(config)}, indent=2), encoding="utf-8")
    save_file({k: v.contiguous() for k, v in net.state_dict().items()}, str(folder / WEIGHTS_FILE))


class RobotPolicy:
    """Loads a saved policy; ``act`` gives the next action, predicting a new chunk when the last one is used up."""

    def __init__(self, folder: Path) -> None:
        from safetensors.torch import load_file

        raw = json.loads((folder / CONFIG_FILE).read_text(encoding="utf-8"))
        if raw.pop("kind", None) != KIND:
            raise ValueError(f"{folder} holds no robot policy: connect a Learn from demonstrations step")
        self.config = PolicyConfig(**raw)
        self.net = build(self.config, len(self.config.action_mean))
        self.net.load_state_dict(load_file(str(folder / WEIGHTS_FILE)))
        self.net.eval()
        self.queue: list[np.ndarray] = []
        self.generator = torch.Generator().manual_seed(0)

    def reset(self) -> None:
        self.queue = []

    def act(self, state: Any, images: dict[str, np.ndarray], instruction: str) -> list[float]:
        if not self.queue:
            c = self.config
            if c.state_columns:
                s = (np.asarray(state, dtype=np.float32)[c.state_columns] - c.state_mean) / np.asarray(c.state_std)
            else:  # no state numbers: the one constant input it learned with
                s = np.zeros(1, np.float32)
            pictures = [to_tensor(images[name][None]) for name in c.cameras] if c.observation != "state" else []
            words = torch.tensor([instruction_input(instruction, c.method)])
            chunk = self.net.act(torch.from_numpy(s.astype(np.float32))[None], pictures, words, self.generator)[
                0
            ].numpy()
            actions = chunk * np.asarray(c.action_std) + np.asarray(c.action_mean)
            self.queue = list(actions[: c.execute])
        action = self.queue.pop(0)
        low, high = self.config.action_low, self.config.action_high
        if low is not None and high is not None:
            action = np.clip(action, low, high)
        return [float(a) for a in action]


def to_tensor(pictures: np.ndarray) -> torch.Tensor:
    """uint8 pictures (n x H x W x 3) as floats from 0 to 1, n x 3 x H x W."""
    return torch.from_numpy(np.ascontiguousarray(pictures)).permute(0, 3, 1, 2).float() / 255.0
