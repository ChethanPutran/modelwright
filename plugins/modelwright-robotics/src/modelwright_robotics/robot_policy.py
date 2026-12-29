"""A trained robot policy as an artifact (kind ``robot_policy``), and the policy acting step by step.

The folder holds ``config.json`` (the method, the chunk it predicts and how much of it is carried out before it
looks again, the observation it uses, the cameras and picture size, the normalization of states and actions, the
robot or dataset it learned from) and ``weights.safetensors``. A fine-tuned SmolVLA also has ``smolvla.json`` (its
sizes) and ``tokenizer.json``, so it needs no download when it acts.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from modelwright_robotics import smolvla, world_model
from modelwright_robotics.networks import Policy, instruction_input, instruction_vector

KIND = "robot_policy"
CONFIG_FILE, WEIGHTS_FILE = "config.json", "weights.safetensors"
SMOLVLA_FILE = "smolvla.json"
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
    reward_mean: float = 0.0  # of the demonstrations, for a world model
    reward_std: float = 1.0
    base: str = ""  # the pretrained model it was fine-tuned from, with its commit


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


def build_world_model(config: PolicyConfig, action_size: int) -> world_model.WorldModel:
    cameras = 0 if config.observation == "state" else len(config.cameras)
    return world_model.WorldModel(len(config.state_columns), action_size, cameras, config.image_size)


class Planner:
    """A world model with the ``act`` of ``networks.Policy``: every chunk is the best plan it can imagine."""

    def __init__(self, config: PolicyConfig, weights: dict[str, torch.Tensor], action_size: int) -> None:
        self.net, self.horizon = build_world_model(config, action_size), config.chunk
        self.net.load_state_dict(weights)
        self.net.eval()
        mean, std = torch.tensor(config.action_mean), torch.tensor(config.action_std)
        unlimited = torch.full_like(mean, float("inf"))
        self.low = -unlimited if config.action_low is None else (config.action_low - mean) / std
        self.high = unlimited if config.action_high is None else (config.action_high - mean) / std

    def act(self, state: torch.Tensor, images: list[torch.Tensor], words: torch.Tensor,
            generator: torch.Generator | None = None) -> torch.Tensor:  # fmt: skip
        return self.net.plan(state, images, words, self.horizon, self.low, self.high, generator)[None]


def save_smolvla(folder: Path, config: PolicyConfig, net: smolvla.SmolVLA, tokenizer: Path) -> None:
    save(folder, config, net)
    (folder / SMOLVLA_FILE).write_text(net.config.model_dump_json(indent=2), encoding="utf-8")
    shutil.copyfile(tokenizer, folder / smolvla.TOKENIZER_FILE)


class SmolVLAActor:
    """A fine-tuned SmolVLA with the ``act`` of ``networks.Policy``; on a GPU when there is one."""

    def __init__(self, folder: Path, weights: dict[str, torch.Tensor], chunk: int, action_size: int) -> None:
        sizes = smolvla.SmolVLAConfig.model_validate_json((folder / SMOLVLA_FILE).read_text(encoding="utf-8"))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = smolvla.with_weights(sizes, weights).prepare(device)
        self.words = smolvla.Words(folder / smolvla.TOKENIZER_FILE, sizes.tokenizer_max_length)
        self.chunk, self.action_size = chunk, action_size

    def act(self, state: torch.Tensor, images: list[torch.Tensor], words: torch.Tensor,
            generator: torch.Generator | None = None) -> torch.Tensor:  # fmt: skip
        return self.net.act(state, images, words, self.chunk, self.action_size, generator)


def save(folder: Path, config: PolicyConfig, net: torch.nn.Module) -> None:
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
        weights, actions = load_file(str(folder / WEIGHTS_FILE)), len(self.config.action_mean)
        self.net: Policy | SmolVLAActor | Planner
        self.encode: Callable[[str], list[Any]]
        if self.config.method == smolvla.METHOD:
            self.net = SmolVLAActor(folder, weights, self.config.chunk, actions)
            self.encode = self.net.words
        elif self.config.method == world_model.METHOD:
            self.net, self.encode = Planner(self.config, weights, actions), instruction_vector
        else:
            self.net = build(self.config, actions)
            self.net.load_state_dict(weights)
            self.net.eval()
            self.encode = lambda text: instruction_input(text, self.config.method)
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
            words = torch.tensor([self.encode(instruction)])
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
