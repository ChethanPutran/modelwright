"""The "Learn from demonstrations" stage: imitation learning, a robot policy learned from demonstrations.

It reads a ``demonstrations`` dataset (recorded in simulation or imported from LeRobot) and trains one of the
policies of ``networks.py`` (behaviour cloning, ACT, Diffusion Policy, flow matching) to do what the demonstrations
did, from the pictures, the state and the instruction. The result, a ``robot_policy``, is evaluated in simulation by
"Evaluate robot policy".
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pydantic import BaseModel, Field

from backend.core.engines.datasets import demonstrations as demos
from backend.core.engines.ml.runtime.hooks import RunHooks, TrainingStopped
from backend.core.pipeline.engine.plugin_stages import PluginStage, StageContext, StageInput
from modelwright_robotics import robot_policy
from modelwright_robotics.networks import METHODS, describe, instruction_input
from modelwright_robotics.robot_policy import PolicyConfig, state_columns, to_tensor

MIN_STD = 1e-3


class LearnFromDemonstrationsSettings(BaseModel):
    demonstrations_path: str = ""  # empty: from the step before it
    method: Literal["bc", "act", "diffusion", "flow", "vla"] = "bc"
    observation: Literal["all", "cameras_and_joints", "state"] = "all"
    chunk: int = Field(8, ge=1, le=64, description="actions predicted at once (behaviour cloning: 1)")
    execute: int = Field(4, ge=1, le=64, description="actions of each chunk carried out before looking again")
    epochs: int = Field(30, ge=1, le=1000)
    batch_size: int = Field(64, ge=4, le=1024)
    learning_rate: float = Field(1e-3, gt=0, le=0.1)
    seed: int = Field(0, ge=0, le=2**31 - 1)


class Samples:
    """Every step of every demonstration: its inputs and the chunk of actions that followed it."""

    def __init__(self, folder: Path, meta: demos.DemoMeta, columns: list[int], chunk: int, cameras: list[str],
                 encode: Callable[[str], list[Any]]) -> None:  # fmt: skip
        states, words, targets, masks = [], [], [], []
        pictures: dict[str, list[np.ndarray]] = {c: [] for c in cameras}
        for entry in meta.episodes:
            data = demos.read_episode(folder, entry)
            steps, action = len(data["action"]), data["action"]
            padded = np.concatenate([action, np.repeat(action[-1:], chunk, axis=0)])
            states.append(data["state"][:, columns] if columns else np.zeros((steps, 1), np.float32))
            targets.append(np.stack([padded[t : t + chunk] for t in range(steps)]))
            masks.append(np.stack([(np.arange(chunk) < steps - t).astype(np.float32) for t in range(steps)]))
            words += [encode(entry.instruction)] * steps
            for c in cameras:
                pictures[c].append(data[demos.IMAGE_PREFIX + c])
        self.state = np.concatenate(states).astype(np.float32)
        self.target = np.concatenate(targets).astype(np.float32)
        self.mask = np.concatenate(masks)
        self.words = np.asarray(words, dtype=np.float32)
        self.pictures = {c: np.concatenate(v) for c, v in pictures.items()}

    def __len__(self) -> int:
        return len(self.state)


@dataclass
class Prepared:
    meta: demos.DemoMeta
    data: Samples
    policy: PolicyConfig
    state: torch.Tensor  # normalized
    target: torch.Tensor  # normalized


def prepare(path: str, method: str, observation: str, chunk: int, execute: int,
            encode: Callable[[str], list[Any]]) -> Prepared:  # fmt: skip
    """The demonstrations as samples of ``chunk`` actions, normalized, and the description of the policy to learn."""
    if not path:
        raise ValueError("no demonstrations: connect a Record demonstrations or Import LeRobot dataset step")
    folder = Path(path)
    meta = demos.read_meta(folder)
    if not meta.episodes:
        raise ValueError("the demonstrations hold no episodes")
    cameras = [] if observation == "state" else list(meta.cameras)
    if observation != "state" and not cameras:
        raise ValueError("these demonstrations have no cameras; set Observation to State")
    sizes = {tuple(v) for v in meta.cameras.values()}
    image_size = next(iter(sizes))[0] if sizes else 64
    columns = state_columns(meta.state_names, observation)  # empty when the robot reports no state
    data = Samples(folder, meta, columns, chunk, cameras, encode)
    state_mean, state_std = data.state.mean(0), np.maximum(data.state.std(0), MIN_STD)
    flat_actions = data.target[:, 0]
    action_mean, action_std = flat_actions.mean(0), np.maximum(flat_actions.std(0), MIN_STD)
    policy_config = PolicyConfig(
        method=method, chunk=chunk, execute=min(execute, chunk), observation=observation,
        cameras=cameras, image_size=image_size, state_columns=columns,
        state_mean=state_mean.tolist(), state_std=state_std.tolist(),
        action_mean=action_mean.tolist(), action_std=action_std.tolist(),
        action_low=meta.action.get("low"), action_high=meta.action.get("high"),
        source=meta.source, options=meta.options,
    )  # fmt: skip
    if not columns:  # no state numbers: one constant input
        policy_config.state_columns, policy_config.state_mean, policy_config.state_std = [], [0.0], [1.0]
    state = torch.from_numpy((data.state - state_mean) / state_std)
    return Prepared(meta, data, policy_config, state, torch.from_numpy((data.target - action_mean) / action_std))


def keep_going(hooks: RunHooks) -> None:
    """Waits while the step is paused; raises when it is stopped."""
    while (control := hooks.control()) == "paused":
        time.sleep(0.5)
    if control == "stopped":
        raise TrainingStopped("stopped while learning from demonstrations")


def learn(config: LearnFromDemonstrationsSettings, context: StageContext) -> dict[str, Any]:
    chunk = 1 if config.method == "bc" else config.chunk
    prepared = prepare(config.demonstrations_path, config.method, config.observation, chunk, config.execute,
                       lambda text: instruction_input(text, config.method))  # fmt: skip
    meta, data, policy_config = prepared.meta, prepared.data, prepared.policy
    state, target, cameras = prepared.state, prepared.target, policy_config.cameras
    torch.manual_seed(config.seed)
    net = robot_policy.build(policy_config, target.shape[2])
    optimizer = torch.optim.AdamW(net.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    mask, words = torch.from_numpy(data.mask), torch.from_numpy(data.words)
    generator = torch.Generator().manual_seed(config.seed)
    losses: list[list[float]] = []
    for epoch in range(1, config.epochs + 1):
        total = 0.0
        for idx in torch.randperm(len(data), generator=generator).split(config.batch_size):
            pictures = [to_tensor(data.pictures[c][idx.numpy()]) for c in cameras]
            loss = net.loss(state[idx], pictures, words[idx], target[idx], mask[idx])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(idx)
        losses.append([epoch, total / len(data)])
        keep_going(context.hooks)
        context.hooks.report(100 * epoch / config.epochs, f"Epoch {epoch} of {config.epochs}: loss {losses[-1][1]:.4f}",
                             {"loss": losses[-1][1]})  # fmt: skip
    net.eval()
    policy_config.metrics = {"episodes": len(meta.episodes), "steps": len(data), "final_loss": round(losses[-1][1], 6),
                             "parameters": sum(p.numel() for p in net.parameters())}  # fmt: skip
    out = context.output_dir / robot_policy.KIND
    robot_policy.save(out, policy_config, net)
    return {
        "artifacts": {robot_policy.KIND: str(out)},
        "summary": f"{describe(config.method)}; {len(meta.episodes)} demonstrations ({len(data)} steps), "
        f"loss {losses[-1][1]:.4f}",
        "metrics": policy_config.metrics,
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


def stage() -> PluginStage:
    fields = [
        {"key": "demonstrations_path", "label": "Demonstrations", "type": "artifact", "accept": [demos.KIND],
         "helperText": "Empty: from the step before it"},
        {"key": "method", "label": "Method", "type": "select", "default": "bc",
         "options": [{"value": m, "label": describe(m)} for m in METHODS]},
        {"key": "observation", "label": "Observation", "type": "select", "default": "all",
         "options": [{"value": "all", "label": "Cameras and the whole state"},
                     {"value": "cameras_and_joints", "label": "Cameras and the joints only"},
                     {"value": "state", "label": "The state only (no cameras)"}]},
        {"key": "epochs", "label": "Epochs", "type": "number", "min": 1, "max": 1000, "default": 30},
    ]  # fmt: skip
    advanced = [
        {"key": "chunk", "label": "Actions per chunk", "type": "number", "min": 1, "max": 64, "default": 8},
        {"key": "execute", "label": "Actions carried out per chunk", "type": "number", "min": 1, "max": 64,
         "default": 4},
        {"key": "batch_size", "label": "Batch size", "type": "number", "min": 4, "max": 1024, "default": 64},
        {"key": "learning_rate", "label": "Learning rate", "type": "number", "min": 0.00001, "max": 0.1,
         "step": 0.0001, "default": 0.001},
        {"key": "seed", "label": "Seed", "type": "number", "min": 0, "default": 0},
    ]  # fmt: skip
    return PluginStage(
        id="learn_from_demonstrations",
        name="Learn from demonstrations",
        config=LearnFromDemonstrationsSettings,
        run=learn,
        fields=fields,
        advanced_fields=advanced,
        inputs=[StageInput("demonstrations_path", demos.KIND, True)],
        produces=[robot_policy.KIND],
        color="#7c3aed",
        icon="plugins",
    )
