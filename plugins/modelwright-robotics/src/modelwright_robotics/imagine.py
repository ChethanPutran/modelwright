"""The "Learn world model" stage: a robot learns what its actions lead to, and plans with it.

It reads ``demonstrations`` and trains the model of ``world_model.py`` on windows of them: from one look, imagine the
next steps from the actions alone, and compare the state, the reward and the pictures with what happened. Some
demonstrations are kept out of training to measure how far ahead its predictions hold. The result is a
``robot_policy`` that plans, evaluated in simulation by "Evaluate robot policy" like any other.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from PIL import Image
from pydantic import BaseModel, Field
from torch import Tensor
from torch.nn import functional as F

from backend.core.engines.datasets import demonstrations as demos
from backend.core.pipeline.engine.plugin_stages import PluginStage, StageContext, StageInput
from modelwright_robotics import robot_policy, world_model
from modelwright_robotics.imitate import MIN_STD, Prepared, keep_going, prepare
from modelwright_robotics.networks import instruction_vector
from modelwright_robotics.robot_policy import to_tensor

HELD_OUT = 0.1  # of the demonstrations, to measure the predictions on
AHEAD = 30  # steps the predictions are measured over
FILM_SCALE = 4  # pictures of the film are drawn this many times larger


class LearnWorldModelSettings(BaseModel):
    demonstrations_path: str = ""  # empty: from the step before it
    observation: Literal["all", "cameras_and_joints", "state"] = "all"
    epochs: int = Field(20, ge=1, le=1000)
    imagined: int = Field(15, ge=2, le=64, description="steps it imagines ahead while learning")
    horizon: int = Field(12, ge=1, le=64, description="steps it plans ahead when acting")
    execute: int = Field(2, ge=1, le=64, description="planned actions carried out before looking again")
    batch_size: int = Field(64, ge=4, le=1024)
    learning_rate: float = Field(1e-3, gt=0, le=0.1)
    seed: int = Field(0, ge=0, le=2**31 - 1)


class Windows:
    """The demonstrations as windows: where each step's episode ends, and what followed each action."""

    def __init__(self, folder: Path, prepared: Prepared) -> None:
        meta, policy = prepared.meta, prepared.policy
        self.prepared = prepared
        rewards, done, ends, self.starts = [], [], [], []
        at = 0
        for entry in meta.episodes:
            data = demos.read_episode(folder, entry)
            reward = data["reward"]
            done.append(data.get("carried_out", data["action"]))  # what led to the next step
            self.starts.append(at)
            at += len(reward)
            rewards.append(reward)
            ends.append(np.full(len(reward), at))
        flat = np.concatenate(rewards).astype(np.float32)
        self.has_rewards = bool(np.abs(flat).max() > 0)
        policy.reward_mean, policy.reward_std = float(flat.mean()), float(max(flat.std(), MIN_STD))
        self.reward = torch.from_numpy((flat - policy.reward_mean) / policy.reward_std)
        self.ends = torch.from_numpy(np.concatenate(ends))
        mean, std = np.asarray(policy.action_mean, np.float32), np.asarray(policy.action_std, np.float32)
        self.shown = prepared.target[:, 0]
        self.done = torch.from_numpy((np.concatenate(done) - mean) / std)
        self.words = torch.from_numpy(prepared.data.words)

    def batch(self, idx: Tensor, steps: int, generator: torch.Generator) -> dict[str, Any]:
        """Windows of ``steps`` actions from each step in ``idx``; what the action at ``t`` led to is the look at
        ``t + 1``, so an episode's last action, whose outcome was not recorded, has only its reward."""
        p, ends = self.prepared, self.ends[idx]
        rows = idx[:, None] + torch.arange(steps)
        inside, rewarded = rows < ends[:, None] - 1, rows < ends[:, None]
        rows = torch.minimum(rows, ends[:, None] - 1)
        after = torch.minimum(rows + 1, ends[:, None] - 1)
        cameras = p.policy.cameras
        length = inside.sum(1).clamp(min=1)
        drawn_at = (torch.rand(len(idx), generator=generator) * length).long()
        drawn = after[torch.arange(len(idx)), drawn_at]
        return {
            "state": p.state[idx],
            "pictures": [to_tensor(p.data.pictures[c][idx.numpy()]) for c in cameras],
            "words": self.words[idx],
            "actions": self.done[rows],
            "shown": self.shown[rows],
            "next_states": p.state[after],
            "rewards": self.reward[rows][..., None],
            "mask": inside.float(),
            "rewarded": rewarded.float(),
            "drawn_at": drawn_at,
            "drawn": self.small(drawn) if cameras else None,
        }

    def moves(self, learned: int) -> Tensor:
        """How much each state number usually changes by one action, over the first ``learned`` steps."""
        rows = torch.arange(learned)
        rows = rows[rows < self.ends[:learned] - 1]
        state = self.prepared.state
        return (state[rows + 1] - state[rows]).pow(2).mean(0).sqrt().clamp(min=MIN_STD)

    def small(self, rows: Tensor) -> Tensor:
        """Each camera's pictures at the size the model draws: rows x cameras x 3 x DRAWN x DRAWN."""
        p = self.prepared
        side = (world_model.DRAWN, world_model.DRAWN)
        return torch.stack(
            [F.interpolate(to_tensor(p.data.pictures[c][rows.numpy()]), size=side, mode="area")
             for c in p.policy.cameras], dim=1,
        )  # fmt: skip


@torch.no_grad()
def how_far(net: world_model.WorldModel, windows: Windows, episodes: list[int]) -> tuple[list[float], list[float]]:
    """The error of the imagined state, and of supposing that nothing changes, per step ahead (root mean square, in
    standard deviations of the state), over the held-out episodes."""
    starts = [windows.starts[e] for e in episodes]
    idx = torch.cat([torch.arange(s, int(windows.ends[s])) for s in starts])
    batch = windows.batch(idx, AHEAD, torch.Generator().manual_seed(0))
    told = net.told(batch["words"])
    _, states, _ = net.imagine(
        net.look(batch["state"], batch["pictures"], told), batch["state"], batch["actions"], told
    )
    mask = batch["mask"]
    count = mask.sum(0)

    def per_step(guess: Tensor) -> list[float]:
        wrong = ((guess - batch["next_states"]) ** 2).mean(-1) * mask
        return [float(v) for v in (wrong.sum(0) / count.clamp(min=1)).sqrt()[count > 0]]

    return per_step(states), per_step(batch["state"][:, None].expand_as(batch["next_states"]))


@torch.no_grad()
def film(net: world_model.WorldModel, windows: Windows, episode: int, out: Path) -> list[dict[str, Any]]:
    """What happened (above) and what the model imagined from the first look (below), camera by camera."""
    start = windows.starts[episode]
    steps = min(2 * AHEAD, int(windows.ends[start]) - start - 1)
    rows = torch.arange(start, start + steps)
    batch = windows.batch(rows[:1], steps, torch.Generator().manual_seed(0))
    told = net.told(batch["words"])
    look = net.look(batch["state"], batch["pictures"], told)
    latents = net.imagine(look, batch["state"], batch["actions"], told)[0][0]
    assert net.draw is not None  # called only with cameras
    real, drawn = windows.small(rows + 1), net.draw(latents)
    policy = windows.prepared.policy
    done = windows.done[rows].numpy() * np.asarray(policy.action_std) + np.asarray(policy.action_mean)
    actions = [[round(float(a), 4) for a in row] for row in done]
    rewards = [float(r) * policy.reward_std + policy.reward_mean for r in windows.reward[rows]]
    (out / "film").mkdir(parents=True, exist_ok=True)
    frames = []
    for t in range(steps):
        sheet = torch.cat([torch.cat(list(side), dim=2) for side in (real[t], drawn[t])], dim=1)
        picture = Image.fromarray((sheet.permute(1, 2, 0).numpy() * 255).astype(np.uint8))
        name = f"film/{t:03d}.png"
        picture.resize((picture.width * FILM_SCALE, picture.height * FILM_SCALE), Image.Resampling.NEAREST).save(out / name)  # fmt: skip
        frames.append({"frame": name, "action": actions[t], "reward": rewards[t]})
    return frames


def learn(config: LearnWorldModelSettings, context: StageContext) -> dict[str, Any]:
    prepared = prepare(config.demonstrations_path, world_model.METHOD, config.observation, config.horizon,
                       config.execute, instruction_vector)  # fmt: skip
    meta, policy = prepared.meta, prepared.policy
    if len(meta.episodes) < 2:  # noqa: PLR2004 (one to learn from, one to measure on)
        raise ValueError("a world model needs at least two demonstrations: one is kept out to measure its predictions")
    windows = Windows(Path(config.demonstrations_path), prepared)
    held = max(1, round(HELD_OUT * len(meta.episodes)))
    kept_out = list(range(len(meta.episodes) - held, len(meta.episodes)))
    learned = windows.starts[kept_out[0]]  # the held-out episodes are the last ones
    torch.manual_seed(config.seed)
    net = robot_policy.build_world_model(policy, prepared.target.shape[2])
    net.moves.copy_(windows.moves(learned))
    optimizer = torch.optim.AdamW(net.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.epochs, config.learning_rate / 20)
    generator = torch.Generator().manual_seed(config.seed)
    curves: dict[str, list[list[float]]] = {}
    for epoch in range(1, config.epochs + 1):
        totals: dict[str, float] = {}
        for idx in torch.randperm(learned, generator=generator).split(config.batch_size):
            losses = net.losses(**windows.batch(idx, config.imagined, generator))
            optimizer.zero_grad()
            torch.stack(list(losses.values())).sum().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            for name, value in losses.items():
                totals[name] = totals.get(name, 0.0) + value.item() * len(idx) / learned
            keep_going(context.hooks)
        schedule.step()
        for name, total in totals.items():
            curves.setdefault(name, []).append([epoch, total])
        context.hooks.report(95 * epoch / config.epochs, f"Epoch {epoch} of {config.epochs}: loss "
                             f"{sum(totals.values()):.4f}", {"loss": sum(totals.values())})  # fmt: skip
    net.eval()
    unseen = torch.arange(learned, len(prepared.data))
    looks = windows.batch(unseen, 1, generator)
    net.measure(looks["state"], looks["pictures"], looks["words"], looks["actions"][:, 0], looks["rewards"][:, 0, 0])
    model_error, still_error = how_far(net, windows, kept_out)
    if not model_error:
        raise ValueError("the held-out demonstrations are too short to predict anything")
    holds = next((i for i, (m, s) in enumerate(zip(model_error, still_error, strict=True)) if m >= s), len(model_error))
    policy.metrics = {
        "episodes": len(meta.episodes),
        "steps": len(prepared.data),
        "prediction_error": round(model_error[-1], 6),
        "no_change_error": round(still_error[-1], 6),
        "parameters": sum(p.numel() for p in net.parameters()),
    }
    out = context.output_dir / robot_policy.KIND
    robot_policy.save(out, policy, net)
    ahead = len(model_error)
    views: list[dict[str, Any]] = [
        {"viewer": "chart", "title": "How far off its predictions are", "x_label": "Steps ahead",
         "y_label": "Error of the state", "series": [
             {"name": "world model", "points": [[i + 1, v] for i, v in enumerate(model_error)]},
             {"name": "supposing nothing changes", "points": [[i + 1, v] for i, v in enumerate(still_error)]}]},
        {"viewer": "chart", "title": "Loss per epoch", "x_label": "Epoch", "y_label": "Loss",
         "series": [{"name": name, "points": points} for name, points in curves.items()]},
    ]  # fmt: skip
    if policy.cameras and policy.observation != "state":
        frames = film(net, windows, kept_out[0], context.output_dir)
        if frames:
            views.append({"viewer": "episode", "title": "What happened (above) and what it imagined from the first look "
                          "(below)", "steps": frames})  # fmt: skip
    better = f"closer than supposing nothing changes for {holds} of {ahead} steps ahead"
    planning = "" if windows.has_rewards else "; these demonstrations have no rewards, so it follows its habit"
    return {
        "artifacts": {robot_policy.KIND: str(out)},
        "summary": f"World model of {len(meta.episodes)} demonstrations; on the {held} kept out, {better}{planning}",
        "metrics": policy.metrics,
        "views": views,
    }


def stage() -> PluginStage:
    def number(key: str, label: str, low: float, high: float, **more: Any) -> dict[str, Any]:
        default = LearnWorldModelSettings.model_fields[key].default
        return {"key": key, "label": label, "type": "number", "min": low, "max": high, "default": default, **more}

    fields = [
        {"key": "demonstrations_path", "label": "Demonstrations", "type": "artifact", "accept": [demos.KIND],
         "helperText": "Empty: from the step before it"},
        {"key": "observation", "label": "Observation", "type": "select", "default": "all",
         "options": [{"value": "all", "label": "Cameras and the whole state"},
                     {"value": "cameras_and_joints", "label": "Cameras and the joints only"},
                     {"value": "state", "label": "The state only (no cameras)"}]},
        number("epochs", "Epochs", 1, 1000),
        number("horizon", "Steps planned ahead", 1, 64,
               helperText="It imagines many sequences this long and carries out the start of the best"),
    ]  # fmt: skip
    advanced = [
        number("imagined", "Steps imagined while learning", 2, 64),
        number("execute", "Planned actions carried out", 1, 64),
        number("batch_size", "Batch size", 4, 1024),
        number("learning_rate", "Learning rate", 0.00001, 0.1, step=0.0001),
        {"key": "seed", "label": "Seed", "type": "number", "min": 0, "default": 0},
    ]
    return PluginStage(
        id="learn_world_model",
        name="Learn world model",
        config=LearnWorldModelSettings,
        run=learn,
        fields=fields,
        advanced_fields=advanced,
        inputs=[StageInput("demonstrations_path", demos.KIND, True)],
        produces=[robot_policy.KIND],
        color="#7c3aed",
        icon="plugins",
    )
