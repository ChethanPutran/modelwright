"""The "Fine-tune SmolVLA" stage: a published vision-language-action model learns a robot from its demonstrations.

It downloads the weights once (``smolvla.py`` says what they are), keeps the half that sees and reads as published and
trains the half that acts, with the settings its authors used: AdamW at 1e-4, a warm-up and a cosine decay. The result
is a ``robot_policy`` like those of "Learn from demonstrations", evaluated by the same stage.

It is meant for a GPU. On a CPU it works, but every step takes many seconds.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import BaseModel, Field, field_validator

from backend.core.engines.datasets import demonstrations as demos
from backend.core.engines.ml.hub import HUB_PREFIX, parse_ref
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.pipeline.engine.plugin_stages import PluginStage, StageContext, StageInput
from backend.core.platform.config import settings
from modelwright_robotics import robot_policy, smolvla
from modelwright_robotics.imitate import Samples, keep_going, prepare
from modelwright_robotics.robot_policy import to_tensor

PICTURES_AT_ONCE = 32  # through the picture encoder, which needs no gradients
CPU_CACHE_BYTES = 2 * 1024**3  # pictures' tokens kept in memory while training on a CPU
FINAL_RATE = 0.025  # of the learning rate, at the end of the cosine
POINTS = 100  # of the loss chart, and progress reports


class FinetuneSmolVLASettings(BaseModel):
    demonstrations_path: str = ""  # empty: from the step before it
    base_model: str = Field(smolvla.BASE_MODEL, max_length=300)
    observation: Literal["all", "cameras_and_joints"] = "all"
    steps: int = Field(8000, ge=1, le=200_000)
    batch_size: int = Field(16, ge=1, le=256)
    learning_rate: float = Field(1e-4, gt=0, le=0.01)
    chunk: int = Field(16, ge=1, le=100, description="actions predicted at once")
    execute: int = Field(8, ge=1, le=100, description="actions of each chunk carried out before looking again")
    seed: int = Field(0, ge=0, le=2**31 - 1)

    @field_validator("base_model")
    @classmethod
    def _hub_reference(cls, value: str) -> str:
        value = value.strip()
        if parse_ref(value) is None:
            raise ValueError(f"write the pretrained model as {HUB_PREFIX}owner/name")
        return value


class PictureTokens:
    """Each camera's pictures as the model's tokens: all computed once and kept when they fit in the device's memory
    (then a step only trains the half that acts), else computed for each batch."""

    def __init__(self, net: smolvla.SmolVLA, data: Samples, cameras: list[str], hooks: RunHooks) -> None:
        self.net, self.data, self.cameras = net, data, cameras
        self.kept: dict[str, torch.Tensor] = {}
        c = net.config
        cells = (c.image_size // c.patch_size // c.shuffle) ** 2
        size = net.connector.weight.dtype.itemsize
        free = torch.cuda.mem_get_info(net.device)[0] // 2 if net.device.type == "cuda" else CPU_CACHE_BYTES
        if len(cameras) * len(data) * cells * c.width * size > free:
            return
        for i, camera in enumerate(cameras):
            parts = []
            for start in range(0, len(data), PICTURES_AT_ONCE):
                keep_going(hooks)
                parts.append(self._look(camera, torch.arange(start, min(start + PICTURES_AT_ONCE, len(data)))))
                done = (i + min(1.0, (start + PICTURES_AT_ONCE) / len(data))) / len(cameras)
                hooks.report(5 + 15 * done, f"Looking at the pictures of {camera}", {})
            self.kept[camera] = torch.cat(parts)

    def _look(self, camera: str, idx: torch.Tensor) -> torch.Tensor:
        return self.net.picture_tokens(to_tensor(self.data.pictures[camera][idx.numpy()]))

    def __call__(self, idx: torch.Tensor) -> list[torch.Tensor]:
        if self.kept:
            return [self.kept[c][idx.to(self.net.device)] for c in self.cameras]
        return [torch.cat([self._look(c, part) for part in idx.split(PICTURES_AT_ONCE)]) for c in self.cameras]


def rate(step: int, steps: int) -> float:
    """The share of the learning rate at a step: a warm-up over the first tenth (at most 1000), then a cosine."""
    warm = min(1000, max(1, steps // 10))
    if step < warm:
        return (step + 1) / warm
    along = (step - warm) / max(1, steps - warm)
    return FINAL_RATE + (1 - FINAL_RATE) * 0.5 * (1 + math.cos(math.pi * along))


def finetune(config: FinetuneSmolVLASettings, context: StageContext) -> dict[str, Any]:
    hooks = context.hooks
    if not config.demonstrations_path:
        raise ValueError("no demonstrations: connect a Record demonstrations or Import LeRobot dataset step")
    meta = demos.read_meta(Path(config.demonstrations_path))  # a wrong folder fails before the download
    hooks.report(1, "Downloading the pretrained model (about 1 GB, once)", {})
    base = smolvla.download(config.base_model, [smolvla.CONFIG_FILE, smolvla.WEIGHTS_FILE], settings.RUNTIME_PATH)
    tokenizer = (
        smolvla.download(smolvla.TOKENIZER_REPO, [smolvla.TOKENIZER_FILE], settings.RUNTIME_PATH)
        / smolvla.TOKENIZER_FILE
    )
    sizes = smolvla.read_config(base)
    for what, count, most in (("state", len(meta.state_names), sizes.max_state_dim),
                              ("action", int(meta.action.get("size") or 0), sizes.max_action_dim)):  # fmt: skip
        if count > most:
            raise ValueError(f"this robot has {count} {what} numbers; the pretrained model takes at most {most}")
    words = smolvla.Words(tokenizer, sizes.tokenizer_max_length)
    prepared = prepare(config.demonstrations_path, smolvla.METHOD, config.observation, config.chunk, config.execute,
                       words)  # fmt: skip
    data, policy_config = prepared.data, prepared.policy
    policy_config.base = f"{HUB_PREFIX}{base.name.replace('__', '/', 1)}"
    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hooks.report(4, "Loading the model" if device.type == "cuda" else "Loading the model; there is no GPU, so this "
                 "will be slow", {})  # fmt: skip
    net = smolvla.load_published(base).prepare(device)
    pictures = PictureTokens(net, data, policy_config.cameras, hooks)
    said = torch.from_numpy(data.words).long().to(device)
    state, target = prepared.state.float().to(device), prepared.target.float().to(device)
    mask = torch.from_numpy(data.mask).to(device)
    trained = net.trained()
    optimizer = torch.optim.AdamW(trained, lr=config.learning_rate, betas=(0.9, 0.95), weight_decay=1e-10)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: rate(s, config.steps))
    generator = torch.Generator().manual_seed(config.seed)
    order: list[torch.Tensor] = []
    losses: list[list[float]] = []
    every, total, counted = max(1, config.steps // POINTS), 0.0, 0
    for step in range(1, config.steps + 1):
        keep_going(hooks)
        if not order:
            order = list(torch.randperm(len(data), generator=generator).split(config.batch_size))
        idx = order.pop()
        there = idx.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = net.loss(state[there], pictures(idx), said[there], target[there], mask[there])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trained, 10.0)
        optimizer.step()
        schedule.step()
        total, counted = total + loss.item(), counted + 1
        if step % every == 0 or step == config.steps:
            losses.append([step, total / counted])
            total, counted = 0.0, 0
            hooks.report(20 + 78 * step / config.steps, f"Step {step} of {config.steps}: loss {losses[-1][1]:.4f}",
                         {"loss": losses[-1][1]})  # fmt: skip
    policy_config.metrics = {
        "episodes": len(meta.episodes),
        "steps": len(data),
        "final_loss": round(losses[-1][1], 6),
        "parameters": sum(p.numel() for p in net.parameters()),
        "trained_parameters": sum(p.numel() for p in trained),
    }
    out = context.output_dir / robot_policy.KIND
    robot_policy.save_smolvla(out, policy_config, net, tokenizer)
    return {
        "artifacts": {robot_policy.KIND: str(out)},
        "summary": f"SmolVLA fine-tuned for {config.steps} steps on {len(meta.episodes)} demonstrations "
        f"({len(data)} steps), loss {losses[-1][1]:.4f}",
        "metrics": policy_config.metrics,
        "views": [
            {
                "viewer": "chart",
                "title": "Loss",
                "x_label": "Step",
                "y_label": "Loss",
                "series": [{"name": "loss", "points": losses}],
            }
        ],
    }


def stage() -> PluginStage:
    def default(key: str) -> Any:
        return FinetuneSmolVLASettings.model_fields[key].default

    fields = [
        {"key": "demonstrations_path", "label": "Demonstrations", "type": "artifact", "accept": [demos.KIND],
         "helperText": "Empty: from the step before it"},
        {"key": "observation", "label": "Observation", "type": "select", "default": default("observation"),
         "options": [{"value": "all", "label": "Cameras and the whole state"},
                     {"value": "cameras_and_joints", "label": "Cameras and the joints only"}]},
        {"key": "steps", "label": "Training steps", "type": "number", "min": 1, "max": 200_000,
         "default": default("steps"),
         "helperText": "Use a GPU: on a CPU a step takes many seconds. The first run downloads about 1 GB."},
    ]  # fmt: skip
    advanced = [
        {"key": "base_model", "label": "Pretrained model", "type": "text", "default": default("base_model"),
         "helperText": "A SmolVLA on the Hugging Face Hub (the default is published under Apache 2.0)"},
        {"key": "chunk", "label": "Actions per chunk", "type": "number", "min": 1, "max": 100,
         "default": default("chunk")},
        {"key": "execute", "label": "Actions carried out per chunk", "type": "number", "min": 1, "max": 100,
         "default": default("execute")},
        {"key": "batch_size", "label": "Batch size", "type": "number", "min": 1, "max": 256,
         "default": default("batch_size")},
        {"key": "learning_rate", "label": "Learning rate", "type": "number", "min": 0.000001, "max": 0.01,
         "step": 0.00001, "default": default("learning_rate")},
        {"key": "seed", "label": "Seed", "type": "number", "min": 0, "default": default("seed")},
    ]  # fmt: skip
    return PluginStage(
        id="finetune_smolvla",
        name="Fine-tune SmolVLA",
        config=FinetuneSmolVLASettings,
        run=finetune,
        fields=fields,
        advanced_fields=advanced,
        inputs=[StageInput("demonstrations_path", demos.KIND, True)],
        produces=[robot_policy.KIND],
        color="#7c3aed",
        icon="plugins",
    )
