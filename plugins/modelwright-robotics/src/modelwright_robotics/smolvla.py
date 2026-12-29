"""SmolVLA, the open vision-language-action model of Hugging Face, in our own PyTorch code, to fine-tune and to run.

The published weights (``lerobot/smolvla_base``, Apache 2.0) load into this module without the ``lerobot`` package:

- **What it sees and is told:** each camera's picture goes through a SigLIP encoder (transformers' SmolVLM vision
  model) and becomes 64 tokens; the instruction's tokens and the robot's state follow them. The first 16 layers of
  SmolVLM2's text model read them together. This half stays as published ("frozen").
- **What it does:** a smaller transformer, the action expert, carries noise to a chunk of actions (flow matching). In
  even layers its tokens attend to the prefix and to each other, in odd layers to the prefix only. The expert and the
  projections of states and actions are what fine-tuning trains.

The prefix never looks at the actions, so its keys and values are computed once per look, and the pictures' tokens once
per picture while training. States and actions are padded to 32 numbers, as the published model has them.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from torch import Tensor, nn
from torch.nn import functional as F

METHOD = "smolvla"
BASE_MODEL = "hf://lerobot/smolvla_base"
TOKENIZER_REPO = "hf://HuggingFaceTB/SmolVLM2-500M-Video-Instruct"  # the tokenizer of the published model
CONFIG_FILE, WEIGHTS_FILE, TOKENIZER_FILE = "config.json", "model.safetensors", "tokenizer.json"
ROPE_WAVELENGTH = 10_000
NOISE_ALPHA, TIME_SCALE, TIME_OFFSET = 1.5, 0.999, 0.001  # training times: Beta(1.5, 1), away from 0

# the published names of the parts, and ours
RENAMED = (
    ("model.vlm_with_expert.vlm.model.vision_model.", "vision."),
    ("model.vlm_with_expert.vlm.model.connector.modality_projection.proj.", "connector."),
    ("model.vlm_with_expert.vlm.model.text_model.embed_tokens.", "embed_tokens."),
    ("model.vlm_with_expert.vlm.model.text_model.layers.", "text."),
    ("model.vlm_with_expert.lm_expert.layers.", "expert."),
    ("model.vlm_with_expert.lm_expert.norm.", "expert_norm."),
    ("model.", ""),
)
UNUSED = ("model.vlm_with_expert.vlm.lm_head.", "model.vlm_with_expert.vlm.model.text_model.norm.")
FROZEN = ("vision.", "connector.", "embed_tokens.", "text.")


class SmolVLAError(ValueError):
    """The weights or the robot do not fit this model; the message says why."""


class SmolVLAConfig(BaseModel):
    """The sizes; the first group is read from the published ``config.json``, the second is SmolVLM2-500M's."""

    model_config = ConfigDict(extra="ignore")

    max_state_dim: int = Field(32, ge=1, le=1024)
    max_action_dim: int = Field(32, ge=1, le=1024)
    num_vlm_layers: int = Field(16, ge=1, le=64)
    expert_width_multiplier: float = Field(0.75, gt=0, le=2)
    self_attn_every_n_layers: int = Field(2, ge=1, le=64)
    num_steps: int = Field(10, ge=1, le=100)  # Euler steps from noise to actions
    min_period: float = Field(0.004, gt=0)
    max_period: float = Field(4.0, gt=0)
    tokenizer_max_length: int = Field(48, ge=1, le=512)

    width: int = 960
    heads: int = 15
    key_value_heads: int = 5
    head_size: int = 64
    feed_forward: int = 2560
    vocabulary: int = 49280
    norm_eps: float = 1e-5
    image_size: int = 512
    patch_size: int = 16
    vision_width: int = 768
    vision_layers: int = 12
    vision_heads: int = 12
    vision_feed_forward: int = 3072
    shuffle: int = 4  # a square of 4 x 4 patches becomes one token

    @property
    def expert_width(self) -> int:
        return int(self.width * self.expert_width_multiplier)

    @property
    def expert_feed_forward(self) -> int:
        size = 4 * int(2 * self.expert_width / 3)
        return 256 * math.ceil(size / 256)


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight.float() * y).to(x.dtype)


class Attention(nn.Module):
    """The four projections; which queries meet which keys is the layer's business."""

    def __init__(self, width: int, config: SmolVLAConfig, key_value_input: int) -> None:
        super().__init__()
        self.head_size, self.groups = config.head_size, config.heads // config.key_value_heads
        inner, key_value = config.heads * config.head_size, config.key_value_heads * config.head_size
        self.q_proj = nn.Linear(width, inner, bias=False)
        self.k_proj = nn.Linear(key_value_input, key_value, bias=False)
        self.v_proj = nn.Linear(key_value_input, key_value, bias=False)
        self.o_proj = nn.Linear(inner, width, bias=False)

    def heads(self, x: Tensor) -> Tensor:
        """batch x tokens x (heads * size) as batch x heads x tokens x size."""
        return x.unflatten(-1, (-1, self.head_size)).transpose(1, 2)

    def attend(self, query: Tensor, key: Tensor, value: Tensor, mask: Tensor) -> Tensor:
        """``mask``: batch x queries x keys, true where a query may look."""
        key, value = (t.repeat_interleave(self.groups, dim=1) for t in (key, value))
        out = F.scaled_dot_product_attention(query, key.to(query.dtype), value.to(query.dtype), mask.unsqueeze(1))
        return self.o_proj(out.transpose(1, 2).flatten(2))


class FeedForward(nn.Module):
    def __init__(self, width: int, inner: int) -> None:
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(width, inner, bias=False), nn.Linear(width, inner, bias=False)
        self.down_proj = nn.Linear(inner, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    """A Llama layer; ``key_value_input`` differs from ``width`` in the expert's cross-attention layers."""

    def __init__(self, width: int, inner: int, config: SmolVLAConfig, key_value_input: int | None = None) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(width, config.norm_eps)
        self.self_attn = Attention(width, config, key_value_input or width)
        self.post_attention_layernorm = RMSNorm(width, config.norm_eps)
        self.mlp = FeedForward(width, inner)

    def finish(self, x: Tensor, attended: Tensor) -> Tensor:
        x = x + attended
        return x + self.mlp(self.post_attention_layernorm(x))


class Prefix:
    """What the action expert attends to: the keys and values of every layer, and which tokens are real."""

    def __init__(self, keys: list[Tensor], values: list[Tensor], real: Tensor) -> None:
        self.keys, self.values, self.real = keys, values, real


def rotate(x: Tensor, positions: Tensor) -> Tensor:
    """Rotary position embedding of batch x heads x tokens x size, at ``positions`` (batch x tokens)."""
    half = x.shape[-1] // 2
    scale = ROPE_WAVELENGTH ** (torch.arange(half, dtype=torch.float32, device=x.device) / half)
    angles = (positions[..., None].float() / scale)[:, None]
    sin, cos = angles.sin(), angles.cos()
    a, b = x.float().split(half, dim=-1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1).to(x.dtype)


def fit_pictures(pictures: Tensor, size: int) -> Tensor:
    """Pictures (n x 3 x H x W, 0 to 1) as the encoder takes them: ``size`` squared, padded with black on the left and
    top so nothing is stretched, from -1 to 1."""
    height, width = pictures.shape[-2:]
    if (height, width) != (size, size):
        ratio = max(height, width) / size
        new = (max(1, int(height / ratio)), max(1, int(width / ratio)))
        pictures = F.interpolate(pictures, size=new, mode="bilinear", align_corners=False)
        pictures = F.pad(pictures, (size - new[1], 0, size - new[0], 0), value=0.0)
    return pictures * 2 - 1


class SmolVLA(nn.Module):
    def __init__(self, config: SmolVLAConfig) -> None:
        super().__init__()
        from transformers.models.smolvlm.configuration_smolvlm import SmolVLMVisionConfig
        from transformers.models.smolvlm.modeling_smolvlm import SmolVLMVisionTransformer

        self.config = config
        c = config
        self.vision = SmolVLMVisionTransformer(
            SmolVLMVisionConfig(
                hidden_size=c.vision_width, intermediate_size=c.vision_feed_forward, image_size=c.image_size,
                num_hidden_layers=c.vision_layers, num_attention_heads=c.vision_heads, patch_size=c.patch_size,
            )
        )  # fmt: skip
        self.connector = nn.Linear(c.vision_width * c.shuffle**2, c.width, bias=False)
        self.embed_tokens = nn.Embedding(c.vocabulary, c.width)
        self.text = nn.ModuleList(Layer(c.width, c.feed_forward, c) for _ in range(c.num_vlm_layers))
        key_value = c.key_value_heads * c.head_size
        self.expert = nn.ModuleList(
            Layer(c.expert_width, c.expert_feed_forward, c, None if self._joint(i) else key_value)
            for i in range(c.num_vlm_layers)
        )
        self.expert_norm = RMSNorm(c.expert_width, c.norm_eps)
        self.state_proj = nn.Linear(c.max_state_dim, c.width)
        self.action_in_proj = nn.Linear(c.max_action_dim, c.expert_width)
        self.action_time_mlp_in = nn.Linear(2 * c.expert_width, c.expert_width)
        self.action_time_mlp_out = nn.Linear(c.expert_width, c.expert_width)
        self.action_out_proj = nn.Linear(c.expert_width, c.max_action_dim)
        for name, parameter in self.named_parameters():
            parameter.requires_grad = not name.startswith(FROZEN)

    def _joint(self, layer: int) -> bool:
        """Whether the expert's tokens also see each other in this layer (else only the prefix)."""
        return layer % self.config.self_attn_every_n_layers == 0

    @property
    def device(self) -> torch.device:
        return self.state_proj.weight.device

    def trained(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def prepare(self, device: torch.device) -> SmolVLA:
        """On a GPU the frozen half in half precision, which it is published in; the trained half always in full."""
        half = torch.bfloat16 if device.type == "cuda" else torch.float32
        for name, parameter in self.named_parameters():
            parameter.data = parameter.data.to(half if name.startswith(FROZEN) else torch.float32)
        return self.to(device)

    # -- the prefix -------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def picture_tokens(self, pictures: Tensor) -> Tensor:
        """Pictures (n x 3 x H x W, 0 to 1) as tokens (n x tokens x width)."""
        dtype = self.connector.weight.dtype
        x = self.vision(pixel_values=fit_pictures(pictures.to(self.device), self.config.image_size).to(dtype))
        cells, r = x.last_hidden_state, self.config.shuffle  # n x patches x width
        n, side = cells.shape[0], int(math.sqrt(cells.shape[1]))
        grid = cells.reshape(n, side // r, r, side // r, r, -1).transpose(2, 3)
        return self.connector(grid.flatten(3).flatten(1, 2)) * math.sqrt(self.config.width)

    def prefix(self, pictures: list[Tensor], words: Tensor, state: Tensor) -> Prefix:
        """``pictures``: each camera's tokens; ``words``: token ids, -1 where there is none; ``state``: normalized."""
        batch, dtype = len(state), self.embed_tokens.weight.dtype
        said = self.embed_tokens(words.clamp(min=0)) * math.sqrt(self.config.width)
        felt = self.state_proj(_pad(state, self.config.max_state_dim))[:, None]
        x = torch.cat([*(p.to(dtype) for p in pictures), said, felt.to(dtype)], dim=1)
        seen = sum(p.shape[1] for p in pictures)
        real = torch.cat([words.new_ones(batch, seen) > 0, words >= 0, words.new_ones(batch, 1) > 0], dim=1)
        mask = real[:, None].repeat(1, x.shape[1], 1)
        mask[:, :-1, -1] = False  # only the state looks at the state
        positions = real.cumsum(1) - 1
        keys, values = [], []
        for i, layer in enumerate(self.text):
            attention, y = layer.self_attn, layer.input_layernorm(x)
            key = rotate(attention.heads(attention.k_proj(y)), positions)
            value = attention.heads(attention.v_proj(y))
            keys.append(key)
            values.append(value)
            if i + 1 < len(self.text):  # nothing reads the last layer's output
                query = rotate(attention.heads(attention.q_proj(y)), positions)
                x = layer.finish(x, attention.attend(query, key, value, mask))
        return Prefix(keys, values, real)

    # -- the action expert ------------------------------------------------------------------------------------------
    def velocity(self, prefix: Prefix, noisy: Tensor, time: Tensor) -> Tensor:
        """Which way each noisy action moves at ``time`` (batch; 1 is noise, 0 the actions)."""
        c, (batch, chunk) = self.config, noisy.shape[:2]
        fraction = torch.linspace(0, 1, c.expert_width // 2, dtype=torch.float64, device=noisy.device)
        angles = time.double()[:, None] * 2 * math.pi / (c.min_period * (c.max_period / c.min_period) ** fraction)
        when = torch.cat([angles.sin(), angles.cos()], dim=1).to(noisy.dtype)
        x = torch.cat([self.action_in_proj(noisy), when[:, None].expand(-1, chunk, -1)], dim=2)
        x = self.action_time_mlp_out(F.silu(self.action_time_mlp_in(x)))
        looks = prefix.real[:, None].expand(-1, chunk, -1)
        before = torch.ones(chunk, chunk, dtype=torch.bool, device=x.device).tril().expand(batch, -1, -1)
        own = torch.arange(chunk, device=x.device).expand(batch, -1)
        after = own + prefix.real.sum(1, keepdim=True)
        for i, layer in enumerate(self.expert):
            attention, y = layer.self_attn, layer.input_layernorm(x)
            query = attention.heads(attention.q_proj(y))
            if self._joint(i):
                key = rotate(attention.heads(attention.k_proj(y)), after)
                value = attention.heads(attention.v_proj(y))
                key = torch.cat([prefix.keys[i].to(key.dtype), key], dim=2)
                value = torch.cat([prefix.values[i].to(value.dtype), value], dim=2)
                attended = attention.attend(rotate(query, after), key, value, torch.cat([looks, before], dim=2))
            else:
                flat = attention.k_proj.weight.dtype
                key = attention.heads(attention.k_proj(prefix.keys[i].transpose(1, 2).flatten(2).to(flat)))
                value = attention.heads(attention.v_proj(prefix.values[i].transpose(1, 2).flatten(2).to(flat)))
                attended = attention.attend(rotate(query, own), key, value, looks)
            x = layer.finish(x, attended)
        return self.action_out_proj(self.expert_norm(x).float())

    # -- training and acting ----------------------------------------------------------------------------------------
    def loss(self, state: Tensor, pictures: list[Tensor], words: Tensor, target: Tensor, mask: Tensor,
             noise: Tensor | None = None, time: Tensor | None = None) -> Tensor:  # fmt: skip
        """``pictures``: each camera's tokens; ``target``: batch x chunk x actions (normalized); ``mask``: batch x
        chunk, 0 past an episode's end. The padding of the actions does not count."""
        size, goal = target.shape[2], _pad(target, self.config.max_action_dim)
        noise = torch.randn_like(goal) if noise is None else noise
        if time is None:
            time = torch.rand(len(goal), device=goal.device) ** (1 / NOISE_ALPHA) * TIME_SCALE + TIME_OFFSET
        at = time[:, None, None]
        moved = self.velocity(self.prefix(pictures, words, state), at * noise + (1 - at) * goal, time)
        weight = mask[..., None]
        wrong = ((moved - (noise - goal)) ** 2)[..., :size] * weight
        return wrong.sum() / (weight.sum() * size).clamp(min=1)

    @torch.no_grad()
    def act(self, state: Tensor, pictures: list[Tensor], words: Tensor, chunk: int, actions: int,
            generator: torch.Generator | None = None, noise: Tensor | None = None) -> Tensor:  # fmt: skip
        """A chunk of normalized actions (batch x chunk x actions) from each camera's pictures (0 to 1)."""
        device = self.device
        if noise is None:  # drawn on the CPU, so a seed gives the same actions on every machine
            noise = torch.randn((len(state), chunk, self.config.max_action_dim), generator=generator)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            seen = [self.picture_tokens(p) for p in pictures]
            prefix = self.prefix(seen, words.to(device), state.to(device))
            x, steps = noise.to(device), self.config.num_steps
            for i in range(steps):
                time = torch.full((len(x),), 1 - i / steps, device=device)
                x = x - self.velocity(prefix, x, time).float() / steps
        return x[..., :actions].float().cpu()


def _pad(x: Tensor, size: int) -> Tensor:
    return F.pad(x, (0, size - x.shape[-1]))


class Words:
    """The published model's tokenizer: an instruction as ids, -1 after its end."""

    def __init__(self, file: Path, length: int) -> None:
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(file))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(length)
        self.length = length

    def __call__(self, text: str) -> list[int]:
        ids = self.tokenizer.encode(text.rstrip("\n") + "\n").ids  # it learned with a line end after every task
        return ids + [-1] * (self.length - len(ids))


def read_config(folder: Path) -> SmolVLAConfig:
    try:
        raw = json.loads((folder / CONFIG_FILE).read_text(encoding="utf-8"))
        if raw.get("type") != METHOD:
            raise SmolVLAError(f"this model is of the type {raw.get('type')!r}, not a SmolVLA")
        if (
            raw.get("add_image_special_tokens")
            or raw.get("prefix_length", 0) > 0
            or raw.get("num_expert_layers", 0) > 0
        ):
            raise SmolVLAError("this SmolVLA was built with options that are not supported here")
        return SmolVLAConfig.model_validate(raw)
    except (OSError, AttributeError, json.JSONDecodeError, ValidationError) as exc:
        raise SmolVLAError(f"the model's {CONFIG_FILE} cannot be read: {exc}") from exc


def load_published(folder: Path) -> SmolVLA:
    """The network with the published weights of a downloaded repository."""
    from safetensors.torch import load_file

    config, file = read_config(folder), folder / WEIGHTS_FILE
    if not file.is_file():
        raise SmolVLAError(f"the model has no {WEIGHTS_FILE}")
    return with_weights(config, {_ours(k): v for k, v in load_file(str(file)).items() if not k.startswith(UNUSED)})


def _ours(name: str) -> str:
    for theirs, ours in RENAMED:
        if name.startswith(theirs):
            return ours + name[len(theirs) :]
    return name


def with_weights(config: SmolVLAConfig, weights: dict[str, Tensor]) -> SmolVLA:
    with torch.device("meta"):  # no time spent on random weights that are replaced
        net = SmolVLA(config)
    try:
        net.load_state_dict(weights, assign=True)
    except RuntimeError as exc:
        raise SmolVLAError(f"the weights do not fit a SmolVLA: {str(exc)[:400]}") from exc
    for name, parameter in net.named_parameters():
        parameter.requires_grad = not name.startswith(FROZEN)
    return net.eval()


Download = Callable[[str, Iterable[str]], Path]


def download(reference: str, files: Iterable[str], runtime_path: str | Path) -> Path:
    """The named files of a public Hub repository (``hf://owner/name[@revision]``), kept under ``models/hub``."""
    from functools import partial

    from huggingface_hub import snapshot_download

    from backend.core.engines.ml.hub import parse_ref, pull_model

    ref = parse_ref(reference)
    if ref is None:
        raise SmolVLAError(f"'{reference}' is not a Hub repository: write hf://owner/name")
    only: Any = partial(snapshot_download, allow_patterns=list(files))
    return pull_model(ref, runtime_path, downloader=only).folder
