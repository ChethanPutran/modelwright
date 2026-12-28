"""The policy networks, our own PyTorch code: an encoder of what the robot sees, feels and is told, and four ways of
turning it into actions.

- ``bc``: behaviour cloning, one action per step from the encoding (mean squared error).
- ``act``: action chunking with transformers (after ACT): the pictures become tokens, a transformer encoder mixes them
  with the state and the instruction, and a decoder with one query per future step predicts a chunk of actions (L1
  loss). The CVAE of the original, which models different ways of doing a task, is left out.
- ``diffusion``: a Diffusion Policy: a chunk of actions is denoised from noise, step by step, by a network
  conditioned on the encoding (DDPM training, deterministic DDIM sampling).
- ``flow``: a flow-matching policy: a network learns the velocity that carries noise to a chunk of actions along
  straight lines, followed in a few Euler steps.
- ``vla``: a small vision-language-action model: the cameras' pictures cut into patches, the instruction's words in
  order and the state are all tokens of one transformer; one query per future step reads a chunk of actions out of
  it. Unlike the others it reads the words as a sentence, not as a bag.

For the others the instruction is a bag of hashed words, so a new phrasing still carries the words it shares ("red",
"block").
"""

from __future__ import annotations

import math
import re
import zlib
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

METHODS = ("bc", "act", "diffusion", "flow", "vla")
WORD_BUCKETS = 64
VOCABULARY, MAX_WORDS, PATCH = 512, 12, 8  # the VLA's hashed word ids (0 pads), words it reads, patch side in pixels
DIFFUSION_STEPS, SAMPLING_STEPS = 100, 10


def instruction_vector(text: str) -> list[float]:
    """Hashed words of an instruction, each counted once."""
    vector = [0.0] * WORD_BUCKETS
    for word in set(re.findall(r"[a-z]+", text.lower())):
        vector[zlib.crc32(word.encode()) % WORD_BUCKETS] = 1.0
    return vector


def word_ids(text: str) -> list[float]:
    """The VLA's input: the first MAX_WORDS words as hashed ids (1 to VOCABULARY - 1), 0 after them."""
    words = re.findall(r"[a-z]+", text.lower())[:MAX_WORDS]
    ids = [float(1 + zlib.crc32(w.encode()) % (VOCABULARY - 1)) for w in words]
    return ids + [0.0] * (MAX_WORDS - len(ids))


def instruction_input(text: str, method: str) -> list[float]:
    return word_ids(text) if method == "vla" else instruction_vector(text)


class Attention(nn.Module):
    """Multi-head scaled dot-product attention."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.query, self.key, self.value = (nn.Linear(width, width) for _ in range(3))
        self.out = nn.Linear(width, width)

    def forward(self, x: Tensor, context: Tensor) -> Tensor:
        b, n, w = x.shape
        h = self.heads

        def split(t: Tensor) -> Tensor:
            return t.reshape(b, -1, h, w // h).transpose(1, 2)

        q, k, v = split(self.query(x)), split(self.key(context)), split(self.value(context))
        weights = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(w // h), dim=-1)
        return self.out((weights @ v).transpose(1, 2).reshape(b, n, w))


class Block(nn.Module):
    """A pre-norm transformer block: self-attention, then (for a decoder) cross-attention, then a feed-forward."""

    def __init__(self, width: int, heads: int, cross: bool = False) -> None:
        super().__init__()
        self.norm1, self.self_attention = nn.LayerNorm(width), Attention(width, heads)
        self.cross = cross
        if cross:
            self.norm2, self.cross_attention = nn.LayerNorm(width), Attention(width, heads)
        self.norm3 = nn.LayerNorm(width)
        self.feed = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x: Tensor, memory: Tensor | None = None) -> Tensor:
        y = self.norm1(x)
        x = x + self.self_attention(y, y)
        if self.cross and memory is not None:
            x = x + self.cross_attention(self.norm2(x), memory)
        return x + self.feed(self.norm3(x))


class Pictures(nn.Module):
    """A small CNN per camera: a picture becomes a grid of feature vectors."""

    def __init__(self, cameras: int, width: int) -> None:
        super().__init__()
        self.nets = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(3, 16, 5, stride=2, padding=2),
                nn.GELU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1),
                nn.GELU(),
                nn.Conv2d(32, width, 3, stride=2, padding=1),
                nn.GELU(),
            )
            for _ in range(cameras)
        )

    def forward(self, images: list[Tensor]) -> list[Tensor]:
        """Each camera's pictures (batch x 3 x H x W, 0 to 1) as tokens (batch x cells x width)."""
        return [net(image).flatten(2).transpose(1, 2) for net, image in zip(self.nets, images, strict=True)]


class Policy(nn.Module):
    """The encoder and the head of ``method``; ``loss`` trains it and ``act`` gives a chunk of normalized actions."""

    def __init__(self, method: str, state_size: int, action_size: int, cameras: int, chunk: int, image_size: int = 64,
                 width: int = 64) -> None:  # fmt: skip
        super().__init__()
        if method not in METHODS:
            raise ValueError(f"no method {method!r}; choose one of {', '.join(METHODS)}")
        self.method, self.chunk, self.action_size = method, chunk, action_size
        self.cameras = cameras
        self.pictures = Pictures(cameras, width) if cameras else None
        self.state = nn.Linear(max(state_size, 1), width)
        if method == "vla":
            self.patches = nn.Conv2d(3, width, PATCH, stride=PATCH)  # every camera's patches, told apart below
            self.camera_embedding = nn.Parameter(torch.randn(1, max(cameras, 1), 1, width) * 0.02)
            cells = math.ceil(image_size / PATCH) ** 2
            self.patch_position = nn.Parameter(torch.randn(1, 1, cells, width) * 0.02)
            self.word_embedding = nn.Embedding(VOCABULARY, width, padding_idx=0)
            self.word_position = nn.Parameter(torch.randn(1, MAX_WORDS, width) * 0.02)
            self.encoder = nn.ModuleList(Block(width, 4) for _ in range(3))
            self.queries = nn.Parameter(torch.randn(1, chunk, width) * 0.02)
            self.decoder = nn.ModuleList(Block(width, 4, cross=True) for _ in range(2))
            self.to_action = nn.Linear(width, action_size)
            return
        self.words = nn.Linear(WORD_BUCKETS, width)
        if method == "act":
            tokens = 2 + cameras * math.ceil(image_size / 8) ** 2  # state, words and each camera's cells
            self.position = nn.Parameter(torch.randn(1, tokens, width) * 0.02)
            self.encoder = nn.ModuleList(Block(width, 4) for _ in range(2))
            self.queries = nn.Parameter(torch.randn(1, chunk, width) * 0.02)
            self.decoder = nn.ModuleList(Block(width, 4, cross=True) for _ in range(2))
            self.to_action = nn.Linear(width, action_size)
            return
        condition = width * (2 + cameras)
        self.condition = nn.Sequential(nn.Linear(condition, 2 * width), nn.GELU(), nn.Linear(2 * width, 2 * width))
        out = action_size * chunk
        if method == "bc":
            self.head = nn.Sequential(nn.GELU(), nn.Linear(2 * width, 2 * width), nn.GELU(), nn.Linear(2 * width, out))
        else:  # diffusion and flow: a network of (noisy chunk, time, condition)
            self.time = nn.Sequential(nn.Linear(32, width), nn.GELU())
            self.head = nn.Sequential(
                nn.Linear(out + width + 2 * width, 4 * width), nn.GELU(),
                nn.Linear(4 * width, 4 * width), nn.GELU(),
                nn.Linear(4 * width, out),
            )  # fmt: skip
            betas = _cosine_betas(DIFFUSION_STEPS)
            self.register_buffer("alpha_bar", torch.cumprod(1 - betas, 0))

    # -- encoding ---------------------------------------------------------------------------------------------------
    def _tokens(self, state: Tensor, images: list[Tensor], words: Tensor) -> Tensor:
        tokens = [self.state(state).unsqueeze(1), self.words(words).unsqueeze(1)]
        if self.pictures is not None:
            tokens += self.pictures(images)
        return torch.cat(tokens, dim=1)

    def _condition(self, state: Tensor, images: list[Tensor], words: Tensor) -> Tensor:
        parts = [self.state(state), self.words(words)]
        if self.pictures is not None:
            parts += [cells.mean(1) for cells in self.pictures(images)]
        return F.gelu(self.condition(torch.cat(parts, dim=1)))

    def _act_chunk(self, state: Tensor, images: list[Tensor], words: Tensor) -> Tensor:
        memory = self._tokens(state, images, words)
        memory = memory + self.position[:, : memory.shape[1]]
        for block in self.encoder:
            memory = block(memory)
        x = self.queries.expand(state.shape[0], -1, -1)
        for block in self.decoder:
            x = block(x, memory)
        return self.to_action(x)

    def _vla_chunk(self, state: Tensor, images: list[Tensor], words: Tensor) -> Tensor:
        ids = words.long()
        tokens = [self.state(state).unsqueeze(1), self.word_embedding(ids) + self.word_position]
        for i, image in enumerate(images):
            cells = self.patches(image).flatten(2).transpose(1, 2)  # batch x patches x width
            tokens.append(cells + self.patch_position[0] + self.camera_embedding[:, i])
        memory = torch.cat(tokens, dim=1)
        for block in self.encoder:
            memory = block(memory)
        x = self.queries.expand(state.shape[0], -1, -1)
        for block in self.decoder:
            x = block(x, memory)
        return self.to_action(x)

    def _denoise(self, noisy: Tensor, t: Tensor, condition: Tensor) -> Tensor:
        b = noisy.shape[0]
        out = self.head(torch.cat([noisy.reshape(b, -1), self.time(_time_features(t)), condition], dim=1))
        return out.reshape(b, self.chunk, self.action_size)

    # -- training and acting ----------------------------------------------------------------------------------------
    def loss(self, state: Tensor, images: list[Tensor], words: Tensor, target: Tensor, mask: Tensor) -> Tensor:
        """``target``: batch x chunk x actions (normalized); ``mask``: batch x chunk, 0 past an episode's end."""
        weight = mask.unsqueeze(-1)
        if self.method in {"act", "vla"}:
            chunk = (
                self._act_chunk(state, images, words) if self.method == "act" else self._vla_chunk(state, images, words)
            )
            return ((chunk - target).abs() * weight).sum() / weight.sum().clamp(min=1)
        condition = self._condition(state, images, words)
        if self.method == "bc":
            predicted = self.head(condition).reshape(target.shape)
            return ((predicted - target) ** 2 * weight).sum() / weight.sum().clamp(min=1)
        noise = torch.randn_like(target)
        if self.method == "diffusion":
            step = torch.randint(0, DIFFUSION_STEPS, (target.shape[0],))
            a = self.alpha_bar[step].view(-1, 1, 1)  # type: ignore[index]
            noisy = a.sqrt() * target + (1 - a).sqrt() * noise
            goal, t = noise, step.float() / DIFFUSION_STEPS
        else:  # flow: from noise (t = 0) to the actions (t = 1)
            t = torch.rand(target.shape[0])
            noisy = (1 - t.view(-1, 1, 1)) * noise + t.view(-1, 1, 1) * target
            goal = target - noise
        predicted = self._denoise(noisy, t, condition)
        return ((predicted - goal) ** 2 * weight).sum() / weight.sum().clamp(min=1)

    @torch.no_grad()
    def act(
        self, state: Tensor, images: list[Tensor], words: Tensor, generator: torch.Generator | None = None
    ) -> Tensor:
        """A chunk of normalized actions: batch x chunk x actions."""
        if self.method == "act":
            return self._act_chunk(state, images, words)
        if self.method == "vla":
            return self._vla_chunk(state, images, words)
        condition = self._condition(state, images, words)
        if self.method == "bc":
            return self.head(condition).reshape(-1, self.chunk, self.action_size)
        x = torch.randn((state.shape[0], self.chunk, self.action_size), generator=generator)
        if self.method == "flow":
            for i in range(SAMPLING_STEPS):
                t = torch.full((state.shape[0],), i / SAMPLING_STEPS)
                x = x + self._denoise(x, t, condition) / SAMPLING_STEPS
            return x
        steps = torch.linspace(DIFFUSION_STEPS - 1, 0, SAMPLING_STEPS).long()
        alpha_bar: Tensor = self.alpha_bar  # type: ignore[assignment]
        for i, step in enumerate(steps):  # DDIM, deterministic
            a = alpha_bar[step]
            noise = self._denoise(x, torch.full((state.shape[0],), float(step) / DIFFUSION_STEPS), condition)
            clean = ((x - (1 - a).sqrt() * noise) / a.sqrt()).clamp(-5, 5)
            a_next = alpha_bar[steps[i + 1]] if i + 1 < len(steps) else torch.tensor(1.0)
            x = a_next.sqrt() * clean + (1 - a_next).sqrt() * noise
        return x


def _cosine_betas(steps: int) -> Tensor:
    s = 0.008
    t = torch.linspace(0, steps, steps + 1) / steps
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    return (1 - f[1:] / f[:-1]).clamp(max=0.999)


def _time_features(t: Tensor) -> Tensor:
    """Sines and cosines of a time from 0 to 1, at 16 frequencies."""
    freqs = torch.exp(torch.linspace(0, math.log(1000), 16))
    angles = t.view(-1, 1) * freqs.view(1, -1)
    return torch.cat([angles.sin(), angles.cos()], dim=1)


def describe(method: str) -> dict[str, Any]:
    return {
        "bc": "Behaviour cloning: one action per step",
        "act": "ACT: a transformer predicts a chunk of actions",
        "diffusion": "Diffusion Policy: a chunk of actions denoised from noise",
        "flow": "Flow matching: a chunk of actions carried from noise along straight lines",
        "vla": "Small VLA: pictures, words and state as tokens of one transformer",
    }[method]
