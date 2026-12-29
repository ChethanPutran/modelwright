"""A world model of a robot, our own PyTorch code: it learns what an action leads to, and acts by imagining.

- **Predict:** an encoder turns what the robot sees, feels and is told into a latent state; a recurrent cell carries
  the latent and the state forward one action at a time, without looking again. Heads read out of every imagined
  latent how the state changes, the reward and each camera's picture, so what the model expects can be drawn next to
  what happened.
- **Plan:** to act, it imagines many sequences of actions from where it is, scores each by the reward it predicts and
  refines the best ones (the cross-entropy method, as PlaNet and TD-MPC do), carries out the first actions and looks
  again. The search is over how to depart from a "habit", a head that copies the demonstrations, and by no more than
  the robot departed from it in them: the predictions hold only near what the model has seen, and a search left free
  finds the places where they are wrong.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from modelwright_robotics.networks import WORD_BUCKETS, Pictures

METHOD = "world_model"
WIDTH = 128
DRAWN = 32  # side of the pictures it draws, in pixels
CANDIDATES, KEPT, ROUNDS = 256, 32, 4  # of the search
REACH = 2.0  # departures from the habit it considers, in their usual sizes
LEAST_SPREAD = 0.1  # of the search, in the same unit


class WorldModel(nn.Module):
    def __init__(self, state_size: int, action_size: int, cameras: int, image_size: int, width: int = WIDTH) -> None:
        super().__init__()
        self.state_size, self.action_size, self.cameras = max(state_size, 1), action_size, cameras
        self.state = nn.Linear(self.state_size, width)
        self.words = nn.Linear(WORD_BUCKETS, width)
        self.pictures = Pictures(cameras, width // 4) if cameras else None
        cells = math.ceil(image_size / 8) ** 2
        self.seen = nn.Linear(cameras * cells * (width // 4), width) if cameras else None
        self.start = nn.Sequential(
            nn.Linear(width * (3 if cameras else 2), 2 * width), nn.GELU(), nn.Linear(2 * width, width), nn.Tanh()
        )
        self.action = nn.Sequential(nn.Linear(action_size + self.state_size + width, width), nn.GELU())
        self.cell = nn.GRUCell(width, width)
        self.change = _head(width, self.state_size)  # of the state by one action, in its usual sizes
        self.moves: Tensor
        self.register_buffer("moves", torch.ones(self.state_size))  # those usual sizes
        self.reward = _head(width + self.state_size, 1)
        self.habit = _head(2 * width, action_size)
        self.usual: Tensor
        self.register_buffer("usual", torch.ones(action_size))  # how far the robot departed from the habit
        self.doubt: Tensor
        self.register_buffer("doubt", torch.zeros(()))  # how far off the predicted reward of a step is
        self.draw = Drawing(width, cameras) if cameras else None

    def told(self, words: Tensor) -> Tensor:
        return F.gelu(self.words(words))

    def look(self, state: Tensor, pictures: list[Tensor], told: Tensor) -> Tensor:
        """The latent of what it senses now."""
        parts = [F.gelu(self.state(state)), told]
        if self.pictures is not None and self.seen is not None:
            parts.append(F.gelu(self.seen(torch.cat([c.flatten(1) for c in self.pictures(pictures)], dim=1))))
        return self.start(torch.cat(parts, dim=1))

    def step(self, latent: Tensor, state: Tensor, action: Tensor, told: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """What the action leads to: the latent, the state and the reward."""
        latent = self.cell(self.action(torch.cat([action, state, told], dim=1)), latent)
        change = self.change(latent)
        return latent, state + change * self.moves, self.reward(torch.cat([latent, change], dim=1))

    def act_by_habit(self, latent: Tensor, told: Tensor) -> Tensor:
        return self.habit(torch.cat([latent, told], dim=1))

    def imagine(self, latent: Tensor, state: Tensor, actions: Tensor, told: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """The latents, states and rewards after each action (batch x steps x size), without looking again."""
        out = []
        for t in range(actions.shape[1]):
            latent, state, reward = self.step(latent, state, actions[:, t], told)
            out.append((latent, state, reward))
        latents, states, rewards = zip(*out, strict=True)
        return torch.stack(latents, dim=1), torch.stack(states, dim=1), torch.stack(rewards, dim=1)

    def losses(self, state: Tensor, pictures: list[Tensor], words: Tensor, actions: Tensor, shown: Tensor,
               next_states: Tensor, rewards: Tensor, mask: Tensor, rewarded: Tensor, drawn_at: Tensor,
               drawn: Tensor | None) -> dict[str, Tensor]:  # fmt: skip
        """``actions`` (what the robot did), ``shown`` (what it was shown to do, for the habit), ``next_states`` and ``rewards`` are normalized (batch x steps x size); ``drawn``: the pictures
        (batch x cameras x 3 x DRAWN x DRAWN) after the action ``drawn_at`` of each sample. An episode's last action
        has a reward but no picture or state after it, so ``mask`` leaves it out and ``rewarded`` does not."""
        told = self.told(words)
        first = self.look(state, pictures, told)
        latents, states, paid_out = self.imagine(first, state, actions, told)
        weight, paid = mask.unsqueeze(-1), rewarded.unsqueeze(-1)
        count, paid_count = weight.sum().clamp(min=1), paid.sum().clamp(min=1)
        before = torch.cat([first[:, None], latents[:, :-1]], dim=1)  # what it knew when it chose each action
        told_each = told[:, None].expand(-1, actions.shape[1], -1)
        habit = self.habit(torch.cat([before, told_each], dim=2))

        def moved(after: Tensor) -> Tensor:  # by each action, in the usual sizes of a change
            return torch.diff(after, dim=1, prepend=state[:, None]) / self.moves

        def error(wrong: Tensor) -> Tensor:
            return ((wrong**2).mean(-1, keepdim=True) * weight).sum() / count

        out = {
            "state": error(states - next_states),
            "change": error(moved(states) - moved(next_states)),
            "reward": ((paid_out - rewards) ** 2 * paid).sum() / paid_count,
            "habit": (((habit - shown) ** 2).mean(-1, keepdim=True) * paid).sum() / paid_count,
        }
        if self.draw is not None and drawn is not None:
            at = latents[torch.arange(len(latents), device=latents.device), drawn_at]
            out["pictures"] = F.mse_loss(self.draw(at), drawn)
        return out

    @torch.no_grad()
    def measure(self, state: Tensor, pictures: list[Tensor], words: Tensor, actions: Tensor, rewards: Tensor) -> None:
        """Sets ``usual`` and ``doubt`` from what the robot did (n x actions) and got (n) after each look."""
        told = self.told(words)
        latent = self.look(state, pictures, told)
        self.usual.copy_((actions - self.act_by_habit(latent, told)).pow(2).mean(0).sqrt())
        self.doubt.copy_((self.step(latent, state, actions, told)[2][:, 0] - rewards).pow(2).mean().sqrt())

    @torch.no_grad()
    def plan(self, state: Tensor, pictures: list[Tensor], words: Tensor, steps: int, low: Tensor, high: Tensor,
             generator: torch.Generator | None = None) -> Tensor:  # fmt: skip
        """The best sequence of normalized actions it can imagine from here: steps x actions."""
        told = self.told(words)
        here = self.look(state, pictures, told).expand(CANDIDATES, -1)
        told = told.expand(CANDIDATES, -1)
        middle = torch.zeros(steps, self.action_size)
        spread, plan = torch.ones_like(middle), middle
        for _ in range(ROUNDS):
            departures = middle + spread * torch.randn((CANDIDATES, *middle.shape), generator=generator)
            departures[0] = middle  # the first round starts with the habit itself
            departures = departures.clamp(-REACH, REACH)
            latent, now, value, actions = here, state.expand(CANDIDATES, -1), torch.zeros(CANDIDATES), []
            for t in range(steps):
                action = self.act_by_habit(latent, told) + departures[:, t] * self.usual
                actions.append(torch.minimum(torch.maximum(action, low), high))
                latent, now, reward = self.step(latent, now, actions[-1], told)
                # a departure has to pay for the doubt it adds: where nothing pays, the habit wins
                value = value + reward[:, 0] - self.doubt * departures[:, t].pow(2).mean(1)
            top = value.topk(KEPT).indices
            middle = departures[top].mean(0)
            spread = departures[top].std(0).clamp(min=LEAST_SPREAD)
            plan = torch.stack([a[top].mean(0) for a in actions])  # the best single one is often the luckiest
        return plan


class Drawing(nn.Module):
    """Every camera's picture out of a latent."""

    def __init__(self, width: int, cameras: int) -> None:
        super().__init__()
        self.cameras = cameras
        self.start = nn.Linear(width, 64 * 4 * 4)
        self.up = nn.Sequential(
            nn.ConvTranspose2d(64, 48, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose2d(48, 32, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose2d(32, 3 * cameras, 4, stride=2, padding=1),
        )  # fmt: skip

    def forward(self, latent: Tensor) -> Tensor:
        """batch x cameras x 3 x DRAWN x DRAWN, 0 to 1."""
        x = self.up(F.gelu(self.start(latent)).unflatten(1, (64, 4, 4)))
        return torch.sigmoid(x).unflatten(1, (self.cameras, 3))


def _head(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, WIDTH), nn.GELU(), nn.Linear(WIDTH, outputs))
