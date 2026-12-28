"""DQN and PPO, small enough for a CPU, on the plugin's environments; the networks are Model Studio graphs.

Both run for a budget of environment steps and call ``on_episode(total_return, length, finished)`` after each episode
and ``checkpoint(step)`` often (progress, pause and stop). Neither imports the pipeline engine.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from modelwright_rl.policy import Actions, clip_action, flat

OnEpisode = Callable[[float, int, bool], None]
Checkpoint = Callable[[int], None]


@dataclass
class Hyper:
    steps: int = 5000
    learning_rate: float = 1e-3
    gamma: float = 0.99
    seed: int = 0
    max_episode_steps: int = 200


@dataclass
class Trained:
    net: Any  # the policy graph's module
    log_std: list[float] | None = None  # continuous PPO: the spread it samples with


class _Runner:
    """Steps environments made by ``make`` and counts episodes."""

    def __init__(self, make: Callable[[], Any], hyper: Hyper, on_episode: OnEpisode) -> None:
        self.make, self.hyper, self.on_episode = make, hyper, on_episode
        self.episode, self.env = 0, make()
        self.observation = flat(self.env.reset(seed=hyper.seed)[0])
        self.total, self.length = 0.0, 0

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, np.ndarray]:
        """Act; returns (observation, reward, terminated, episode over, next observation)."""
        before = self.observation
        observation, reward, terminated, truncated, _ = self.env.step(action)
        self.total, self.length = self.total + float(reward), self.length + 1
        nxt = flat(observation)
        over = bool(terminated or truncated or self.length >= self.hyper.max_episode_steps)
        if over:
            self.on_episode(self.total, self.length, bool(terminated))
            self.episode += 1
            self.env = self.make()
            self.observation = flat(self.env.reset(seed=self.hyper.seed + self.episode)[0])
            self.total, self.length = 0.0, 0
        else:
            self.observation = nxt
        return before, float(reward), bool(terminated), over, nxt


def dqn(make: Callable[[], Any], net: Any, actions: Actions, hyper: Hyper, on_episode: OnEpisode,
        checkpoint: Checkpoint, batch: int = 64, buffer: int = 10_000, warmup: int = 200,
        target_every: int = 250) -> Trained:  # fmt: skip
    """Deep Q-learning (replay buffer, target network, epsilon-greedy exploration) for discrete actions."""
    import torch

    if actions.kind != "discrete":
        raise ValueError("DQN needs discrete actions; use PPO for continuous ones")
    torch.manual_seed(hyper.seed)
    rng = np.random.default_rng(hyper.seed)
    target = copy.deepcopy(net)
    optimizer = torch.optim.Adam(net.parameters(), lr=hyper.learning_rate)
    runner = _Runner(make, hyper, on_episode)
    size = runner.observation.size
    obs, nxt = np.zeros((buffer, size), np.float32), np.zeros((buffer, size), np.float32)
    act, rew, done = np.zeros(buffer, np.int64), np.zeros(buffer, np.float32), np.zeros(buffer, np.float32)
    explore_for = max(1, hyper.steps // 2)
    for step in range(hyper.steps):
        epsilon = max(0.05, 1.0 - 0.95 * step / explore_for)
        if rng.random() < epsilon:
            action = int(rng.integers(actions.size))
        else:
            with torch.no_grad():
                action = int(net(torch.from_numpy(runner.observation).unsqueeze(0))[0].argmax())
        before, reward, terminated, _, after = runner.step(action)
        i = step % buffer
        obs[i], act[i], rew[i], nxt[i], done[i] = before, action, reward, after, float(terminated)
        if step >= warmup:
            pick = rng.integers(0, min(step + 1, buffer), batch)
            o, a, r, n, d = (torch.from_numpy(x[pick]) for x in (obs, act, rew, nxt, done))
            with torch.no_grad():
                goal = r + hyper.gamma * (1 - d) * target(n).max(dim=1).values
            q = net(o).gather(1, a.unsqueeze(1)).squeeze(1)
            loss = torch.nn.functional.smooth_l1_loss(q, goal)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if step % target_every == 0:
            target.load_state_dict(net.state_dict())
        checkpoint(step + 1)
    return Trained(net)


def ppo(make: Callable[[], Any], net: Any, critic: Any, actions: Actions, hyper: Hyper, on_episode: OnEpisode,
        checkpoint: Checkpoint, rollout: int = 256, epochs: int = 4, minibatch: int = 64, clip: float = 0.2,
        lam: float = 0.95, entropy: float = 0.01) -> Trained:  # fmt: skip
    """Proximal policy optimisation with a separate value network, for discrete or continuous actions."""
    import torch

    torch.manual_seed(hyper.seed)
    continuous = actions.kind == "continuous"
    log_std = torch.nn.Parameter(torch.full((actions.size,), -0.5)) if continuous else None
    params = [*net.parameters(), *critic.parameters(), *([log_std] if log_std is not None else [])]
    optimizer = torch.optim.Adam(params, lr=hyper.learning_rate)
    runner = _Runner(make, hyper, on_episode)

    def distribution(o: Any) -> Any:
        out = net(o)
        if log_std is not None:
            return torch.distributions.Normal(out, log_std.exp())
        return torch.distributions.Categorical(logits=out)

    def log_prob(dist: Any, a: Any) -> Any:
        lp = dist.log_prob(a)
        return lp.sum(-1) if continuous else lp

    step = 0
    while step < hyper.steps:
        n = min(rollout, hyper.steps - step)
        obs, acts, logps, rewards, dones, values = [], [], [], [], [], []
        for _ in range(n):
            o = torch.from_numpy(runner.observation).unsqueeze(0)
            with torch.no_grad():
                dist = distribution(o)
                a = dist.sample()
                logps.append(float(log_prob(dist, a)[0]))
                values.append(float(critic(o)[0, 0]))
            action = clip_action(a[0].numpy(), actions).tolist() if continuous else int(a[0])
            before, reward, terminated, over, _ = runner.step(action)
            obs.append(before)
            acts.append(a[0].numpy() if continuous else int(a[0]))
            rewards.append(reward)
            dones.append((terminated, over))
            step += 1
            checkpoint(step)
        with torch.no_grad():
            last = float(critic(torch.from_numpy(runner.observation).unsqueeze(0))[0, 0])
        advantages, gae = np.zeros(n, np.float32), 0.0
        for t in reversed(range(n)):
            terminated, over = dones[t]
            if terminated:
                following = 0.0
            elif over:  # cut by the step limit: the next state's value is not kept, so take this one's
                following = values[t]
            else:
                following = values[t + 1] if t + 1 < n else last
            delta = rewards[t] + hyper.gamma * following - values[t]
            gae = delta + hyper.gamma * lam * (0.0 if over else gae)
            advantages[t] = gae
        returns = advantages + np.asarray(values, np.float32)
        o_all = torch.from_numpy(np.asarray(obs, np.float32))
        a_all = torch.from_numpy(np.asarray(acts, np.float32 if continuous else np.int64))
        old = torch.tensor(logps)
        adv = torch.from_numpy(advantages)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8) if n > 1 else adv
        ret = torch.from_numpy(returns)
        for _ in range(epochs):
            for idx in torch.randperm(n).split(minibatch):
                dist = distribution(o_all[idx])
                ratio = (log_prob(dist, a_all[idx]) - old[idx]).exp()
                policy_loss = -torch.min(ratio * adv[idx], ratio.clamp(1 - clip, 1 + clip) * adv[idx]).mean()
                value_loss = (critic(o_all[idx])[:, 0] - ret[idx]).pow(2).mean()
                spread = dist.entropy()
                loss = policy_loss + 0.5 * value_loss - entropy * (spread.sum(-1) if continuous else spread).mean()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 0.5)
                optimizer.step()
    return Trained(net, log_std.detach().tolist() if log_std is not None else None)
