"""DQN, PPO and SAC, small enough for a CPU, on the plugin's environments, and behaviour cloning and conservative
Q-learning from recorded episodes; the networks are Model Studio graphs.

The online ones (DQN, PPO, SAC) run for a budget of environment steps and call ``on_episode(total_return, length, finished)`` after each episode
and ``checkpoint(step)`` often (progress, pause and stop). None imports the pipeline engine.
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


def sac(make: Callable[[], Any], net: Any, critics: tuple[Any, Any], actions: Actions, hyper: Hyper,
        on_episode: OnEpisode, checkpoint: Checkpoint, batch: int = 64, buffer: int = 20_000, warmup: int = 500,
        tau: float = 0.01) -> Trained:  # fmt: skip
    """Soft actor-critic for continuous actions: twin Q networks (observation and action in), an actor that gives a
    mean and a log spread per action, and an entropy weight tuned toward -(number of actions)."""
    import torch

    if actions.kind != "continuous":
        raise ValueError("SAC needs continuous actions; use DQN or PPO for discrete ones")
    torch.manual_seed(hyper.seed)
    rng = np.random.default_rng(hyper.seed)
    n = actions.size
    low = torch.tensor(-1.0 if actions.low is None else actions.low)
    high = torch.tensor(1.0 if actions.high is None else actions.high)
    q1, q2 = critics
    t1, t2 = copy.deepcopy(q1), copy.deepcopy(q2)
    log_alpha = torch.zeros(1, requires_grad=True)
    actor_opt = torch.optim.Adam(net.parameters(), lr=hyper.learning_rate)
    critic_opt = torch.optim.Adam([*q1.parameters(), *q2.parameters()], lr=hyper.learning_rate)
    alpha_opt = torch.optim.Adam([log_alpha], lr=hyper.learning_rate)

    def sample(o: Any) -> tuple[Any, Any]:
        out = net(o)
        mean, log_std = out[:, :n], out[:, n:].clamp(-5, 2)
        normal = torch.distributions.Normal(mean, log_std.exp())
        raw = normal.rsample()
        unit = torch.tanh(raw)
        logp = (normal.log_prob(raw) - torch.log(1 - unit.pow(2) + 1e-6)).sum(-1)
        return low + (unit + 1) * (high - low) / 2, logp

    def q(critic: Any, o: Any, a: Any) -> Any:
        return critic(torch.cat([o, a], dim=1))[:, 0]

    runner = _Runner(make, hyper, on_episode)
    size = runner.observation.size
    obs, nxt = np.zeros((buffer, size), np.float32), np.zeros((buffer, size), np.float32)
    act, rew, done = np.zeros((buffer, n), np.float32), np.zeros(buffer, np.float32), np.zeros(buffer, np.float32)
    for step in range(hyper.steps):
        if step < warmup:
            action = rng.uniform(float(low), float(high), n).astype(np.float32)
        else:
            with torch.no_grad():
                action = sample(torch.from_numpy(runner.observation).unsqueeze(0))[0][0].numpy()
        before, reward, terminated, _, after = runner.step(action.tolist())
        i = step % buffer
        obs[i], act[i], rew[i], nxt[i], done[i] = before, action, reward, after, float(terminated)
        if step >= warmup:
            pick = rng.integers(0, min(step + 1, buffer), batch)
            o, a, r, nx, d = (torch.from_numpy(x[pick]) for x in (obs, act, rew, nxt, done))
            alpha = log_alpha.exp().detach()
            with torch.no_grad():
                na, nlogp = sample(nx)
                goal = r + hyper.gamma * (1 - d) * (torch.min(q(t1, nx, na), q(t2, nx, na)) - alpha * nlogp)
            critic_loss = (q(q1, o, a) - goal).pow(2).mean() + (q(q2, o, a) - goal).pow(2).mean()
            critic_opt.zero_grad()
            critic_loss.backward()
            critic_opt.step()
            pa, logp = sample(o)
            actor_loss = (alpha * logp - torch.min(q(q1, o, pa), q(q2, o, pa))).mean()
            actor_opt.zero_grad()
            actor_loss.backward()
            actor_opt.step()
            alpha_loss = -(log_alpha * (logp.detach() - n)).mean()
            alpha_opt.zero_grad()
            alpha_loss.backward()
            alpha_opt.step()
            with torch.no_grad():
                for target, source in ((t1, q1), (t2, q2)):
                    for tp, sp in zip(target.parameters(), source.parameters(), strict=True):
                        tp.mul_(1 - tau).add_(tau * sp)
        checkpoint(step + 1)
    return Trained(net)


def behaviour_cloning(net: Any, observations: np.ndarray, taken: np.ndarray, actions: Actions, epochs: int,
                      learning_rate: float, seed: int, on_epoch: Callable[[int, float], None],
                      batch: int = 128) -> Trained:  # fmt: skip
    """Learn to act as the recorded episodes did: classification of the action taken (discrete) or regression onto
    it (continuous), from each step's observation. Needs no environment."""
    import torch

    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
    o_all = torch.from_numpy(observations.astype(np.float32))
    discrete = actions.kind == "discrete"
    a_all = torch.from_numpy(taken.astype(np.int64 if discrete else np.float32))
    for epoch in range(epochs):
        total = 0.0
        for idx in torch.randperm(len(o_all)).split(batch):
            out = net(o_all[idx])
            if discrete:
                loss = torch.nn.functional.cross_entropy(out, a_all[idx])
            else:
                loss = (out - a_all[idx]).pow(2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        on_epoch(epoch + 1, total / len(o_all))
    return Trained(net)


def conservative_q(net: Any, data: dict[str, np.ndarray], actions: Actions, epochs: int, learning_rate: float,
                   gamma: float, alpha: float, seed: int, on_epoch: Callable[[int, float], None], batch: int = 128,
                   tau: float = 0.01) -> Trained:  # fmt: skip
    """Conservative Q-learning (CQL) for discrete actions, from recorded transitions only: Q-learning toward
    ``reward + gamma * max Q_target(next)``, plus ``alpha * (logsumexp Q(s, .) - Q(s, a))``, which pushes down the
    values of actions the data never took. Unlike behaviour cloning it can do better than the episodes it learns from.
    ``data`` holds ``observation``, ``action``, ``reward``, ``next_observation`` and ``done`` arrays."""
    import torch

    if actions.kind != "discrete":
        raise ValueError("CQL here is for discrete actions; use behaviour cloning for continuous ones")
    torch.manual_seed(seed)
    target = copy.deepcopy(net)
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
    o_all, n_all = (torch.from_numpy(data[k].astype(np.float32)) for k in ("observation", "next_observation"))
    a_all = torch.from_numpy(data["action"].astype(np.int64))
    r_all, d_all = (torch.from_numpy(data[k].astype(np.float32)) for k in ("reward", "done"))
    for epoch in range(epochs):
        total = 0.0
        for idx in torch.randperm(len(o_all)).split(batch):
            q = net(o_all[idx])
            taken = q.gather(1, a_all[idx].unsqueeze(1))[:, 0]
            with torch.no_grad():
                goal = r_all[idx] + gamma * (1 - d_all[idx]) * target(n_all[idx]).max(1).values
            loss = (taken - goal).pow(2).mean() + alpha * (torch.logsumexp(q, 1) - taken).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for tp, sp in zip(target.parameters(), net.parameters(), strict=True):
                    tp.mul_(1 - tau).add_(tau * sp)
            total += loss.item() * len(idx)
        on_epoch(epoch + 1, total / len(o_all))
    return Trained(net)
