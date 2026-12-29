"""The training objectives, as functions of log-probabilities and rewards (no model, no data).

Shapes: ``B`` pairs or answers, ``T`` answer tokens. A ``mask`` is 1 on the answer's tokens. "Summed" log-probabilities
are of a whole answer, "mean" ones are per token.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

EPS = 1e-6


def token_logprobs(logits: torch.Tensor, input_ids: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Log-probability of each token given the ones before it, [B, T-1] (the first token has none)."""
    logp = F.log_softmax(logits[:, :-1].float() / temperature, dim=-1)
    return logp.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)


def masked_mean(values: torch.Tensor, mask: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    if dim is None:
        return (values * mask).sum() / mask.sum().clamp(min=1)
    return (values * mask).sum(dim) / mask.sum(dim).clamp(min=1)


# -- preference pairs ---------------------------------------------------------------------------------------------


def dpo_loss(margin: torch.Tensor, ref_margin: torch.Tensor, beta: float) -> torch.Tensor:
    """DPO (arXiv 2305.18290). ``margin``: summed log-probability of the chosen answer minus the rejected one's."""
    return -F.logsigmoid(beta * (margin - ref_margin)).mean()


def ipo_loss(margin: torch.Tensor, ref_margin: torch.Tensor, beta: float) -> torch.Tensor:
    """IPO (arXiv 2310.12036): the margin over the reference is pulled to 1/(2 beta). Margins are of mean ones."""
    return (margin - ref_margin - 1 / (2 * beta)).square().mean()


def simpo_loss(margin: torch.Tensor, beta: float, gamma: float) -> torch.Tensor:
    """SimPO (arXiv 2405.14734): the mean log-probability margin should exceed ``gamma``; no reference model."""
    return -F.logsigmoid(beta * margin - gamma).mean()


def orpo_loss(chosen: torch.Tensor, rejected: torch.Tensor, beta: float) -> torch.Tensor:
    """ORPO (arXiv 2403.07691): the chosen answer's likelihood loss plus an odds-ratio term, on mean ones."""
    chosen_odds = chosen - torch.log1p(-chosen.exp().clamp(max=1 - EPS))
    rejected_odds = rejected - torch.log1p(-rejected.exp().clamp(max=1 - EPS))
    return (-chosen - beta * F.logsigmoid(chosen_odds - rejected_odds)).mean()


def kto_loss(ratio: torch.Tensor, good: torch.Tensor, baseline: torch.Tensor, beta: float) -> torch.Tensor:
    """KTO (arXiv 2402.01306). ``ratio``: summed log-probability minus the reference's; ``good``: which answers are
    desired; ``baseline``: the mean ratio of mismatched answers, an estimate of the KL divergence."""
    sign = torch.where(good, 1.0, -1.0)
    return (1 - torch.sigmoid(sign * beta * (ratio - baseline.clamp(min=0)))).mean()


def reward_pair_loss(chosen: torch.Tensor, rejected: torch.Tensor) -> torch.Tensor:
    """Bradley-Terry: the chosen answer should score higher."""
    return -F.logsigmoid(chosen - rejected).mean()


# -- sampled answers ----------------------------------------------------------------------------------------------


def group_advantages(rewards: torch.Tensor, group: int, method: str) -> torch.Tensor:
    """How much better each answer did than the others of its prompt. ``rewards`` [prompts * group], grouped."""
    grouped = rewards.view(-1, group)
    if method == "rloo":  # the baseline is the mean of the other answers
        return ((grouped - grouped.mean(1, keepdim=True)) * group / (group - 1)).reshape(-1)
    centred = grouped - grouped.mean(1, keepdim=True)
    if method != "dr_grpo":
        centred = centred / (grouped.std(1, unbiased=False, keepdim=True) + EPS)
    return centred.reshape(-1)


def clipped_objective(ratio: torch.Tensor, advantage: torch.Tensor, clip: float) -> torch.Tensor:
    """The pessimistic policy-gradient loss of PPO, per element."""
    return -torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)


def group_loss(
    method: str,
    logp: torch.Tensor,
    old: torch.Tensor,
    mask: torch.Tensor,
    advantage: torch.Tensor,
    clip: float,
    max_tokens: int,
) -> torch.Tensor:
    """The policy loss of GRPO (arXiv 2402.03300), Dr. GRPO (2503.20783), GSPO (2507.18071) and RLOO (2402.14740).
    ``max_tokens``: the longest answer that could be sampled."""
    if method == "rloo":
        return -(advantage * (logp * mask).sum(1)).mean()
    if method == "gspo":  # one ratio for the whole answer: the geometric mean of its tokens' ratios
        return clipped_objective(masked_mean(logp - old, mask, 1).exp(), advantage, clip).mean()
    per_token = clipped_objective((logp - old).exp(), advantage.unsqueeze(1), clip)
    if method == "dr_grpo":  # divided by a constant, so long wrong answers are not favoured
        return ((per_token * mask).sum(1) / max_tokens).mean()
    return masked_mean(per_token, mask, 1).mean()


def reference_kl(logp: torch.Tensor, ref: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-token KL divergence from the reference, estimated on the sampled tokens (never negative)."""
    diff = ref - logp
    return masked_mean(diff.exp() - diff - 1, mask, 1).mean()


def advantages_and_returns(
    rewards: torch.Tensor, values: torch.Tensor, mask: torch.Tensor, lam: float = 0.95
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalised advantage estimation without discount. ``rewards`` and ``values`` are per token [B, T]."""
    advantage = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[:, 0])
    for t in reversed(range(rewards.shape[1])):
        following = values[:, t + 1] * mask[:, t + 1] if t + 1 < rewards.shape[1] else torch.zeros_like(running)
        running = (rewards[:, t] + following - values[:, t] + lam * running) * mask[:, t]
        advantage[:, t] = running
    return advantage, (advantage + values) * mask


def value_loss(
    values: torch.Tensor, old: torch.Tensor, returns: torch.Tensor, mask: torch.Tensor, clip: float
) -> torch.Tensor:
    """PPO's clipped value loss."""
    clipped = old + (values - old).clamp(-clip, clip)
    return 0.5 * masked_mean(torch.maximum((values - returns).square(), (clipped - returns).square()), mask)
