"""In-process federated learning with plain torch: a server and simulated sites on a synthetic classification task.

Each round the server samples a fraction of the sites; each trains a copy of the global model on its own (label-skewed)
data, optionally with a FedProx proximal term; the updates (weights minus global weights) are optionally clipped,
combined by sample-weighted average (FedAvg) and, with differential privacy on, Gaussian noise is added to the
combination. Pause and stop are read between sites and rounds through ``RunHooks.control``.

Differential privacy here is a teaching-grade approximation, not an audited accountant: the noise multiplier is
``sqrt(2 ln(1.25/delta)) * sqrt(rounds) / epsilon`` (the Gaussian mechanism with square-root composition) and the
budget spent after ``t`` rounds is ``epsilon * sqrt(t / rounds)``.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from backend.core.engines.ml.federated.config import FederatedConfig, SiteSpec
from backend.core.engines.ml.runtime.hooks import RunHooks, TrainingStopped

logger = logging.getLogger(__name__)

FEATURES = 8
CLASSES = 3
HIDDEN = 16
LEARNING_RATE = 0.1
BATCH_SIZE = 32
HELD_OUT_FRACTION = 0.2
LABEL_SKEW = 0.5  # Dirichlet concentration of each site's class mix; lower is more uneven
PAUSE_POLL_SECONDS = 0.1
MODEL_LABEL = f"MLP ({FEATURES}-{HIDDEN}-{CLASSES})"


@dataclass
class SiteData:
    """A simulated site's tensors."""

    site_id: str
    name: str
    train_x: Any
    train_y: Any
    test_x: Any
    test_y: Any


@dataclass
class SiteContribution:
    """One site's part in a round."""

    site_id: str
    samples_used: int
    weight: float
    local_loss: float
    update_norm: float
    status: str  # included | excluded


@dataclass
class RoundResult:
    """The global model after a round, and who contributed."""

    round: int
    accuracy: float
    loss: float
    epsilon_spent: float | None
    contributions: list[SiteContribution]


def build_model() -> Any:
    from torch import nn

    return nn.Sequential(nn.Linear(FEATURES, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, CLASSES))


def make_sites(specs: list[SiteSpec], seed: int) -> list[SiteData]:
    """Generate each site's data: Gaussian blobs per class, with a site-specific class mix (non-IID)."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    centres = torch.randn(CLASSES, FEATURES, generator=generator) * 2.0
    sites = []
    for index, spec in enumerate(specs):
        mix = torch.distributions.Dirichlet(torch.full((CLASSES,), LABEL_SKEW)).sample()
        labels = torch.multinomial(mix, spec.local_samples, replacement=True, generator=generator)
        features = centres[labels] + torch.randn(spec.local_samples, FEATURES, generator=generator)
        cut = max(1, int(spec.local_samples * (1 - HELD_OUT_FRACTION)))
        sites.append(
            SiteData(
                site_id=f"site_{index + 1}",
                name=spec.name,
                train_x=features[:cut],
                train_y=labels[:cut],
                test_x=features[cut:],
                test_y=labels[cut:],
            )
        )
    return sites


def noise_multiplier(config: FederatedConfig) -> float:
    dp = config.differential_privacy
    return math.sqrt(2 * math.log(1.25 / dp.delta)) * math.sqrt(config.rounds) / dp.epsilon


def epsilon_spent(config: FederatedConfig, rounds_done: int) -> float | None:
    if not config.differential_privacy.enabled:
        return None
    return config.differential_privacy.epsilon * math.sqrt(min(rounds_done, config.rounds) / config.rounds)


class FederatedSimulation:
    """Server state and the round loop. ``settings`` is read afresh each round so a PATCH takes effect at the next."""

    def __init__(self, sites: list[SiteData], settings: Callable[[], FederatedConfig], seed: int) -> None:
        import torch

        torch.manual_seed(seed)
        self.sites = sites
        self._settings = settings
        self._rng = torch.Generator().manual_seed(seed + 1)
        self.model = build_model()

    def state(self) -> dict[str, Any]:
        return {k: v.detach().clone() for k, v in self.model.state_dict().items()}

    def evaluate(self) -> tuple[float, float]:
        """Accuracy and loss of the global model on every site's held-out split (so weighted by site size)."""
        import torch
        from torch import nn

        x = torch.cat([s.test_x for s in self.sites])
        y = torch.cat([s.test_y for s in self.sites])
        self.model.eval()
        with torch.no_grad():
            logits = self.model(x)
            return float((logits.argmax(1) == y).float().mean()), float(nn.functional.cross_entropy(logits, y))

    def _train_site(self, site: SiteData, global_state: dict[str, Any], config: FederatedConfig) -> tuple[Any, float]:
        import torch
        from torch import nn

        local = build_model()
        local.load_state_dict(global_state)
        global_params = [global_state[name] for name, _ in local.named_parameters()]
        optimiser = torch.optim.SGD(local.parameters(), lr=LEARNING_RATE)
        proximal = config.aggregation == "fedprox"
        loss_value = 0.0
        local.train()
        for _ in range(config.local_epochs):
            order = torch.randperm(len(site.train_x), generator=self._rng)
            for start in range(0, len(order), BATCH_SIZE):
                batch = order[start : start + BATCH_SIZE]
                optimiser.zero_grad()
                loss = nn.functional.cross_entropy(local(site.train_x[batch]), site.train_y[batch])
                if proximal and config.proximal_mu > 0:
                    drift = sum(((p - g) ** 2).sum() for p, g in zip(local.parameters(), global_params, strict=True))
                    loss = loss + (config.proximal_mu / 2) * drift
                torch.autograd.backward(loss)
                optimiser.step()
                loss_value = float(loss.detach())
        return local.state_dict(), loss_value

    def run_round(self, round_number: int, hooks: RunHooks) -> RoundResult:
        """One round: sample sites, train, clip, aggregate, add noise, update the global model, evaluate."""
        import torch

        config = self._settings()
        dp = config.differential_privacy
        count = max(1, math.ceil(config.client_fraction * len(self.sites)))
        chosen = set(torch.randperm(len(self.sites), generator=self._rng)[:count].tolist())
        global_state = self.state()
        deltas: list[dict[str, Any]] = []
        picked: list[tuple[SiteData, float, float]] = []
        for index, site in enumerate(self.sites):
            if index not in chosen:
                continue
            self._checkpoint(hooks)
            local_state, local_loss = self._train_site(site, global_state, config)
            delta = {k: local_state[k].detach() - global_state[k] for k in global_state}
            norm = math.sqrt(sum(float((d**2).sum()) for d in delta.values()))
            if dp.enabled and norm > dp.clip_norm:
                delta = {k: d * (dp.clip_norm / norm) for k, d in delta.items()}
            deltas.append(delta)
            picked.append((site, local_loss, norm))
        total = sum(len(site.train_x) for site, _, _ in picked)
        weights = [len(site.train_x) / total for site, _, _ in picked]
        new_state = {}
        for key, value in global_state.items():
            combined = torch.stack([w * d[key] for w, d in zip(weights, deltas, strict=True)]).sum(dim=0)
            if dp.enabled:
                std = noise_multiplier(config) * dp.clip_norm / len(picked)
                combined = combined + torch.randn(combined.shape, generator=self._rng) * std
            new_state[key] = value + combined
        self.model.load_state_dict(new_state)
        accuracy, loss = self.evaluate()
        by_id = {
            site.site_id: (w, local_loss, norm) for (site, local_loss, norm), w in zip(picked, weights, strict=True)
        }
        contributions = []
        for site in self.sites:
            if site.site_id in by_id:
                w, local_loss, norm = by_id[site.site_id]
                contributions.append(SiteContribution(site.site_id, len(site.train_x), w, local_loss, norm, "included"))
            else:
                contributions.append(SiteContribution(site.site_id, 0, 0.0, 0.0, 0.0, "excluded"))
        return RoundResult(round_number, accuracy, loss, epsilon_spent(config, round_number), contributions)

    @staticmethod
    def _checkpoint(hooks: RunHooks) -> None:
        """Wait while paused; raise when stopped."""
        while True:
            state = hooks.control()
            if state == "stopped":
                raise TrainingStopped("federated job stopped")
            if state != "paused":
                return
            time.sleep(PAUSE_POLL_SECONDS)

    def run(self, start_round: int, hooks: RunHooks, on_round: Callable[[RoundResult], None]) -> None:
        """Run rounds ``start_round + 1`` up to the settings' ``rounds`` (re-read each round); stop raises."""
        round_number = start_round
        while round_number < self._settings().rounds:
            self._checkpoint(hooks)
            round_number += 1
            result = self.run_round(round_number, hooks)
            on_round(result)
            hooks.report(
                None,
                f"Round {round_number}: accuracy {result.accuracy:.3f}",
                {"round": round_number, "accuracy": result.accuracy},
            )
