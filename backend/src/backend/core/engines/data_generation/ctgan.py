"""CTGAN (Xu et al., 2019, "Modeling Tabular Data using Conditional GAN"), written on PyTorch and scikit-learn.

The ``ctgan`` package is not used: it and its ``rdt`` dependency are under the Business Source License (D25 §8.13).

- **Mode-specific normalisation:** each numeric column is fitted with a Bayesian Gaussian mixture; a value becomes the
  one-hot of a mode drawn from its posterior and its offset from that mode's mean in units of four standard deviations.
  Columns with several peaks are then easy for a network to produce. Categories are one-hot.
- **Conditional generator and training-by-sampling:** each step picks a categorical column and one of its categories
  (by log frequency, so rare ones are learned), conditions the generator on it, takes real rows with that category for
  the discriminator, and adds a cross-entropy that makes the generator honour the condition.
- **Networks:** a generator of residual blocks with tanh (offsets) and Gumbel-softmax (one-hots) outputs; a PacGAN
  discriminator (``pac`` rows judged together) trained with the Wasserstein loss and a gradient penalty.

New rows come from conditions drawn with the real category frequencies. Everything is seeded.
"""

from __future__ import annotations

import logging
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from backend.core.engines.data_generation.tabular_synthesis import TableCodec, _python

logger = logging.getLogger(__name__)

MAX_MODES = 10
MODE_WEIGHT = 0.005  # mixture modes lighter than this are dropped
MODE_PRIOR = 0.001  # Dirichlet-process concentration: few modes unless the data has them
MIXTURE_SAMPLE = 20_000  # rows a column's mixture is fitted on (a seeded sample when the table has more)
OFFSET_SCALE = 4.0  # offsets are (value - mean) / (4 * std), mostly inside [-1, 1]
GUMBEL_TAU = 0.2
GRADIENT_PENALTY = 10.0
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-6
BETAS = (0.5, 0.9)
LEAKY_SLOPE = 0.2
DROPOUT = 0.5


@dataclass
class CtganConfig:
    epochs: int = 300
    batch_size: int = 500
    hidden_dim: int = 256  # width of the two generator and two discriminator layers
    embedding_dim: int = 128  # noise size
    pac: int = 10


@dataclass
class _Numeric:
    name: str
    means: np.ndarray
    stds: np.ndarray
    start: int  # offset column; the mode one-hot follows it


@dataclass
class _Categorical:
    name: str
    start: int
    size: int
    cond_start: int  # where its block sits in the condition vector
    log_frequency: np.ndarray  # training: categories picked by log frequency
    frequency: np.ndarray  # sampling: by real frequency


class _Encoding:
    """The table as the network sees it, and back."""

    def __init__(self, frame: pd.DataFrame, codec: TableCodec, seed: int, checkpoint: Callable[[], None]) -> None:
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.mixture import BayesianGaussianMixture

        rng = np.random.default_rng(seed)
        self.numeric: list[_Numeric] = []
        self.categorical: list[_Categorical] = []
        parts: list[np.ndarray] = []
        self.activations: list[tuple[str, int, int]] = []  # ("tanh" | "softmax", start, width)
        start = cond = 0
        for plan in codec.plans:
            checkpoint()
            series = frame[plan.name]
            if plan.kind == "numeric":
                values = pd.to_numeric(series, errors="coerce")
                values = values.fillna(values.median()).to_numpy(dtype=float)
                fit_on = values if len(values) <= MIXTURE_SAMPLE else rng.choice(values, MIXTURE_SAMPLE, replace=False)
                mixture = BayesianGaussianMixture(
                    n_components=min(MAX_MODES, max(1, len(np.unique(fit_on)))),
                    weight_concentration_prior_type="dirichlet_process",
                    weight_concentration_prior=MODE_PRIOR,
                    max_iter=100,
                    random_state=seed,
                )
                with warnings.catch_warnings():  # a mixture with more modes than the data needs stops early
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    mixture.fit(fit_on[:, None])
                keep = mixture.weights_ > MODE_WEIGHT
                if not keep.any():
                    keep[np.argmax(mixture.weights_)] = True
                means = mixture.means_[:, 0][keep]
                stds = np.sqrt(mixture.covariances_.reshape(-1))[keep] + 1e-6
                posterior = mixture.predict_proba(values[:, None])[:, keep] + 1e-12
                posterior /= posterior.sum(axis=1, keepdims=True)
                modes = (posterior.cumsum(axis=1) > rng.random(len(values))[:, None]).argmax(axis=1)
                offsets = np.clip((values - means[modes]) / (OFFSET_SCALE * stds[modes]), -0.99, 0.99)
                one_hot = np.zeros((len(values), len(means)))
                one_hot[np.arange(len(values)), modes] = 1.0
                parts += [offsets[:, None], one_hot]
                self.numeric.append(_Numeric(plan.name, means, stds, start))
                self.activations += [("tanh", start, 1), ("softmax", start + 1, len(means))]
                start += 1 + len(means)
            else:
                index = {c: i for i, c in enumerate(plan.categories)}
                codes = np.array([index.get(_python(v), 0) for v in series.fillna(plan.categories[0])])
                size = len(plan.categories)
                one_hot = np.zeros((len(codes), size))
                one_hot[np.arange(len(codes)), codes] = 1.0
                counts = one_hot.sum(axis=0)
                parts.append(one_hot)
                self.categorical.append(
                    _Categorical(
                        plan.name,
                        start,
                        size,
                        cond,
                        np.log(counts + 1) / np.log(counts + 1).sum(),
                        counts / counts.sum(),
                    )
                )
                self.activations.append(("softmax", start, size))
                start += size
                cond += size
        self.data = np.hstack(parts).astype(np.float32)
        self.width = start
        self.cond_width = cond
        # rows of each category of each categorical column, for training-by-sampling
        self.rows_of = [
            [np.flatnonzero(self.data[:, c.start + k] > 0) for k in range(c.size)] for c in self.categorical
        ]

    def conditions(
        self, count: int, rng: np.random.Generator, training: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(condition vectors, chosen column, chosen category) for ``count`` rows."""
        vectors = np.zeros((count, self.cond_width), dtype=np.float32)
        columns = rng.integers(len(self.categorical), size=count)
        categories = np.zeros(count, dtype=int)
        for column, spec in enumerate(self.categorical):
            rows = np.flatnonzero(columns == column)
            categories[rows] = rng.choice(
                spec.size, size=len(rows), p=spec.log_frequency if training else spec.frequency
            )
            vectors[rows, spec.cond_start + categories[rows]] = 1.0
        return vectors, columns, categories

    def decode(self, output: np.ndarray, codec: TableCodec, rng: np.random.Generator) -> list[dict[str, Any]]:
        numeric: dict[str, np.ndarray] = {}
        categories: dict[str, np.ndarray] = {}
        for spec in self.numeric:
            modes = output[:, spec.start + 1 : spec.start + 1 + len(spec.means)].argmax(axis=1)
            offsets = np.clip(output[:, spec.start], -1, 1)
            numeric[spec.name] = offsets * OFFSET_SCALE * spec.stds[modes] + spec.means[modes]
        for cat in self.categorical:
            categories[cat.name] = output[:, cat.start : cat.start + cat.size].argmax(axis=1)
        return codec.rows(numeric, categories, rng)


class Ctgan:
    def __init__(
        self, codec: TableCodec, encoding: _Encoding, config: CtganConfig, generator: Any, device: str
    ) -> None:
        self.codec = codec
        self.encoding = encoding
        self.config = config
        self.generator = generator
        self.device = device
        self.loss = math.nan  # the generator's last loss
        self.discriminator_loss = math.nan

    @classmethod
    def fit(
        cls,
        frame: pd.DataFrame,
        codec: TableCodec,
        config: CtganConfig,
        seed: int,
        checkpoint: Callable[[], None] = lambda: None,
        progress: Callable[[float, str], None] = lambda fraction, message: None,
    ) -> Ctgan:
        import torch

        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        progress(0.0, "Fitting the column modes")
        encoding = _Encoding(frame, codec, seed, checkpoint)
        pac = config.pac
        batch = max(pac, config.batch_size // pac * pac)
        data = torch.tensor(encoding.data, device=device)
        generator, discriminator = _networks(encoding, config, torch)
        generator, discriminator = generator.to(device), discriminator.to(device)
        g_opt = torch.optim.Adam(generator.parameters(), lr=LEARNING_RATE, betas=BETAS, weight_decay=WEIGHT_DECAY)
        d_opt = torch.optim.Adam(discriminator.parameters(), lr=LEARNING_RATE, betas=BETAS, weight_decay=WEIGHT_DECAY)
        model = cls(codec, encoding, config, generator, device)
        steps = max(1, len(data) // batch)
        for epoch in range(config.epochs):
            checkpoint()
            for _ in range(steps):
                real, fake, raw, cond_fake, cond_real, columns, categories = model._batch(data, batch, rng, torch)
                # discriminator: Wasserstein loss with a gradient penalty
                d_real = discriminator(torch.cat([real, cond_real], dim=1))
                d_fake = discriminator(torch.cat([fake.detach(), cond_fake], dim=1))
                penalty = _gradient_penalty(discriminator, real, fake.detach(), cond_real, pac, torch)
                d_loss = d_fake.mean() - d_real.mean() + penalty
                d_opt.zero_grad(set_to_none=True)
                d_loss.backward()
                d_opt.step()
                # generator: fool the discriminator and produce the asked-for category
                g_loss = -discriminator(torch.cat([fake, cond_fake], dim=1)).mean()
                if encoding.categorical:
                    g_loss = g_loss + model._condition_loss(raw, columns, categories, torch)
                g_opt.zero_grad(set_to_none=True)
                g_loss.backward()
                g_opt.step()
            model.loss, model.discriminator_loss = float(g_loss.detach()), float(d_loss.detach())
            progress((epoch + 1) / config.epochs, f"Fitting CTGAN: epoch {epoch + 1} of {config.epochs}")
        logger.info(
            "CTGAN fitted on %d rows x %d features for %d epochs (G %.3f, D %.3f)",
            len(data),
            encoding.width,
            config.epochs,
            model.loss,
            model.discriminator_loss,
        )
        generator.eval()
        return model

    def _generate(self, cond: Any, torch: Any, generator: Any = None) -> tuple[Any, Any]:
        """(activated rows, raw outputs) for the condition vectors ``cond``."""
        noise = torch.randn((len(cond), self.config.embedding_dim), generator=generator).to(self.device)
        raw = self.generator(torch.cat([noise, cond], dim=1))
        return _activate(raw, self.encoding.activations, torch), raw

    def _batch(self, data: Any, batch: int, rng: np.random.Generator, torch: Any) -> tuple[Any, ...]:
        """Real rows, generated rows and their conditions; with categorical columns, the real rows hold the
        condition's category (training-by-sampling) and are shuffled against the generated ones."""
        enc = self.encoding
        if enc.categorical:
            cond, columns, categories = enc.conditions(batch, rng, training=True)
            order = rng.permutation(batch)
            picks = np.array([rng.choice(enc.rows_of[columns[i]][categories[i]]) for i in order])
            cond_real = torch.tensor(cond[order], device=self.device)
        else:
            cond = np.zeros((batch, 0), dtype=np.float32)
            columns = categories = np.zeros(batch, dtype=int)
            picks = rng.integers(len(data), size=batch)
            cond_real = torch.zeros((batch, 0), device=self.device)
        cond_fake = torch.tensor(cond, device=self.device)
        fake, raw = self._generate(cond_fake, torch)
        real = data[torch.as_tensor(picks, device=self.device)]
        return real, fake, raw, cond_fake, cond_real, columns, categories

    def _condition_loss(self, raw: Any, columns: np.ndarray, categories: np.ndarray, torch: Any) -> Any:
        """Cross-entropy of each generated row's conditioned column against the asked-for category."""
        total = raw.new_zeros(())
        for column, spec in enumerate(self.encoding.categorical):
            rows = np.flatnonzero(columns == column)
            if len(rows):
                logits = raw[torch.as_tensor(rows, device=raw.device), spec.start : spec.start + spec.size]
                target = torch.as_tensor(categories[rows], device=raw.device)
                total = total + torch.nn.functional.cross_entropy(logits, target, reduction="sum")
        return total / len(columns)

    def sample(self, count: int, seed: int) -> list[dict[str, Any]]:
        import torch

        rng = np.random.default_rng(seed)
        generator = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)  # the Gumbel noise of the category outputs
        if self.encoding.categorical:
            cond = self.encoding.conditions(count, rng, training=False)[0]
        else:
            cond = np.zeros((count, 0), dtype=np.float32)
        with torch.no_grad():
            output = self._generate(torch.tensor(cond, device=self.device), torch, generator)[0]
        return self.encoding.decode(output.cpu().numpy(), self.codec, rng)


def _activate(raw: Any, activations: list[tuple[str, int, int]], torch: Any) -> Any:
    parts = []
    for kind, start, width in activations:
        block = raw[:, start : start + width]
        parts.append(torch.tanh(block) if kind == "tanh" else torch.nn.functional.gumbel_softmax(block, tau=GUMBEL_TAU))
    return torch.cat(parts, dim=1)


def _gradient_penalty(discriminator: Any, real: Any, fake: Any, cond: Any, pac: int, torch: Any) -> Any:
    alpha = torch.rand(len(real) // pac, 1, 1, device=real.device).repeat(1, pac, real.shape[1]).view(-1, real.shape[1])
    mixed = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    scores = discriminator(torch.cat([mixed, cond], dim=1))
    (gradients,) = torch.autograd.grad(scores.sum(), mixed, create_graph=True)
    norms = gradients.reshape(-1, pac * real.shape[1]).norm(2, dim=1)
    return GRADIENT_PENALTY * ((norms - 1) ** 2).mean()


def _networks(encoding: _Encoding, config: CtganConfig, torch: Any) -> tuple[Any, Any]:
    nn: Any = torch.nn
    hidden, pac = config.hidden_dim, config.pac

    class Residual(nn.Module):  # type: ignore[misc]
        def __init__(self, width_in: int, width_out: int) -> None:
            super().__init__()
            self.fc = nn.Linear(width_in, width_out)
            self.bn = nn.BatchNorm1d(width_out)

        def forward(self, x: Any) -> Any:
            return torch.cat([torch.relu(self.bn(self.fc(x))), x], dim=1)

    width = config.embedding_dim + encoding.cond_width
    generator = nn.Sequential(
        Residual(width, hidden), Residual(width + hidden, hidden), nn.Linear(width + 2 * hidden, encoding.width)
    )

    class Discriminator(nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            width_in = (encoding.width + encoding.cond_width) * pac
            self.net = nn.Sequential(
                nn.Linear(width_in, hidden),
                nn.LeakyReLU(LEAKY_SLOPE),
                nn.Dropout(DROPOUT),
                nn.Linear(hidden, hidden),
                nn.LeakyReLU(LEAKY_SLOPE),
                nn.Dropout(DROPOUT),
                nn.Linear(hidden, 1),
            )

        def forward(self, x: Any) -> Any:
            return self.net(x.reshape(-1, x.shape[1] * pac))

    return generator, Discriminator()
