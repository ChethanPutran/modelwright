"""Synthesisers fitted to a real table (D25 §8.13): a Gaussian copula (numpy and scipy) and a TVAE (PyTorch).

Both learn one table and then draw new rows that keep its column distributions and relations. They share a
``TableCodec`` that decides which columns are numeric or categorical, skips ids and free text, and maps values back to
the table's own types. Everything is seeded: the same table, settings and seed give the same rows (on one machine).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from backend.core.engines.data_generation.records import GeneratorError

logger = logging.getLogger(__name__)

NUMERIC_SHARE = 0.95  # a column is numeric when this share of its present values parse as numbers
MAX_DISCRETE = 10  # a whole-number column with at most this many distinct values is a category (flags, ratings)
MAX_CATEGORIES = 200  # more distinct values than this make a non-numeric column an id or free text: it is skipped
ID_SHARE = 0.9  # so does a non-numeric column whose values are this share distinct (once there are MIN_ROWS rows)
FREE_TEXT_LENGTH = 30  # strings averaging more than this many characters are skipped
MISSING = "__missing__"
MIN_ROWS = 20
CORRELATION_RIDGE = 1e-6
QUANTILE_EDGE = 1e-6


@dataclass
class ColumnPlan:
    name: str
    kind: str  # "numeric" or "categorical"
    is_int: bool = False
    low: float = 0.0
    high: float = 0.0
    mean: float = 0.0
    std: float = 1.0
    missing_share: float = 0.0
    values: np.ndarray | None = None  # numeric: the sorted observed values (quantiles of the copula)
    categories: list[Any] = field(default_factory=list)  # categorical: original values, most frequent first
    probabilities: np.ndarray | None = None


def plan_columns(frame: pd.DataFrame, columns: list[str]) -> tuple[list[str], dict[str, str]]:
    """The columns of ``columns`` that can be synthesised and why the others are skipped (``{name: reason}``)."""
    usable: list[str] = []
    skipped: dict[str, str] = {}
    for name in columns:
        present = frame[name].dropna()
        if present.empty:
            skipped[name] = "no values"
            continue
        numbers = pd.to_numeric(present, errors="coerce")
        if numbers.notna().mean() >= NUMERIC_SHARE and not pd.api.types.is_bool_dtype(frame[name]):
            usable.append(name)
        elif present.nunique() > MAX_CATEGORIES or (
            len(present) >= MIN_ROWS and present.nunique() >= ID_SHARE * len(present)
        ):
            skipped[name] = "id or free text (almost every value is different)"
        elif present.astype(str).str.len().mean() > FREE_TEXT_LENGTH:
            skipped[name] = "free text"
        else:
            usable.append(name)
    return usable, skipped


def _python(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


class TableCodec:
    """What was learned of each column and how to turn model output back into values."""

    def __init__(self, plans: list[ColumnPlan]) -> None:
        self.plans = plans

    @classmethod
    def fit(cls, frame: pd.DataFrame, columns: list[str]) -> TableCodec:
        plans = []
        for name in columns:
            series = frame[name]
            present = series.dropna()
            numbers = pd.to_numeric(present, errors="coerce")
            plan = ColumnPlan(name, "categorical", missing_share=float(series.isna().mean()))
            whole = bool(numbers.notna().all() and (numbers == numbers.round()).all())
            numeric = (
                numbers.notna().mean() >= NUMERIC_SHARE
                and not pd.api.types.is_bool_dtype(series)
                and not (whole and numbers.nunique() <= MAX_DISCRETE)
            )
            if numeric:
                values = numbers.dropna().to_numpy(dtype=float)
                plan.kind = "numeric"
                plan.is_int = whole
                plan.values = np.sort(values)
                plan.low, plan.high = float(values.min()), float(values.max())
                plan.mean, plan.std = float(values.mean()), float(values.std()) or 1.0
            else:
                counts = present.value_counts()
                plan.categories = [_python(c) for c in counts.index]
                plan.probabilities = counts.to_numpy(dtype=float) / counts.sum()
            plans.append(plan)
        return cls(plans)

    # --- decoding -------------------------------------------------------------------------------------------------

    def _numeric_value(self, plan: ColumnPlan, value: float) -> Any:
        value = min(max(value, plan.low), plan.high)
        return round(value) if plan.is_int else round(float(value), 6)

    def rows(
        self, numeric: dict[str, np.ndarray], categories: dict[str, np.ndarray], rng: np.random.Generator
    ) -> list[dict[str, Any]]:
        """Rows (dicts) from numeric values and category indexes per column; some values are blanked in proportion to
        how often the real column was missing."""
        count = len(next(iter({**numeric, **categories}.values())))
        blanks = {p.name: rng.random(count) < p.missing_share for p in self.plans}
        out: list[dict[str, Any]] = []
        for i in range(count):
            row: dict[str, Any] = {}
            for plan in self.plans:
                if blanks[plan.name][i]:
                    row[plan.name] = None
                elif plan.kind == "numeric":
                    row[plan.name] = self._numeric_value(plan, float(numeric[plan.name][i]))
                else:
                    row[plan.name] = plan.categories[int(categories[plan.name][i])]
            out.append(row)
        return out


# --- Gaussian copula ----------------------------------------------------------------------------------------------


def _normal_scores(u: np.ndarray) -> np.ndarray:
    from scipy.stats import norm

    return np.asarray(norm.ppf(np.clip(u, QUANTILE_EDGE, 1 - QUANTILE_EDGE)), dtype=float)


class GaussianCopula:
    """Each column keeps its own distribution; the dependence between columns is one correlation matrix of their
    normal scores (categories take a random point inside their share of the unit interval)."""

    def __init__(self, codec: TableCodec, correlation: np.ndarray) -> None:
        self.codec = codec
        self.correlation = correlation

    @classmethod
    def fit(
        cls, frame: pd.DataFrame, codec: TableCodec, seed: int, checkpoint: Callable[[], None] = lambda: None
    ) -> GaussianCopula:
        from scipy.stats import rankdata

        rng = np.random.default_rng(seed)
        scores = []
        for plan in codec.plans:
            checkpoint()
            series = frame[plan.name]
            if plan.kind == "numeric":
                numbers = pd.to_numeric(series, errors="coerce")
                numbers = numbers.fillna(numbers.median()).to_numpy(dtype=float)
                u = (rankdata(numbers) - 0.5) / len(numbers)
            else:
                index = {c: i for i, c in enumerate(plan.categories)}
                codes = np.array([index.get(_python(v), len(index) - 1) for v in series.fillna(plan.categories[0])])
                assert plan.probabilities is not None
                upper = np.cumsum(plan.probabilities)
                lower = upper - plan.probabilities
                u = lower[codes] + rng.random(len(codes)) * (upper[codes] - lower[codes])
            scores.append(_normal_scores(u))
        matrix = np.corrcoef(np.vstack(scores)) if len(scores) > 1 else np.ones((1, 1))
        matrix = np.nan_to_num(matrix, nan=0.0)
        np.fill_diagonal(matrix, 1.0)
        values, vectors = np.linalg.eigh(matrix)  # keep it a valid correlation matrix
        matrix = (vectors * np.clip(values, CORRELATION_RIDGE, None)) @ vectors.T
        scale = np.sqrt(np.diag(matrix))
        return cls(codec, matrix / np.outer(scale, scale))

    def sample(self, count: int, seed: int) -> list[dict[str, Any]]:
        from scipy.stats import norm

        rng = np.random.default_rng(seed)
        z = rng.multivariate_normal(np.zeros(len(self.codec.plans)), self.correlation, size=count, method="cholesky")
        u = norm.cdf(z)
        numeric: dict[str, np.ndarray] = {}
        categories: dict[str, np.ndarray] = {}
        for j, plan in enumerate(self.codec.plans):
            if plan.kind == "numeric":
                assert plan.values is not None
                numeric[plan.name] = np.quantile(plan.values, u[:, j])
            else:
                assert plan.probabilities is not None
                categories[plan.name] = np.minimum(
                    np.searchsorted(np.cumsum(plan.probabilities), u[:, j]), len(plan.categories) - 1
                )
        return self.codec.rows(numeric, categories, rng)


# --- TVAE ---------------------------------------------------------------------------------------------------------


@dataclass
class TvaeConfig:
    epochs: int = 100
    batch_size: int = 500
    hidden_dim: int = 128
    latent_dim: int = 32
    learning_rate: float = 1e-3


class Tvae:
    """A variational autoencoder over the table: numeric columns standardised, categories one-hot. New rows come from
    decoding draws of the latent prior; categories are sampled from the decoder's probabilities."""

    def __init__(
        self,
        codec: TableCodec,
        config: TvaeConfig,
        model: Any,
        device: str,
        loss: float,
        layout: list[tuple[str, int, int]],
    ) -> None:
        self.codec = codec
        self.layout = layout
        self.config = config
        self.model = model
        self.device = device
        self.loss = loss

    @staticmethod
    def _matrix(frame: pd.DataFrame, codec: TableCodec) -> tuple[np.ndarray, list[tuple[str, int, int]]]:
        parts: list[np.ndarray] = []
        layout: list[tuple[str, int, int]] = []  # (column, start, width); width 1 is a numeric column
        start = 0
        for plan in codec.plans:
            series = frame[plan.name]
            if plan.kind == "numeric":
                numbers = pd.to_numeric(series, errors="coerce")
                numbers = numbers.fillna(numbers.median()).to_numpy(dtype=float)
                parts.append(((numbers - plan.mean) / plan.std)[:, None])
                layout.append((plan.name, start, 1))
                start += 1
            else:
                index = {c: i for i, c in enumerate(plan.categories)}
                codes = np.array([index.get(_python(v), 0) for v in series.fillna(plan.categories[0])])
                one_hot = np.zeros((len(codes), len(plan.categories)))
                one_hot[np.arange(len(codes)), codes] = 1.0
                parts.append(one_hot)
                layout.append((plan.name, start, len(plan.categories)))
                start += len(plan.categories)
        return np.hstack(parts), layout

    @classmethod
    def fit(
        cls,
        frame: pd.DataFrame,
        codec: TableCodec,
        config: TvaeConfig,
        seed: int,
        checkpoint: Callable[[], None] = lambda: None,
        progress: Callable[[float, str], None] = lambda fraction, message: None,
    ) -> Tvae:
        import torch

        torch.manual_seed(seed)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        data_np, layout = cls._matrix(frame, codec)
        data = torch.tensor(data_np, dtype=torch.float32, device=device)
        width = data.shape[1]
        model = _build(width, config, torch).to(device)
        optimiser = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        generator = torch.Generator().manual_seed(seed)
        loss_value = math.nan
        for epoch in range(config.epochs):
            checkpoint()
            order = torch.randperm(len(data), generator=generator).to(device)
            total = 0.0
            for start in range(0, len(data), config.batch_size):
                batch = data[order[start : start + config.batch_size]]
                reconstruction, mu, logvar = model(batch)
                loss = _loss(batch, reconstruction, mu, logvar, layout, torch)
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                total += float(loss.detach()) * len(batch)
            loss_value = total / len(data)
            progress((epoch + 1) / config.epochs, f"Fitting the table model: epoch {epoch + 1} of {config.epochs}")
        logger.info(
            "TVAE fitted on %d rows x %d features for %d epochs, loss %.4f", len(data), width, config.epochs, loss_value
        )
        model.eval()
        return cls(codec, config, model, device, loss_value, layout)

    def sample(self, count: int, seed: int) -> list[dict[str, Any]]:
        import torch

        generator = torch.Generator().manual_seed(seed)
        rng = np.random.default_rng(seed)
        numeric: dict[str, np.ndarray] = {}
        categories: dict[str, np.ndarray] = {}
        with torch.no_grad():
            z = torch.randn((count, self.config.latent_dim), generator=generator).to(self.device)
            output = self.model.decode(z)
            for plan, (_, start, size) in zip(self.codec.plans, self.layout, strict=True):
                if plan.kind == "numeric":
                    numeric[plan.name] = output[:, start].cpu().numpy().astype(float) * plan.std + plan.mean
                else:
                    probabilities = torch.softmax(output[:, start : start + size], dim=1).cpu()
                    categories[plan.name] = torch.multinomial(probabilities, 1, generator=generator)[:, 0].numpy()
        return self.codec.rows(numeric, categories, rng)


def _build(width: int, config: TvaeConfig, torch: Any) -> Any:
    nn: Any = torch.nn

    class Net(nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            hidden = config.hidden_dim
            self.encoder = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
            self.mu = nn.Linear(hidden, config.latent_dim)
            self.logvar = nn.Linear(hidden, config.latent_dim)
            self.decoder = nn.Sequential(
                nn.Linear(config.latent_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, width),
            )

        def decode(self, z: Any) -> Any:
            return self.decoder(z)

        def forward(self, x: Any) -> tuple[Any, Any, Any]:
            hidden = self.encoder(x)
            mu, logvar = self.mu(hidden), self.logvar(hidden)
            z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
            return self.decoder(z), mu, logvar

    return Net()


def _loss(batch: Any, reconstruction: Any, mu: Any, logvar: Any, layout: list[tuple[str, int, int]], torch: Any) -> Any:
    """Squared error on numeric columns, cross-entropy on each category block and the KL term, summed per row."""
    total = batch.new_zeros(())
    for _, start, size in layout:
        if size == 1:
            total = total + ((reconstruction[:, start] - batch[:, start]) ** 2).sum()
        else:
            target = batch[:, start : start + size].argmax(dim=1)
            total = total + torch.nn.functional.cross_entropy(
                reconstruction[:, start : start + size], target, reduction="sum"
            )
    kl = -0.5 * (1 + logvar - mu**2 - logvar.exp()).sum()
    return (total + kl) / len(batch)


def require_rows(frame: pd.DataFrame) -> None:
    if len(frame) < MIN_ROWS:
        raise GeneratorError(
            f"The table has {len(frame)} rows; at least {MIN_ROWS} are needed to learn from it", "dataset_id"
        )
