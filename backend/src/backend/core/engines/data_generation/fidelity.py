"""How close generated rows are to real ones (D25 §8.12): per-column distances, correlation drift and the distance of
each generated row to its closest real row. Pure functions over pandas frames; the ``fidelity`` verifier calls them."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

NUMERIC_SHARE = 0.95  # a column is numeric when this share of its present values parse as numbers on both sides
TEXT_LENGTH = 30  # strings longer than this on average are text, not categories, and are not compared
ID_SHARE = 0.5  # a non-numeric column with more distinct values than this share of rows is an id, not compared
MAX_CATEGORIES = 50  # one-hot columns per categorical column in the distance check
DCR_ROWS = 2000  # sampled rows per side for the closest-row distances
DCR_BASE_ROWS = 10_000  # real rows the distances are measured to
DCR_HOLDOUT_SHARE = 0.2
DCR_MIN_ROWS = 10
CLOSE_PERCENTILE = 5
ONLY_ONE_SIDE_SHOWN = 5


def _numeric(real: pd.Series, synthetic: pd.Series) -> tuple[pd.Series, pd.Series] | None:
    r, s = pd.to_numeric(real, errors="coerce"), pd.to_numeric(synthetic, errors="coerce")
    for parsed, raw in ((r, real), (s, synthetic)):
        present = raw.notna().sum()
        if present and parsed.notna().sum() / present < NUMERIC_SHARE:
            return None
    return r.dropna().astype(float), s.dropna().astype(float)


def _skip_reason(real: pd.Series, synthetic: pd.Series) -> str | None:
    values = pd.concat([real.dropna().astype(str), synthetic.dropna().astype(str)])
    if values.empty:
        return "empty"
    if values.str.len().mean() > TEXT_LENGTH:
        return "text"
    if values.nunique() > ID_SHARE * len(values) and len(values) > 2 * DCR_MIN_ROWS:
        return "id"
    return None


def _numeric_column(name: str, r: pd.Series, s: pd.Series) -> dict[str, Any]:
    from scipy.stats import ks_2samp

    if r.empty or s.empty:
        return {"column": name, "type": "numeric", "distance": 1.0, "p_value": 0.0, "note": "no values on one side"}
    test = ks_2samp(r.to_numpy(), s.to_numpy())
    return {
        "column": name,
        "type": "numeric",
        "distance": round(float(test.statistic), 4),
        "p_value": round(float(test.pvalue), 4),
        "real_mean": round(float(r.mean()), 6),
        "synthetic_mean": round(float(s.mean()), 6),
        "real_std": round(float(r.std(ddof=0)), 6),
        "synthetic_std": round(float(s.std(ddof=0)), 6),
    }


def _category_column(name: str, real: pd.Series, synthetic: pd.Series) -> dict[str, Any]:
    from scipy.stats import chi2_contingency

    r, s = real.dropna().astype(str), synthetic.dropna().astype(str)
    r_counts, s_counts = r.value_counts(), s.value_counts()
    categories = sorted(set(r_counts.index) | set(s_counts.index))
    p = np.array([r_counts.get(c, 0) for c in categories], dtype=float)
    q = np.array([s_counts.get(c, 0) for c in categories], dtype=float)
    distance = 0.5 * float(np.abs(p / max(p.sum(), 1) - q / max(q.sum(), 1)).sum())
    p_value: float | None = None
    if len(categories) >= 2 and p.sum() and q.sum():  # noqa: PLR2004 - a contingency table needs two categories
        try:
            p_value = round(float(chi2_contingency(np.vstack([p, q]) + 0.5).pvalue), 4)
        except ValueError:
            p_value = None
    return {
        "column": name,
        "type": "categorical",
        "distance": round(distance, 4),
        "p_value": p_value,
        "categories": len(categories),
        "only_real": [c for c in categories if c not in s_counts][:ONLY_ONE_SIDE_SHOWN],
        "only_synthetic": [c for c in categories if c not in r_counts][:ONLY_ONE_SIDE_SHOWN],
    }


def _correlation(real: pd.DataFrame, synthetic: pd.DataFrame, numeric: list[str]) -> dict[str, Any] | None:
    if len(numeric) < 2:  # noqa: PLR2004 - a correlation needs two columns
        return None
    rc = real[numeric].apply(pd.to_numeric, errors="coerce").corr().fillna(0).to_numpy()
    sc = synthetic[numeric].apply(pd.to_numeric, errors="coerce").corr().fillna(0).to_numpy()
    diff = np.abs(rc - sc)
    upper = np.triu_indices(len(numeric), k=1)
    worst = int(np.argmax(diff[upper]))
    i, j = upper[0][worst], upper[1][worst]
    return {
        "mean_abs_diff": round(float(diff[upper].mean()), 4),
        "worst_pair": [numeric[i], numeric[j]],
        "worst_real": round(float(rc[i, j]), 4),
        "worst_synthetic": round(float(sc[i, j]), 4),
    }


def _features(
    frame: pd.DataFrame, numeric: list[str], categorical: dict[str, list[str]], scale: dict[str, tuple[float, float]]
) -> np.ndarray:
    parts = []
    for name in numeric:
        mean, std = scale[name]
        values = pd.to_numeric(frame[name], errors="coerce").fillna(mean).to_numpy(dtype=float)
        parts.append(((values - mean) / std)[:, None])
    for name, categories in categorical.items():
        values = frame[name].astype(str).to_numpy()
        parts.append(np.stack([(values == c).astype(float) for c in categories], axis=1))
    return np.hstack(parts) if parts else np.zeros((len(frame), 0))


def _closest(
    real: pd.DataFrame, synthetic: pd.DataFrame, numeric: list[str], categorical: list[str], seed: int
) -> dict[str, Any] | None:
    from sklearn.neighbors import NearestNeighbors

    if len(real) < DCR_MIN_ROWS or len(synthetic) < 1 or not (numeric or categorical):
        return None
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(real))
    holdout_n = max(1, min(DCR_ROWS, int(len(real) * DCR_HOLDOUT_SHARE)))
    holdout, base = real.iloc[order[:holdout_n]], real.iloc[order[holdout_n : holdout_n + DCR_BASE_ROWS]]
    queries = synthetic.iloc[rng.permutation(len(synthetic))[:DCR_ROWS]]
    scale: dict[str, tuple[float, float]] = {}
    for name in numeric:
        values = pd.to_numeric(base[name], errors="coerce")
        std = float(values.std(ddof=0)) if values.notna().any() else 1.0
        scale[name] = (float(values.mean()) if values.notna().any() else 0.0, std if std > 0 else 1.0)
    shares = {name: base[name].astype(str).value_counts().index[:MAX_CATEGORIES].tolist() for name in categorical}
    index = NearestNeighbors(n_neighbors=1).fit(_features(base, numeric, shares, scale))
    synthetic_d = index.kneighbors(_features(queries, numeric, shares, scale))[0][:, 0]
    holdout_d = index.kneighbors(_features(holdout, numeric, shares, scale))[0][:, 0]
    threshold = float(np.percentile(holdout_d, CLOSE_PERCENTILE))
    return {
        "synthetic_median": round(float(np.median(synthetic_d)), 4),
        "real_median": round(float(np.median(holdout_d)), 4),
        "closer_share": round(float(np.mean(synthetic_d < threshold)), 4) if threshold > 0 else 0.0,
        "sampled": len(queries),
    }


def compare(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    columns: list[str],
    seed: int,
    checkpoint: Callable[[], None] = lambda: None,
) -> dict[str, Any]:
    """Fidelity metrics of ``synthetic`` against ``real`` on ``columns`` (both have them)."""
    compared: list[dict[str, Any]] = []
    skipped: dict[str, str] = {}
    numeric: list[str] = []
    categorical: list[str] = []
    for name in columns:
        checkpoint()
        pair = _numeric(real[name], synthetic[name])
        if pair is not None:
            compared.append(_numeric_column(name, *pair))
            numeric.append(name)
            continue
        reason = _skip_reason(real[name], synthetic[name])
        if reason:
            skipped[name] = reason
            continue
        compared.append(_category_column(name, real[name], synthetic[name]))
        categorical.append(name)
    compared.sort(key=lambda c: -c["distance"])
    distances = [c["distance"] for c in compared if not math.isnan(c["distance"])]
    checkpoint()
    metrics: dict[str, Any] = {
        "score": round(1 - float(np.mean(distances)), 4) if distances else None,
        "columns": compared,
        "skipped": skipped,
        "real_rows": len(real),
        "synthetic_rows": len(synthetic),
    }
    correlation = _correlation(real, synthetic, numeric)
    if correlation:
        metrics["correlation"] = correlation
    checkpoint()
    closest = _closest(real, synthetic, numeric, categorical, seed)
    if closest:
        metrics["closest"] = closest
    return metrics
