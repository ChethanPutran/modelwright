"""Statistics of an uploaded dataset that need no model and no task: what a table, a time series or a text corpus holds.

``profile(meta)`` reads the dataset's data (at most ``MAX_PROFILE_ROWS`` rows or records, and says so when it sampled)
and returns a plain dict that the API validates as ``DatasetProfile``:

- tables and time series: shape, a type per column, missing values, numeric and categorical summaries, constant
  columns, duplicate rows, correlations; a time series adds its time range, step, gaps, and per column trend,
  seasonality, stationarity (augmented Dickey-Fuller) and anomalies;
- text (JSONL, JSON, TXT): record fields, lengths, token estimate, duplicates (exact and near), scripts and a language
  guess, vocabulary;
- with a target column chosen by the user (``meta["target"]``): class balance or the target's distribution, a baseline
  model score, feature importance and columns that predict the target suspiciously well.

Plain module: no FastAPI imports; callers run it off the event loop. The result is cached per (dataset, target).
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
import unicodedata
import zlib
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.core.engines.datasets import variants

logger = logging.getLogger(__name__)

MAX_PROFILE_ROWS = 200_000
MAX_TEXT_RECORDS = 100_000
HISTOGRAM_BINS = 16
TOP_VALUES = 8
MAX_CATEGORIES = 50  # a string column with more distinct values (and than 5% of its rows) is an id or free text
CATEGORY_SHARE = 0.05
ID_SHARE = 0.95
OUTLIER_IQR = 1.5
OUTLIER_SHARE_WARNING = 0.01
HIGH_CORRELATION = 0.95
MATRIX_COLUMNS = 12
PAIR_COLUMNS = 30
TOP_PAIRS = 10
IMBALANCE_WARNING_RATIO = 5.0
SKEW_WARNING = 1.0
MAX_TARGET_CLASSES = 50
BINARY_VALUES = {0, 1}
TS_COLUMNS = 12
MIN_SKEW_POINTS = 3  # skewness needs at least three values
MIN_PAIR_COLUMNS = 2  # a correlation needs two columns
MIN_SERIES_POINTS = 2  # a step needs two timestamps
MIN_PERIOD_STEPS = 2  # a seasonal period shorter than two steps is noise
AUTO_CLASS_MAX = 20  # a whole-number target with at most this many values is classified
ASCII_MAX = 127
TS_MIN_POINTS = 30
TS_SEASONAL_STRENGTH = 0.3
TS_ANOMALY_Z = 4.0
TS_GAP_FACTOR = 1.5
TS_DEFAULT_PERIOD = 24
ADF_MAX_POINTS = 50_000
ADF_MAX_LAGS = 12
ADF_CRITICAL_5PCT = -2.86  # asymptotic MacKinnon value for a regression with a constant
SECONDS = {"minute": 60, "hour": 3600, "day": 86400}
MODEL_ROWS = 20_000
MODEL_TREES = 60
MODEL_DEPTH = 6
STUMP_DEPTH = 3
LEAKAGE_SCORE = 0.99
MAX_MODEL_FEATURES = 40
HOLDOUT_SHARE = 0.25
RANDOM_SEED = 0
TEXT_FIELDS = ("text", "content", "prompt", "completion", "body", "instruction", "output", "question", "answer")
TOKEN_CHARS = 4  # a rough English BPE ratio; the real count depends on the tokenizer
CONTEXT_LENGTHS = (512, 2048, 8192)
NEAR_DUP_RECORDS = 5000
MINHASH_PERMUTATIONS = 64
MINHASH_BANDS = 16
NEAR_DUP_JACCARD = 0.8
SHINGLE_WORDS = 3
TOP_TERMS = 15
SCRIPT_SAMPLE_CHARS = 200
TIME_COLUMNS = {"timestamp", "time", "datetime", "ts", "date"}
TABLE_SUFFIXES = {".csv", ".parquet"}
TEXT_SUFFIXES = {".jsonl", ".json", ".txt"}
CACHE_SIZE = 32
MERSENNE = (1 << 31) - 1
STOPWORDS = {
    "English": {"the", "and", "is", "of", "to", "in", "that", "it", "for", "with"},
    "Spanish": {"el", "la", "de", "que", "y", "en", "los", "es", "un", "por"},
    "French": {"le", "la", "les", "et", "des", "est", "une", "que", "dans", "pour"},
    "German": {"der", "die", "und", "das", "ist", "nicht", "ein", "mit", "zu", "den"},
    "Portuguese": {"o", "os", "de", "que", "e", "um", "uma", "para", "em", "com"},
    "Italian": {"il", "di", "che", "e", "la", "per", "un", "una", "non", "con"},
}
MIN_STOPWORD_HITS = 0.05  # share of words that must be stopwords of the winning language

_cache: OrderedDict[tuple[str, int, int, str], dict[str, Any]] = OrderedDict()
_guard = threading.Lock()  # protects _cache and _building
_building: dict[tuple[str, int, int, str], threading.Lock] = {}  # one lock per profile being computed


class ProfileError(ValueError):
    """The dataset's data cannot be profiled (no readable table or text, an unknown target column)."""


# ---------------------------------------------------------------- reading


def _files(path: Path, suffixes: set[str]) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() in suffixes else []
    return sorted(
        f for f in path.rglob("*") if f.is_file() and f.suffix.lower() in suffixes and not f.name.startswith(".")
    )


def flatten_nested(frame: pd.DataFrame) -> pd.DataFrame:
    """A copy whose list, array and dict cells (a Parquet list column, as Hugging Face datasets have) are JSON text:
    those cells cannot be hashed, so counting distinct values or duplicate rows would fail on them."""
    out = frame
    for name in frame.columns:
        series = frame[name]
        if series.dtype != object:
            continue
        present = series.dropna()
        if not len(present) or not isinstance(present.iloc[0], (list, tuple, dict, np.ndarray)):
            continue
        if out is frame:
            out = frame.copy()
        out[name] = series.map(
            lambda v: (
                v if v is None or (isinstance(v, float) and math.isnan(v)) else json.dumps(v, default=_json_default)
            )
        )
    return out


def _json_default(value: Any) -> Any:
    return value.tolist() if isinstance(value, (np.ndarray, np.generic)) else str(value)


def load_table(path: Path) -> tuple[pd.DataFrame, int | None]:
    """The first CSV or Parquet file under ``path`` as a frame (at most ``MAX_PROFILE_ROWS`` rows) and its row count
    when all rows were read (None when it was cut)."""
    files = _files(path, TABLE_SUFFIXES)
    if not files:
        raise ProfileError("The dataset has no CSV or Parquet file to profile")
    file = files[0]
    try:
        if file.suffix.lower() == ".parquet":
            import pyarrow.parquet as pq

            handle = pq.ParquetFile(file)
            total = int(handle.metadata.num_rows)
            frame = next(handle.iter_batches(batch_size=MAX_PROFILE_ROWS), None)
            return flatten_nested(frame.to_pandas() if frame is not None else pd.DataFrame()), (
                total if total <= MAX_PROFILE_ROWS else None
            )
        frame = pd.read_csv(file, nrows=MAX_PROFILE_ROWS + 1)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        raise ProfileError(f"{file.name} cannot be read as a table: {exc}") from exc
    if len(frame) > MAX_PROFILE_ROWS:
        return frame.iloc[:MAX_PROFILE_ROWS], None
    return frame, len(frame)


def _column_kind(name: str, series: pd.Series) -> str:
    """numeric, boolean, datetime, categorical, id or text."""
    present = series.dropna()
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        if len(present) and set(present.unique().tolist()) <= BINARY_VALUES:
            return "boolean"
        lowered = name.lower()
        if lowered in {"id", "index"} or lowered.endswith("_id"):
            return "id"
        return "numeric"
    if not len(present):
        return "categorical"
    sample = present.astype(str).head(1000)
    try:
        parsed = pd.to_datetime(sample, errors="coerce", format="ISO8601")
    except (ValueError, TypeError):
        parsed = pd.Series([pd.NaT] * len(sample))
    if parsed.notna().mean() >= ID_SHARE:
        return "datetime"
    distinct = int(present.nunique())
    if distinct <= MAX_CATEGORIES or distinct / len(present) <= CATEGORY_SHARE:
        return "categorical"
    if distinct / len(present) >= ID_SHARE and present.astype(str).str.len().mean() < MAX_CATEGORIES:
        return "id"
    return "text"


def _bins(values: np.ndarray) -> list[dict[str, float | int]]:
    if not len(values):
        return []
    counts, edges = np.histogram(values, bins=HISTOGRAM_BINS)
    return [
        {"lo": round(float(edges[i]), 4), "hi": round(float(edges[i + 1]), 4), "count": int(c)}
        for i, c in enumerate(counts)
    ]


def _number(value: Any, digits: int = 4) -> float | None:
    """A float that JSON can carry (NaN and infinity become None)."""
    out = float(value)
    return round(out, digits) if math.isfinite(out) else None


def _numeric_summary(series: pd.Series) -> dict[str, Any]:
    values = series.dropna().astype(float)
    if not len(values):
        return {}
    q1, q3 = float(values.quantile(0.25)), float(values.quantile(0.75))
    spread = q3 - q1
    outliers = int(((values < q1 - OUTLIER_IQR * spread) | (values > q3 + OUTLIER_IQR * spread)).sum()) if spread else 0
    return {
        "min": _number(values.min()),
        "max": _number(values.max()),
        "mean": _number(values.mean()),
        "median": _number(values.median()),
        "std": _number(values.std()) if len(values) > 1 else None,
        "q1": _number(q1),
        "q3": _number(q3),
        "skew": _number(values.skew()) if len(values) >= MIN_SKEW_POINTS else None,
        "zeros": int((values == 0).sum()),
        "negatives": int((values < 0).sum()),
        "outliers": outliers,
        "histogram": _bins(values.to_numpy()),
    }


def _categorical_summary(series: pd.Series) -> dict[str, Any]:
    present = series.dropna().astype(str)
    counts = present.value_counts()
    return {
        "top_values": [
            {"value": str(v), "count": int(c), "share": round(int(c) / len(present), 4)}
            for v, c in counts.head(TOP_VALUES).items()
        ],
        "rare_values": int((counts == 1).sum()) if len(counts) > 1 else 0,
    }


def _column_profiles(frame: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, str]]:
    rows = len(frame)
    out, kinds = [], {}
    for name in frame.columns:
        series = frame[name]
        kind = _column_kind(str(name), series)
        kinds[str(name)] = kind
        missing = int(series.isna().sum())
        entry: dict[str, Any] = {
            "name": str(name),
            "kind": kind,
            "dtype": str(series.dtype),
            "missing": missing,
            "missing_share": round(missing / rows, 4) if rows else 0.0,
            "distinct": int(series.nunique(dropna=True)),
            "numeric": None,
            "categories": None,
        }
        if kind == "numeric":
            entry["numeric"] = _numeric_summary(series)
        elif kind in {"categorical", "boolean"}:
            entry["categories"] = _categorical_summary(series)
        out.append(entry)
    return out, kinds


def _correlations(frame: pd.DataFrame, kinds: dict[str, str]) -> dict[str, Any]:
    numeric = [c for c in frame.columns if kinds[str(c)] in {"numeric", "boolean"}][:PAIR_COLUMNS]
    empty: dict[str, Any] = {"columns": [], "matrix": [], "top_pairs": [], "high_pairs": 0}
    if len(numeric) < MIN_PAIR_COLUMNS:
        return empty
    corr = frame[numeric].astype(float).corr()
    pairs: list[dict[str, Any]] = []
    for i, a in enumerate(numeric):
        for b in numeric[i + 1 :]:
            value = corr.loc[a, b]
            if math.isfinite(value):
                pairs.append({"a": str(a), "b": str(b), "value": round(float(value), 4)})
    pairs.sort(key=lambda p: -abs(float(p["value"])))
    shown = [str(c) for c in numeric[:MATRIX_COLUMNS]]
    matrix = [
        [(_number(corr.loc[a, b], 3) if a != b else 1.0) for b in numeric[:MATRIX_COLUMNS]]
        for a in numeric[:MATRIX_COLUMNS]
    ]
    return {
        "columns": shown,
        "matrix": matrix,
        "top_pairs": pairs[:TOP_PAIRS],
        "high_pairs": sum(1 for p in pairs if abs(float(p["value"])) >= HIGH_CORRELATION),
    }


# ---------------------------------------------------------------- time series


def adf_test(values: np.ndarray) -> dict[str, Any] | None:
    """Augmented Dickey-Fuller test with a constant: the statistic, the 5% critical value and whether the unit root
    is rejected (the series is stationary). The lag count minimises the AIC up to ``ADF_MAX_LAGS``; None for a series
    that is too short or constant."""
    y = np.asarray(values, dtype=float)[-ADF_MAX_POINTS:]
    y = y[np.isfinite(y)]
    if len(y) < TS_MIN_POINTS or float(np.std(y)) == 0.0:
        return None
    dy = np.diff(y)
    max_lags = min(ADF_MAX_LAGS, int(12 * (len(y) / 100) ** 0.25), len(dy) // 4)
    best: tuple[float, int, float] | None = None
    for lags in range(max_lags + 1):
        target = dy[lags:]
        columns = [np.ones(len(target)), y[lags:-1]]
        columns += [dy[lags - i : len(dy) - i] for i in range(1, lags + 1)]
        design = np.column_stack(columns)
        coef, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
        resid = target - design @ coef
        sigma2 = float(resid @ resid) / max(1, len(target) - design.shape[1])
        if sigma2 <= 0 or rank < design.shape[1]:
            continue
        aic = len(target) * math.log(float(resid @ resid) / len(target)) + 2 * design.shape[1]
        cov = sigma2 * np.linalg.inv(design.T @ design)
        stat = float(coef[1] / math.sqrt(cov[1, 1]))
        if best is None or aic < best[0]:
            best = (aic, lags, stat)
    if best is None:
        return None
    return {
        "statistic": round(best[2], 3),
        "lags": best[1],
        "critical_5pct": ADF_CRITICAL_5PCT,
        "stationary": best[2] < ADF_CRITICAL_5PCT,
    }


def _candidate_periods(step_seconds: float, points: int) -> list[int]:
    """Seasonal periods (in steps) that are natural for the sampling step."""
    if step_seconds <= 0:
        return []
    per_hour, per_day = SECONDS["hour"] / step_seconds, SECONDS["day"] / step_seconds
    candidates: list[float] = []
    if step_seconds < SECONDS["hour"]:
        candidates = [per_hour, per_day]
    elif step_seconds < SECONDS["day"]:
        candidates = [per_day, per_day * 7]
    elif step_seconds < SECONDS["day"] * 7:
        candidates = [7 / (step_seconds / SECONDS["day"]), 365 / (step_seconds / SECONDS["day"])]
    elif step_seconds < SECONDS["day"] * 28:
        candidates = [52.0]
    else:
        candidates = [12.0]
    return [round(c) for c in candidates if MIN_PERIOD_STEPS <= round(c) <= points // 2]


def _autocorrelation(values: np.ndarray, lag: int) -> float:
    centred = values - values.mean()
    denominator = float(centred @ centred)
    if denominator == 0 or lag >= len(values):
        return 0.0
    return float(centred[:-lag] @ centred[lag:]) / denominator


def _series_profile(name: str, values: pd.Series, periods: list[int]) -> dict[str, Any]:
    y = values.astype(float).to_numpy()
    finite = np.isfinite(y)
    entry: dict[str, Any] = {
        "name": name,
        "missing": int((~finite).sum()),
        "trend_per_step": None,
        "trend_strength": None,
        "seasonal_period": None,
        "seasonal_strength": None,
        "stationarity": None,
        "anomalies": 0,
    }
    if finite.sum() < TS_MIN_POINTS or float(np.nanstd(y)) == 0.0:
        return entry
    y = pd.Series(y).interpolate(limit_direction="both").to_numpy()
    index = np.arange(len(y), dtype=float)
    slope, intercept = np.polyfit(index, y, 1)
    detrended = y - (slope * index + intercept)
    total = float(((y - y.mean()) ** 2).sum())
    entry["trend_per_step"] = _number(slope, 6)
    entry["trend_strength"] = _number(1 - float((detrended**2).sum()) / total, 3) if total else 0.0
    scored = [(_autocorrelation(detrended, p), p) for p in periods]
    if scored:
        strength, period = max(scored)
        entry["seasonal_period"], entry["seasonal_strength"] = period, _number(strength, 3)
    entry["stationarity"] = adf_test(y)
    # Half a period follows the seasonal cycle; a whole period is too wide for a median to track it.
    window = max(5, min(len(y) // 10, (entry["seasonal_period"] or TS_DEFAULT_PERIOD) // 2))
    baseline = pd.Series(y).rolling(window, center=True, min_periods=1).median().to_numpy()
    residual = y - baseline
    mad = float(np.median(np.abs(residual - np.median(residual))))
    if mad > 0:
        entry["anomalies"] = int((np.abs(residual) / (1.4826 * mad) > TS_ANOMALY_Z).sum())
    return entry


def _time_series_profile(frame: pd.DataFrame, kinds: dict[str, str]) -> dict[str, Any] | None:
    first = str(frame.columns[0]) if len(frame.columns) else ""
    time_column = (
        first if first.lower() in TIME_COLUMNS else next((c for c, k in kinds.items() if k == "datetime"), None)
    )
    if time_column is None:
        return None
    stamps = pd.to_datetime(
        frame[time_column], errors="coerce", format="ISO8601" if kinds[time_column] == "datetime" else None
    )
    valid = stamps.dropna()
    if len(valid) < MIN_SERIES_POINTS:
        return None
    ordered = valid.sort_values()
    steps = ordered.diff().dropna().dt.total_seconds()
    positive = steps[steps > 0]
    median_step = float(positive.median()) if len(positive) else 0.0
    gaps = positive[positive > TS_GAP_FACTOR * median_step] if median_step else positive.iloc[0:0]
    biggest = gaps.idxmax() if len(gaps) else None
    periods = _candidate_periods(median_step, len(valid))
    series = [
        _series_profile(str(c), frame[c], periods) for c, k in kinds.items() if k == "numeric" and c != time_column
    ][:TS_COLUMNS]
    return {
        "time_column": time_column,
        "start": ordered.iloc[0].isoformat(),
        "end": ordered.iloc[-1].isoformat(),
        "points": len(valid),
        "unparseable": int(stamps.isna().sum()),
        "is_sorted": bool(valid.is_monotonic_increasing),
        "duplicate_timestamps": int(valid.duplicated().sum()),
        "median_step_seconds": _number(median_step, 3),
        "irregular_share": _number(float((positive != median_step).mean()), 4) if len(positive) else 0.0,
        "gaps": len(gaps),
        "missing_intervals": int(sum(round(g / median_step) - 1 for g in gaps)) if median_step else 0,
        "largest_gap_seconds": _number(float(gaps.max())) if len(gaps) else None,
        "largest_gap_after": ordered.loc[:biggest].iloc[-2].isoformat()
        if biggest is not None and len(ordered.loc[:biggest]) > 1
        else None,
        "series": series,
    }


# ---------------------------------------------------------------- target


def resolve_task(series: pd.Series, kind: str, task: str) -> str:
    """classification or regression: as asked, or by the target's type when the task is 'auto'."""
    if task in {"classification", "regression"}:
        return task
    if kind in {"categorical", "boolean", "id", "text"}:
        return "classification"
    present = series.dropna()
    whole = bool(len(present)) and bool((present == present.round()).all())
    return "classification" if whole and present.nunique() <= AUTO_CLASS_MAX else "regression"


def _encode(frame: pd.DataFrame, kinds: dict[str, str], exclude: set[str]) -> pd.DataFrame:
    """Numeric matrix of the usable feature columns (categories as codes, gaps as the median or -1)."""
    out = {}
    for name, kind in kinds.items():
        if name in exclude or kind in {"id", "text", "datetime"}:
            continue
        series = frame[name]
        if kind in {"numeric", "boolean"}:
            numbers = series.astype(float)
            out[name] = numbers.fillna(numbers.median() if numbers.notna().any() else 0.0)
        else:
            out[name] = pd.Series(pd.factorize(series.astype(str).where(series.notna()))[0], index=series.index)
    return pd.DataFrame(out)


def _split(x: pd.DataFrame, y: pd.Series, chronological: bool) -> tuple[Any, Any, Any, Any]:
    cut = int(len(x) * (1 - HOLDOUT_SHARE))
    if chronological:
        return x.iloc[:cut], x.iloc[cut:], y.iloc[:cut], y.iloc[cut:]
    from sklearn.model_selection import train_test_split

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=HOLDOUT_SHARE, random_state=RANDOM_SEED)
    return x_train, x_test, y_train, y_test


def _models(frame: pd.DataFrame, kinds: dict[str, str], column: str, task: str, chronological: bool) -> dict[str, Any]:
    """Baseline score, feature importance and single-column leakage suspects, on at most ``MODEL_ROWS`` rows."""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.metrics import accuracy_score, r2_score
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    usable = frame[frame[column].notna()]
    if len(usable) > MODEL_ROWS:
        usable = usable.iloc[:MODEL_ROWS] if chronological else usable.sample(MODEL_ROWS, random_state=RANDOM_SEED)
    features = _encode(usable, kinds, {column})
    features = features.loc[:, features.nunique() > 1].iloc[:, :MAX_MODEL_FEATURES]
    out: dict[str, Any] = {"baseline": None, "importance": [], "leakage": []}
    if features.shape[1] == 0 or len(usable) < TS_MIN_POINTS:
        return out
    target = usable[column].astype(str) if task == "classification" else usable[column].astype(float)
    x_train, x_test, y_train, y_test = _split(features, target, chronological)
    if task == "classification":
        forest = RandomForestClassifier(n_estimators=MODEL_TREES, max_depth=MODEL_DEPTH, random_state=RANDOM_SEED)
        stump, score, metric = DecisionTreeClassifier, accuracy_score, "accuracy"
        reference = float((y_test == y_train.mode().iloc[0]).mean())
        reference_label = "majority class"
    else:
        forest = RandomForestRegressor(n_estimators=MODEL_TREES, max_depth=MODEL_DEPTH, random_state=RANDOM_SEED)
        stump, score, metric = DecisionTreeRegressor, r2_score, "r2"
        reference, reference_label = 0.0, "predicting the mean"
    forest.fit(x_train, y_train)
    out["baseline"] = {
        "metric": metric,
        "score": _number(score(y_test, forest.predict(x_test)), 4),
        "reference": _number(reference, 4),
        "reference_label": reference_label,
        "rows": len(usable),
        "split": "chronological" if chronological else "random",
    }
    ranked = sorted(zip(features.columns, forest.feature_importances_, strict=True), key=lambda p: -p[1])
    out["importance"] = [{"feature": str(n), "importance": round(float(v), 4)} for n, v in ranked[: TOP_PAIRS + 5]]
    for name in features.columns:
        tree = stump(max_depth=STUMP_DEPTH, random_state=RANDOM_SEED)
        tree.fit(x_train[[name]], y_train)
        value = float(score(y_test, tree.predict(x_test[[name]])))
        if value >= LEAKAGE_SCORE and value > reference:
            out["leakage"].append({"feature": str(name), "score": round(value, 4), "metric": metric})
    return out


def target_profile(
    frame: pd.DataFrame, kinds: dict[str, str], column: str, task: str, chronological: bool
) -> dict[str, Any]:
    """Class balance or distribution of the target, with the baseline model, importances and leakage suspects."""
    if column not in frame.columns:
        raise ProfileError(f"The target column {column!r} is not in the dataset")
    series = frame[column]
    resolved = resolve_task(series, kinds[column], task)
    missing = int(series.isna().sum())
    out: dict[str, Any] = {
        "column": column,
        "task": resolved,
        "missing": missing,
        "classes": [],
        "imbalance_ratio": None,
        "numeric": None,
        "warnings": [],
        "baseline": None,
        "importance": [],
        "leakage": [],
    }
    present = series.dropna()
    if resolved == "classification":
        counts = present.astype(str).value_counts()
        if len(counts) > MAX_TARGET_CLASSES:
            out["warnings"].append(
                f"{column!r} has {len(counts)} distinct values; that is too many classes. Pick another column or "
                "choose regression."
            )
            return out
        total = int(counts.sum())
        out["classes"] = [
            {"name": str(n), "count": int(c), "share": round(int(c) / total, 4)} for n, c in counts.items()
        ]
        if len(counts) > 1:
            out["imbalance_ratio"] = round(int(counts.max()) / int(counts.min()), 2)
            if out["imbalance_ratio"] >= IMBALANCE_WARNING_RATIO:
                out["warnings"].append(
                    f'Imbalanced: "{counts.index[0]}" is {int(counts.iloc[0]) / total:.0%}. '
                    "Consider class weights or resampling."
                )
    else:
        if not pd.api.types.is_numeric_dtype(series):
            raise ProfileError(f"The target column {column!r} is not numeric, so it cannot be a regression target")
        out["numeric"] = _numeric_summary(series)
        skew = out["numeric"].get("skew")
        if skew is not None and abs(skew) > SKEW_WARNING:
            out["warnings"].append(f"The target is skewed ({skew}); consider a log transform.")
    if missing:
        out["warnings"].append(f"{missing} rows have no target value.")
    out.update(_models(frame, kinds, column, resolved, chronological))
    for suspect in out["leakage"]:
        out["warnings"].append(
            f'"{suspect["feature"]}" alone predicts the target ({suspect["metric"]} {suspect["score"]}): '
            "check that it is not derived from the target."
        )
    return out


# ---------------------------------------------------------------- tables


def table_profile(meta: dict[str, Any]) -> dict[str, Any]:
    frame, total = load_table(Path(meta["path"]))
    columns, kinds = _column_profiles(frame)
    series = _time_series_profile(frame, kinds) if meta.get("kind") == "time_series" or _has_time(kinds) else None
    constant = [c["name"] for c in columns if c["distinct"] <= 1 and len(frame) > 1]
    warnings = []
    if total is None:
        warnings.append(f"Only the first {MAX_PROFILE_ROWS:,} rows were read.")
    out: dict[str, Any] = {
        "rows": len(frame),
        "rows_total": total,
        "sampled": total is None,
        "columns": columns,
        "duplicate_rows": int(frame.duplicated().sum()),
        "constant_columns": constant,
        "correlations": _correlations(frame, kinds),
        "time_series": series,
        "target": None,
        "warnings": warnings,
    }
    target = meta.get("target")
    if target:
        chronological = bool(series and series["is_sorted"])
        out["target"] = target_profile(
            frame, kinds, str(target["column"]), str(target.get("task", "auto")), chronological
        )
    return out


def _has_time(kinds: dict[str, str]) -> bool:
    return any(name.lower() in TIME_COLUMNS and kind == "datetime" for name, kind in kinds.items())


# ---------------------------------------------------------------- text


def _read_records(path: Path) -> tuple[list[Any], bool]:
    """Records of the text files under ``path``: a JSONL line or a TXT line each; a JSON file holds a list."""
    records: list[Any] = []
    for file in _files(path, TEXT_SUFFIXES):
        suffix = file.suffix.lower()
        try:
            if suffix == ".json":
                loaded = json.loads(file.read_text(encoding="utf-8", errors="replace"))
                records += loaded if isinstance(loaded, list) else [loaded]
            else:
                with file.open(encoding="utf-8", errors="replace") as handle:
                    for line in handle:
                        if suffix == ".txt":
                            records.append(line.rstrip("\n"))
                        elif line.strip():
                            try:
                                records.append(json.loads(line))
                            except ValueError:
                                records.append(line.rstrip("\n"))
                        if len(records) > MAX_TEXT_RECORDS:
                            break
        except (OSError, ValueError) as exc:
            raise ProfileError(f"{file.name} cannot be read as text: {exc}") from exc
        if len(records) > MAX_TEXT_RECORDS:
            return records[:MAX_TEXT_RECORDS], True
    return records, False


def _text_field(records: list[Any]) -> tuple[str, dict[str, int]]:
    """The field that holds the text, and how many records have each field."""
    fields: Counter[str] = Counter()
    lengths: Counter[str] = Counter()
    for record in records:
        if isinstance(record, dict):
            for key, value in record.items():
                fields[str(key)] += 1
                if isinstance(value, str):
                    lengths[str(key)] += len(value)
    if not fields:
        return "(line)", {}
    named = next((f for f in TEXT_FIELDS if f in fields), None)
    return named or (lengths.most_common(1)[0][0] if lengths else next(iter(fields))), dict(fields)


def _scripts(texts: list[str]) -> list[dict[str, Any]]:
    counts: Counter[str] = Counter()
    for text in texts:
        for char in text[:SCRIPT_SAMPLE_CHARS]:
            if char.isalpha():
                try:
                    counts[unicodedata.name(char).split(" ")[0]] += 1
                except ValueError:
                    counts["UNKNOWN"] += 1
    total = sum(counts.values())
    return [{"script": s.title(), "share": round(c / total, 4)} for s, c in counts.most_common(3)] if total else []


def _language_guess(words: list[str], scripts: list[dict[str, Any]]) -> str | None:
    if not scripts:
        return None
    if scripts[0]["script"] != "Latin":
        return f"{scripts[0]['script']} script"
    hits = {lang: sum(w in stop for w in words) for lang, stop in STOPWORDS.items()}
    best = max(hits, key=lambda k: hits[k])
    return best if words and hits[best] / len(words) >= MIN_STOPWORD_HITS else "Latin script"


def _near_duplicates(texts: list[str]) -> tuple[int, bool]:
    """Distinct texts that are near-identical to an earlier one (MinHash over word 3-grams, estimated Jaccard
    >= ``NEAR_DUP_JACCARD``); only the first ``NEAR_DUP_RECORDS`` distinct texts are compared."""
    distinct = list(dict.fromkeys(t for t in texts if t.strip()))
    sampled = len(distinct) > NEAR_DUP_RECORDS
    distinct = distinct[:NEAR_DUP_RECORDS]
    rng = np.random.default_rng(RANDOM_SEED)
    a = rng.integers(1, MERSENNE, size=MINHASH_PERMUTATIONS, dtype=np.int64)
    b = rng.integers(0, MERSENNE, size=MINHASH_PERMUTATIONS, dtype=np.int64)
    signatures = np.zeros((len(distinct), MINHASH_PERMUTATIONS), dtype=np.int64)
    for row, text in enumerate(distinct):
        words = text.lower().split()
        grams = {" ".join(words[i : i + SHINGLE_WORDS]) for i in range(max(1, len(words) - SHINGLE_WORDS + 1))}
        hashes = np.array([zlib.crc32(g.encode()) for g in grams], dtype=np.int64)
        signatures[row] = ((hashes[:, None] * a + b) % MERSENNE).min(axis=0)
    rows_per_band = MINHASH_PERMUTATIONS // MINHASH_BANDS
    buckets: dict[tuple[int, bytes], list[int]] = {}
    flagged: set[int] = set()
    for row in range(len(distinct)):
        candidates: set[int] = set()
        for band in range(MINHASH_BANDS):
            key = (band, signatures[row, band * rows_per_band : (band + 1) * rows_per_band].tobytes())
            candidates.update(buckets.setdefault(key, []))
            buckets[key].append(row)
        if any(float((signatures[row] == signatures[c]).mean()) >= NEAR_DUP_JACCARD for c in candidates):
            flagged.add(row)
    return len(flagged), sampled


def text_profile(meta: dict[str, Any]) -> dict[str, Any]:
    records, cut = _read_records(Path(meta["path"]))
    if not records:
        raise ProfileError("The dataset has no text records to profile")
    field, fields = _text_field(records)
    texts: list[str] = []
    missing = 0
    for record in records:
        value = record.get(field) if isinstance(record, dict) else record
        if isinstance(value, str):
            texts.append(value)
        else:
            missing += 1
    empty = sum(1 for t in texts if not t.strip())
    chars = np.array([len(t) for t in texts], dtype=float) if texts else np.zeros(0)
    words_per = np.array([len(t.split()) for t in texts], dtype=float) if texts else np.zeros(0)
    tokens = np.ceil(chars / TOKEN_CHARS)
    all_words = [w for t in texts for w in re.findall(r"\w+", t.lower())]
    vocabulary = Counter(all_words)
    counts = Counter(t for t in texts if t.strip())
    near, near_sampled = _near_duplicates(texts)
    scripts = _scripts(texts)
    non_ascii = sum(1 for t in texts for ch in t if ord(ch) > ASCII_MAX)
    total_chars = int(chars.sum()) if len(chars) else 0

    def length(values: np.ndarray) -> dict[str, Any]:
        if not len(values):
            return {}
        return {
            "min": int(values.min()),
            "median": _number(np.median(values), 1),
            "mean": _number(values.mean(), 1),
            "p95": _number(np.percentile(values, 95), 1),
            "max": int(values.max()),
            "histogram": _bins(values),
        }

    warnings = []
    if cut:
        warnings.append(f"Only the first {MAX_TEXT_RECORDS:,} records were read.")
    if missing:
        warnings.append(f"{missing} records have no text in the field {field!r}.")
    return {
        "records": len(records),
        "sampled": cut,
        "text_field": field,
        "fields": [{"name": n, "records": c} for n, c in fields.items()],
        "missing_text": missing,
        "empty": empty,
        "characters": length(chars),
        "words": length(words_per),
        "estimated_tokens": {
            "total": int(tokens.sum()) if len(tokens) else 0,
            "per_record": length(tokens),
            "records_over": {str(n): int((tokens > n).sum()) for n in CONTEXT_LENGTHS},
            "note": f"estimated as characters / {TOKEN_CHARS}; the real count depends on the tokenizer",
        },
        "distinct": len(counts),
        "duplicates": int(sum(c - 1 for c in counts.values() if c > 1)),
        "near_duplicates": near,
        "near_duplicates_sampled": near_sampled,
        "non_ascii_share": round(non_ascii / total_chars, 4) if total_chars else 0.0,
        "scripts": scripts,
        "language_guess": _language_guess(all_words[:20_000], scripts),
        "vocabulary": {
            "size": len(vocabulary),
            "words": len(all_words),
            "type_token_ratio": round(len(vocabulary) / len(all_words), 4) if all_words else 0.0,
            "top_terms": [{"term": t, "count": c} for t, c in vocabulary.most_common(TOP_TERMS)],
        },
        "warnings": warnings,
    }


# ---------------------------------------------------------------- entry point


def _cache_key(meta: dict[str, Any]) -> tuple[str, int, int, str]:
    path = Path(meta["path"])
    files = _files(path, TABLE_SUFFIXES | TEXT_SUFFIXES)
    stamp = max((f.stat().st_mtime_ns for f in files), default=0)
    size = sum(f.stat().st_size for f in files)
    return str(path), stamp, size, json.dumps(meta.get("target"), sort_keys=True)


def profile(meta: dict[str, Any]) -> dict[str, Any] | None:
    """The profile of a table, time series or text dataset; None for other kinds (images have their own statistics).

    ProfileError when the data cannot be read or the target column is not valid."""
    kind = meta.get("kind")
    if kind not in {"table", "time_series", "text"}:
        return None
    key = _cache_key(meta)
    with _guard:
        cached = _cache.get(key)
        if cached is not None:
            _cache.move_to_end(key)
            return cached
        building = _building.setdefault(key, threading.Lock())
    # The statistics, quality and profile requests of one screen arrive together: the first computes, the rest wait
    # for its result instead of fitting the same models again.
    with building:
        with _guard:
            cached = _cache.get(key)
        if cached is not None:
            return cached
        body = text_profile(meta) if kind == "text" else table_profile(meta)
        result = {"kind": kind, "version": meta.get("version") or "v1", "table": None, "text": None}
        result["text" if kind == "text" else "table"] = body
        with _guard:
            _cache[key] = result
            _building.pop(key, None)
            while len(_cache) > CACHE_SIZE:
                _cache.popitem(last=False)
    return result


COLUMN_SAMPLE_ROWS = 100
COLUMN_SAMPLE_VALUES = 8


def column_samples(meta: dict[str, Any]) -> dict[str, Any]:
    """The columns of a table or time series dataset for a column picker: name, type, missing count and the most
    common values of the first ``COLUMN_SAMPLE_ROWS`` rows; ``message`` says why other kinds list none. Reads only
    those rows, so it is cheap on a large file (ProfileError when the file cannot be read)."""
    if meta.get("kind") not in {"table", "time_series"}:
        return {"columns": [], "message": "Only a table or time series dataset has columns to choose from"}
    files = _files(Path(meta["path"]), TABLE_SUFFIXES)
    if not files:
        raise ProfileError("The dataset has no CSV or Parquet file")
    try:
        if files[0].suffix.lower() == ".parquet":
            import pyarrow.parquet as pq

            batch = next(pq.ParquetFile(files[0]).iter_batches(batch_size=COLUMN_SAMPLE_ROWS), None)
            frame = flatten_nested(batch.to_pandas() if batch is not None else pd.DataFrame())
        else:
            frame = pd.read_csv(files[0], nrows=COLUMN_SAMPLE_ROWS)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        raise ProfileError(f"{files[0].name} cannot be read as a table: {exc}") from exc
    columns = []
    for name in frame.columns:
        series = frame[name]
        present = series.dropna()
        common = [str(v) for v in present.astype(str).value_counts().head(COLUMN_SAMPLE_VALUES).index]
        columns.append(
            {"name": str(name), "dtype": str(series.dtype), "missing": int(series.isna().sum()), "values": common}
        )
    return {"columns": columns, "message": None}


def columns_of(meta: dict[str, Any]) -> dict[str, str]:
    """Column name -> kind (numeric, categorical, ...) of a table dataset; used to check a target column."""
    frame, _ = load_table(Path(meta["path"]))
    return _column_profiles(frame)[1]


ROW_PREVIEW_LIMIT = 500


def _variant_positions(meta: dict[str, Any], variant: variants.Variant, limit: int) -> list[int]:
    """The positions of the first ``limit`` rows of ``variant`` (a version without marks has only original rows)."""
    marks = variants.read(meta)
    synthetic = marks.rows if marks is not None else frozenset()
    if variant == "synthetic":
        return sorted(synthetic)[:limit]
    out: list[int] = []
    position = 0
    while len(out) < limit:
        if position not in synthetic:
            out.append(position)
        position += 1
    return out


def table_rows(meta: dict[str, Any], limit: int = 200, variant: variants.Variant | None = None) -> dict[str, Any]:
    """The first ``limit`` rows (at most ``ROW_PREVIEW_LIMIT``) of a table or time series dataset as JSON-safe values,
    for the explorer's table view, optionally only its synthetic or original rows (``variants``); ``message`` says why
    another kind has none (ProfileError when unreadable)."""
    if meta.get("kind") not in {"table", "time_series"}:
        return {"columns": [], "rows": [], "message": "Only a table or time series dataset has rows to show"}
    limit = max(1, min(limit, ROW_PREVIEW_LIMIT))
    files = _files(Path(meta["path"]), TABLE_SUFFIXES)
    if not files:
        raise ProfileError("The dataset has no CSV or Parquet file")
    positions = _variant_positions(meta, variant, limit) if variant else None
    wanted = (max(positions) + 1 if positions else 1) if positions is not None else limit
    try:
        if files[0].suffix.lower() == ".parquet":
            import pyarrow.parquet as pq

            batch = next(pq.ParquetFile(files[0]).iter_batches(batch_size=wanted), None)
            frame = flatten_nested(batch.to_pandas() if batch is not None else pd.DataFrame())
        else:
            frame = pd.read_csv(files[0], nrows=wanted)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        raise ProfileError(f"{files[0].name} cannot be read as a table: {exc}") from exc
    if positions is not None:
        frame = frame.iloc[[p for p in positions if p < len(frame)]]
    frame = frame.head(limit)
    columns = [{"name": str(c), "dtype": str(frame[c].dtype)} for c in frame.columns]
    cells = frame.astype(object).where(frame.notna(), None)
    rows = [[v.item() if hasattr(v, "item") else (str(v) if not isinstance(v, (str, int, float, bool, type(None))) else v)
             for v in row] for row in cells.itertuples(index=False, name=None)]
    return {"columns": columns, "rows": rows, "message": None}
