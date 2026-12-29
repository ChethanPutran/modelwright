"""Exploratory data analysis of a dataset version: the charts worth looking at first, chosen by what the data is.

``eda(meta)`` returns generic chart specs (``bar``, ``box``, ``scatter``, ``line``) that the screen draws without knowing
the modality, so a new modality adds specs here and no screen code. Tables get missing values, distributions, box plots,
the top values of categorical columns and the strongest numeric pair; time series get the series over time; text gets
length distributions and the most common words; images use their statistics (class balance, size, brightness).
Audio, video and other kinds have none yet, and say so.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.core.engines.datasets import episode_sets, explorer, profile

MAX_DISTRIBUTIONS = 6
MAX_BOXES = 8
MAX_CATEGORICALS = 4
MAX_SCATTER_POINTS = 400
MAX_LINE_POINTS = 300
MAX_SERIES = 3
TOP_WORDS = 15
MIN_WORD_LENGTH = 3
MIN_CORRELATION_ROWS = 10
MIN_PAIR_COLUMNS = 2  # a scatter and box plots need at least two numeric columns
FEW_CLASSES = 10  # a categorical column with this many values or fewer may be the target
STOP_WORDS = frozenset(
    "the and for that with this was are but not you all can had her one our out has his how its may new now see two who "
    "did get from have they will your what when which their there been were would about into than them these some".split()
)


def _chart(chart_id: str, title: str, kind: str, why: str, data: Any, **extra: Any) -> dict[str, Any]:
    return {"id": chart_id, "title": title, "type": kind, "why": why, "data": data, **extra}


def _bins_as_bars(bins: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"label": f"{b['lo']:g}–{b['hi']:g}", "value": b["count"]} for b in bins]


def _table_charts(frame: pd.DataFrame) -> list[dict[str, Any]]:
    columns, _kinds = profile._column_profiles(frame)
    charts: list[dict[str, Any]] = []
    rows = len(frame)

    missing = [(c["name"], c["missing_share"]) for c in columns if c["missing"]]
    if missing:
        charts.append(
            _chart(
                "missing",
                "Missing values by column",
                "bar",
                "Columns with gaps need imputing or dropping before training; a column that is mostly empty rarely helps.",
                [{"label": n, "value": round(100 * s, 2)} for n, s in sorted(missing, key=lambda m: -m[1])[:20]],
                y_label="% of rows missing",
            )
        )

    numeric = [c for c in columns if c["kind"] == "numeric" and c["numeric"]]
    for c in sorted(numeric, key=lambda c: -abs(c["numeric"].get("skew") or 0))[:MAX_DISTRIBUTIONS]:
        skew = c["numeric"].get("skew")
        charts.append(
            _chart(
                f"dist:{c['name']}",
                f"Distribution of {c['name']}",
                "bar",
                "The shape of a feature: a long tail suggests a log transform, a spike a default value."
                + (f" Skew {skew:.2f}." if skew is not None else ""),
                _bins_as_bars(c["numeric"].get("histogram", [])),
                y_label="rows",
            )
        )
    if len(numeric) >= MIN_PAIR_COLUMNS:
        charts.append(
            _chart(
                "boxes",
                "Spread and outliers (each column on its own min–max scale)",
                "box",
                "Boxes show the middle half of each column; points far outside the whiskers are candidate outliers.",
                [
                    {
                        "label": c["name"],
                        **{k: c["numeric"][k] for k in ("min", "q1", "median", "q3", "max")},
                        "outliers": c["numeric"].get("outliers", 0),
                    }
                    for c in numeric[:MAX_BOXES]
                ],
            )
        )

    categorical = [c for c in columns if c["kind"] in {"categorical", "boolean"} and c["categories"]]
    for c in categorical[:MAX_CATEGORICALS]:
        balance = c["distinct"] <= FEW_CLASSES  # a few values: possibly the target, so balance matters
        charts.append(
            _chart(
                f"cat:{c['name']}",
                f"{'Class balance of' if balance else 'Most common values of'} {c['name']}",
                "bar",
                "Heavily skewed classes need class weights or resampling; rare values may need grouping."
                if balance
                else "The most frequent values; a long tail of rare ones is common.",
                [{"label": v["value"], "value": v["count"]} for v in c["categories"]["top_values"]],
                y_label="rows",
            )
        )

    names = [c["name"] for c in numeric]
    if len(names) >= MIN_PAIR_COLUMNS and rows >= MIN_CORRELATION_ROWS:
        corr = frame[names].apply(pd.to_numeric, errors="coerce").corr().abs()
        cells = corr.to_numpy(copy=True)  # pandas 3 hands out its own values read-only
        np.fill_diagonal(cells, 0)
        corr = pd.DataFrame(cells, index=corr.index, columns=corr.columns)
        stacked = corr.stack()
        if len(stacked) and float(stacked.max()) > 0:
            a, b = stacked.idxmax()
            pairs = frame[[a, b]].dropna()
            sample = pairs.sample(min(len(pairs), MAX_SCATTER_POINTS), random_state=0) if len(pairs) else pairs
            charts.append(
                _chart(
                    "scatter",
                    f"{a} against {b} (the most correlated pair)",
                    "scatter",
                    f"Correlation {float(stacked.max()):.2f}: strongly related features add little together, and a feature "
                    "that tracks the target this closely may leak it.",
                    [{"x": float(x), "y": float(y)} for x, y in zip(sample[a], sample[b], strict=True)],
                    x_label=str(a),
                    y_label=str(b),
                )
            )
    return charts


def _time_series_charts(frame: pd.DataFrame) -> list[dict[str, Any]]:
    columns, kinds = profile._column_profiles(frame)
    time_column = next((n for n, k in kinds.items() if k == "datetime"), None)
    values = [c["name"] for c in columns if c["kind"] == "numeric"][:MAX_SERIES]
    charts: list[dict[str, Any]] = []
    if time_column and values:
        stamps = pd.to_datetime(frame[time_column], errors="coerce")
        ordered = frame.assign(_t=stamps).dropna(subset=["_t"]).sort_values("_t")
        step = max(1, -(-len(ordered) // MAX_LINE_POINTS))  # ceiling: at most MAX_LINE_POINTS points
        picked = ordered.iloc[::step]
        series = []
        for name in values:
            numeric = pd.to_numeric(picked[name], errors="coerce")
            series.append(
                {
                    "name": name,
                    "points": [
                        {"x": t.isoformat(), "y": float(v)}
                        for t, v in zip(picked["_t"], numeric, strict=True)
                        if pd.notna(v)
                    ],
                }
            )
        charts.append(
            _chart(
                "series",
                "Values over time",
                "line",
                "Trend, seasonality and level shifts show here first; a gap or a sudden jump is often a data problem.",
                series,
                x_label=str(time_column),
            )
        )
    charts.extend(c for c in _table_charts(frame) if c["id"].startswith("dist:") or c["id"] == "missing")
    return charts


def _text_charts(meta: dict[str, Any]) -> list[dict[str, Any]]:
    records, _cut = profile._read_records(Path(meta["path"]))
    field, _fields = profile._text_field(records)
    values = [(r.get(field) if isinstance(r, dict) else r) for r in records]
    texts: list[str] = [t for t in values if isinstance(t, str)]
    if not texts:
        return []
    chars = np.array([len(t) for t in texts], dtype=float)
    words = np.array([len(t.split()) for t in texts], dtype=float)
    common = Counter(
        w for t in texts for w in re.findall(r"\w+", t.lower()) if len(w) >= MIN_WORD_LENGTH and w not in STOP_WORDS
    ).most_common(TOP_WORDS)
    return [
        _chart(
            "chars",
            "Characters per document",
            "bar",
            "Very short documents are often noise; very long ones may need truncating or splitting.",
            _bins_as_bars(profile._bins(chars)),
            y_label="documents",
        ),
        _chart(
            "words",
            "Words per document",
            "bar",
            "The length a model sees; compare it with the context size.",
            _bins_as_bars(profile._bins(words)),
            y_label="documents",
        ),
        _chart(
            "top_words",
            "Most common words",
            "bar",
            "Dominant words reveal boilerplate, templates or a topic skew.",
            [{"label": w, "value": n} for w, n in common],
            y_label="occurrences",
        ),
    ]


def _statistics_charts(meta: dict[str, Any]) -> list[dict[str, Any]]:
    stats = explorer.dataset_statistics(meta)
    charts: list[dict[str, Any]] = []
    if stats.get("classes"):
        charts.append(
            _chart(
                "classes",
                "Class balance",
                "bar",
                "Imbalanced classes need class weights or resampling."
                + (f" Ratio {stats['imbalance_ratio']}:1." if stats.get("imbalance_ratio") else ""),
                [{"label": c["name"], "value": c["count"]} for c in stats["classes"]],
                y_label="samples",
            )
        )
    for h in stats.get("histograms") or []:
        charts.append(
            _chart(
                f"hist:{h['id']}",
                h["title"],
                "bar",
                h.get("note") or "",
                _bins_as_bars(h["bins"]),
                y_label="samples",
                x_label=h.get("unit") or None,
            )
        )
    return charts


TABLE_KINDS = {"table"}
IMAGE_KINDS = {"image_folder", "image_text", "image_annotation", "multimodal"}


def eda(meta: dict[str, Any]) -> dict[str, Any]:
    """``{"kind", "charts": [...], "note"}`` for one dataset version."""
    kind = str(meta.get("kind") or "")
    note: str | None = None
    if kind in TABLE_KINDS:
        frame, _total = profile.load_table(Path(meta["path"]))
        charts = _table_charts(frame)
    elif kind == "time_series":
        frame, _total = profile.load_table(Path(meta["path"]))
        charts = _time_series_charts(frame)
    elif kind == "text":
        charts = _text_charts(meta)
    elif kind in IMAGE_KINDS | episode_sets.KINDS:
        charts = _statistics_charts(meta)
    else:
        charts, note = [], f"There are no charts for {kind.replace('_', ' ') or 'this kind of'} data yet."
    if not charts and note is None:
        note = "The data has nothing to chart yet."
    return {"kind": kind, "charts": charts, "note": note}
