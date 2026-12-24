"""Suggested EDA charts per dataset kind (core/engines/datasets/eda.py)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from backend.core.engines.datasets.eda import eda


def _ids(result: dict) -> set[str]:
    return {c["id"] for c in result["charts"]}


def test_a_table_gets_missing_values_distributions_boxes_classes_and_a_scatter(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    frame = pd.DataFrame(
        {
            "x": x,
            "y": 2 * x + rng.normal(scale=0.1, size=200),
            "z": rng.exponential(size=200),
            "label": rng.choice(["a", "b", "c"], size=200),
            "sparse": [None if i % 4 == 0 else float(i) for i in range(200)],
        }
    )
    csv = tmp_path / "data.csv"
    frame.to_csv(csv, index=False)
    result = eda({"kind": "table", "path": str(csv)})
    ids = _ids(result)
    assert {"missing", "boxes", "scatter", "cat:label", "dist:x"} <= ids, ids
    by_id = {c["id"]: c for c in result["charts"]}
    assert by_id["missing"]["data"][0]["label"] == "sparse" and by_id["missing"]["data"][0]["value"] == 25.0
    assert by_id["cat:label"]["title"].startswith("Class balance")
    scatter = by_id["scatter"]
    assert {scatter["x_label"], scatter["y_label"]} == {"x", "y"} and 0 < len(scatter["data"]) <= 400
    assert all({"min", "q1", "median", "q3", "max"} <= set(b) for b in by_id["boxes"]["data"])
    assert all(c["why"] for c in result["charts"])


def test_a_time_series_gets_a_line_over_time(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {"ts": pd.date_range("2025-01-01", periods=500, freq="h"), "load": np.sin(np.arange(500) / 20)}
    )
    csv = tmp_path / "series.csv"
    frame.to_csv(csv, index=False)
    result = eda({"kind": "time_series", "path": str(csv)})
    line = next(c for c in result["charts"] if c["type"] == "line")
    assert line["data"][0]["name"] == "load" and 0 < len(line["data"][0]["points"]) <= 300


def test_text_gets_length_and_word_charts(tmp_path: Path) -> None:
    path = tmp_path / "docs.jsonl"
    path.write_text(
        "\n".join(json.dumps({"text": "the quick brown fox jumps over the lazy dog " * (i % 5 + 1)}) for i in range(50))
    )
    result = eda({"kind": "text", "path": str(path)})
    assert _ids(result) == {"chars", "words", "top_words"}
    words = next(c for c in result["charts"] if c["id"] == "top_words")["data"]
    assert words[0]["label"] in {"quick", "brown", "fox", "jumps", "over", "lazy", "dog"} and "the" not in {
        w["label"] for w in words
    }


def test_a_kind_without_charts_says_so(tmp_path: Path) -> None:
    result = eda({"kind": "audio_folder", "path": str(tmp_path)})
    assert result["charts"] == [] and "audio folder" in result["note"]
