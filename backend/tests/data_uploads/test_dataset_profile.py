"""Statistics of tables, time series and text (core/engines/datasets/profile.py): what each upload kind reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from backend.core.engines.datasets import profile as profiler


def _table(tmp_path: Path, frame: pd.DataFrame, kind: str = "table", **extra: Any) -> dict[str, Any]:
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    return {"id": "d1", "kind": kind, "path": str(path), "version": "v1", **extra}


def _columns(result: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    assert result is not None and result["table"] is not None
    return {c["name"]: c for c in result["table"]["columns"]}


def _plain_table(rows: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {
            "age": rng.integers(18, 80, rows),
            "spend": rng.normal(50, 10, rows),
            "double_spend": 0.0,
            "plan": rng.choice(["basic", "pro", "team"], rows),
            "ticket": [f"t-{i}" for i in range(rows)],
            "flag": rng.integers(0, 2, rows),
            "constant": "x",
            "gappy": np.where(np.arange(rows) % 10 == 0, np.nan, 1.0) * rng.normal(0, 1, rows),
        }
    ).assign(double_spend=lambda f: f["spend"] * 2)


def test_a_table_reports_column_types_gaps_and_summaries(tmp_path: Path) -> None:
    result = profiler.profile(_table(tmp_path, _plain_table()))
    columns = _columns(result)

    assert {n: c["kind"] for n, c in columns.items()} == {
        "age": "numeric",
        "spend": "numeric",
        "double_spend": "numeric",
        "plan": "categorical",
        "ticket": "id",
        "flag": "boolean",
        "constant": "categorical",
        "gappy": "numeric",
    }
    assert columns["gappy"]["missing"] == 20
    assert columns["gappy"]["missing_share"] == pytest.approx(0.1)
    assert columns["age"]["numeric"]["min"] >= 18
    assert sum(b["count"] for b in columns["age"]["numeric"]["histogram"]) == 200
    assert {v["value"] for v in columns["plan"]["categories"]["top_values"]} == {"basic", "pro", "team"}
    assert result["table"]["constant_columns"] == ["constant"]
    assert result["table"]["rows"] == 200 and not result["table"]["sampled"]


def test_a_table_reports_duplicate_rows_and_correlated_columns(tmp_path: Path) -> None:
    frame = pd.concat([_plain_table(50), _plain_table(50).head(5)], ignore_index=True)
    table = profiler.profile(_table(tmp_path, frame))["table"]

    assert table["duplicate_rows"] == 5
    top = table["correlations"]["top_pairs"][0]
    assert {top["a"], top["b"]} == {"spend", "double_spend"} and top["value"] == pytest.approx(1.0)
    assert table["correlations"]["high_pairs"] >= 1
    assert table["correlations"]["matrix"][0][0] == 1.0


def test_outliers_are_counted_by_the_iqr_rule(tmp_path: Path) -> None:
    values = [10.0] * 40 + [11.0] * 40 + [500.0]
    columns = _columns(profiler.profile(_table(tmp_path, pd.DataFrame({"v": values}))))

    assert columns["v"]["numeric"]["outliers"] == 1


def test_a_parquet_table_is_read_with_its_total_row_count(tmp_path: Path) -> None:
    path = tmp_path / "data.parquet"
    pd.DataFrame({"a": range(10), "b": list("abcdefghij")}).to_parquet(path)

    table = profiler.profile({"id": "d1", "kind": "table", "path": str(path)})["table"]

    assert table["rows"] == 10 and table["rows_total"] == 10


def test_only_the_first_rows_of_a_huge_table_are_read_and_the_profile_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(profiler, "MAX_PROFILE_ROWS", 50)

    table = profiler.profile(_table(tmp_path, pd.DataFrame({"a": range(120)})))["table"]

    assert table["rows"] == 50 and table["sampled"] and table["rows_total"] is None
    assert "first 50 rows" in table["warnings"][0]


def test_images_and_unreadable_data_have_no_table_profile(tmp_path: Path) -> None:
    assert profiler.profile({"id": "d1", "kind": "image_folder", "path": str(tmp_path)}) is None
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(profiler.ProfileError, match="no CSV or Parquet"):
        profiler.profile({"id": "d1", "kind": "table", "path": str(empty)})


# ---------------------------------------------------------------- time series


def _hourly(rows: int = 24 * 40, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hours = np.arange(rows)
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=rows, freq="h"),
            "temp": 10 + 5 * np.sin(2 * np.pi * hours / 24) + 0.01 * hours + rng.normal(0, 0.3, rows),
            "noise": rng.normal(0, 1, rows),
        }
    )


def test_a_time_series_reports_its_range_step_trend_and_daily_season(tmp_path: Path) -> None:
    series = profiler.profile(_table(tmp_path, _hourly(), "time_series"))["table"]["time_series"]

    assert series["time_column"] == "timestamp" and series["points"] == 960
    assert series["median_step_seconds"] == 3600 and series["is_sorted"]
    assert series["gaps"] == 0 and series["duplicate_timestamps"] == 0
    temp = next(s for s in series["series"] if s["name"] == "temp")
    assert temp["seasonal_period"] == 24 and temp["seasonal_strength"] > 0.8
    assert temp["trend_per_step"] == pytest.approx(0.01, abs=0.002)


def test_gaps_duplicates_and_unsorted_time_are_found(tmp_path: Path) -> None:
    frame = _hourly(100)
    frame = frame.drop(index=range(40, 46)).reset_index(drop=True)  # six hours missing
    frame = pd.concat([frame, frame.iloc[[10]]], ignore_index=True)  # a repeated timestamp, now out of order

    series = profiler.profile(_table(tmp_path, frame, "time_series"))["table"]["time_series"]

    assert series["gaps"] == 1 and series["missing_intervals"] == 6
    assert series["largest_gap_seconds"] == 7 * 3600
    assert series["duplicate_timestamps"] == 1
    assert not series["is_sorted"]


def test_spikes_in_a_seasonal_series_are_anomalies_and_the_cycle_is_not(tmp_path: Path) -> None:
    frame = _hourly()
    frame.loc[[100, 400, 700], "temp"] += 40

    series = profiler.profile(_table(tmp_path, frame, "time_series"))["table"]["time_series"]

    temp = next(s for s in series["series"] if s["name"] == "temp")
    assert 3 <= temp["anomalies"] <= 6


def test_the_dickey_fuller_test_separates_noise_from_a_random_walk() -> None:
    rng = np.random.default_rng(0)
    noise = adf = profiler.adf_test(rng.normal(size=1000))
    walk = profiler.adf_test(np.cumsum(rng.normal(size=1000)))

    assert noise is not None and walk is not None and adf["stationary"]
    assert not walk["stationary"]
    assert profiler.adf_test(np.ones(100)) is None and profiler.adf_test(np.arange(10.0)) is None


# ---------------------------------------------------------------- text


def _jsonl(tmp_path: Path, records: list[Any]) -> dict[str, Any]:
    path = tmp_path / "corpus.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    return {"id": "d1", "kind": "text", "path": str(path), "version": "v1"}


def test_a_text_corpus_reports_lengths_duplicates_tokens_and_vocabulary(tmp_path: Path) -> None:
    records = [{"id": i, "text": f"the cat sat on the mat number {i} and it was a very nice mat"} for i in range(30)]
    records += [{"id": 98, "text": "Completely different words about interest rates in the bank."}] * 3
    records += [{"id": 99, "text": "   "}, {"id": 100}]

    text = profiler.profile(_jsonl(tmp_path, records))["text"]

    assert text["records"] == 35 and text["text_field"] == "text"
    assert text["empty"] == 1 and text["missing_text"] == 1
    assert text["duplicates"] == 2 and text["distinct"] == 31
    assert text["characters"]["min"] == 3 and text["characters"]["max"] >= 60
    assert text["estimated_tokens"]["total"] > 0 and text["estimated_tokens"]["records_over"]["512"] == 0
    assert text["vocabulary"]["top_terms"][0]["term"] in {"the", "mat"}
    assert text["language_guess"] == "English"


def test_near_duplicates_are_distinct_texts_that_almost_match(tmp_path: Path) -> None:
    base = "the quarterly report shows revenue growth in every region of the company this year"
    records = [
        {"text": base},
        {"text": base + " indeed"},
        {"text": "an entirely unrelated sentence about gardening tools and soil"},
    ]

    text = profiler.profile(_jsonl(tmp_path, records))["text"]

    assert text["near_duplicates"] == 1 and text["duplicates"] == 0


def test_scripts_are_named_and_a_non_latin_script_is_the_language_guess(tmp_path: Path) -> None:
    records = [{"text": "यह एक छोटा सा वाक्य है जो हिंदी में लिखा गया है"}] * 3 + [{"text": "hello"}]

    text = profiler.profile(_jsonl(tmp_path, records))["text"]

    assert text["scripts"][0]["script"] == "Devanagari"
    assert text["language_guess"] == "Devanagari script"
    assert text["non_ascii_share"] > 0.5


def test_plain_text_lines_are_records_and_the_longest_field_is_the_text(tmp_path: Path) -> None:
    lines = tmp_path / "lines.txt"
    lines.write_text("one line\nanother line\n", encoding="utf-8")
    assert profiler.profile({"id": "d1", "kind": "text", "path": str(lines)})["text"]["records"] == 2

    records = [{"id": i, "title": "t", "body_markup": "x" * 50} for i in range(5)]
    assert profiler.profile(_jsonl(tmp_path, records))["text"]["text_field"] == "body_markup"


def test_long_records_are_counted_against_each_context_length(tmp_path: Path) -> None:
    records = [{"text": "word " * 1000}, {"text": "short"}]  # 5000 chars -> 1250 estimated tokens

    over = profiler.profile(_jsonl(tmp_path, records))["text"]["estimated_tokens"]["records_over"]

    assert over == {"512": 1, "2048": 0, "8192": 0}


# ---------------------------------------------------------------- target


def _labelled(rows: int = 600, positive: float = 0.1) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    signal = rng.normal(size=rows)
    noisy = signal + rng.normal(0, 0.5, rows)
    label = np.zeros(rows, dtype=int)
    label[np.argsort(noisy)[rows - round(rows * positive) :]] = 1  # exactly the top share is positive
    return pd.DataFrame({"signal": signal, "other": rng.normal(size=rows), "label": label})


def test_a_classification_target_reports_balance_importance_and_a_baseline(tmp_path: Path) -> None:
    meta = _table(tmp_path, _labelled(positive=0.1), target={"column": "label", "task": "auto"})

    target = profiler.profile(meta)["table"]["target"]

    assert target["task"] == "classification"
    assert {c["name"]: c["count"] for c in target["classes"]} == {"0": 540, "1": 60}
    assert target["imbalance_ratio"] == 9.0
    assert any("Imbalanced" in w for w in target["warnings"])
    assert target["importance"][0]["feature"] == "signal"
    assert target["baseline"]["metric"] == "accuracy" and target["baseline"]["score"] > target["baseline"]["reference"]


def test_a_column_that_alone_predicts_the_target_is_a_leakage_suspect(tmp_path: Path) -> None:
    frame = _labelled(positive=0.4)
    frame["copy_of_label"] = frame["label"] * 3 + 1
    meta = _table(tmp_path, frame, target={"column": "label", "task": "classification"})

    target = profiler.profile(meta)["table"]["target"]

    assert [s["feature"] for s in target["leakage"]] == ["copy_of_label"]
    assert any("copy_of_label" in w for w in target["warnings"])


def test_a_regression_target_reports_its_distribution_and_skew(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    x = rng.normal(size=500)
    frame = pd.DataFrame({"x": x, "price": np.exp(2 * x + rng.normal(0, 0.1, 500))})
    meta = _table(tmp_path, frame, target={"column": "price", "task": "auto"})

    target = profiler.profile(meta)["table"]["target"]

    assert target["task"] == "regression" and target["classes"] == []
    assert sum(b["count"] for b in target["numeric"]["histogram"]) == 500
    assert any("skewed" in w for w in target["warnings"])
    assert target["baseline"]["metric"] == "r2" and target["baseline"]["score"] > 0.5


def test_a_time_series_target_is_scored_on_the_most_recent_rows(tmp_path: Path) -> None:
    frame = _hourly()
    frame["next"] = frame["temp"].shift(-1).fillna(0)
    meta = _table(tmp_path, frame, "time_series", target={"column": "next", "task": "regression"})

    baseline = profiler.profile(meta)["table"]["target"]["baseline"]

    assert baseline["split"] == "chronological"


def test_a_target_that_is_not_a_column_or_cannot_be_regressed_is_refused(tmp_path: Path) -> None:
    with pytest.raises(profiler.ProfileError, match="not in the dataset"):
        profiler.profile(_table(tmp_path, _labelled(), target={"column": "missing", "task": "auto"}))
    frame = _plain_table(60)
    with pytest.raises(profiler.ProfileError, match="not numeric"):
        profiler.profile(_table(tmp_path, frame, target={"column": "plan", "task": "regression"}))


def test_a_target_with_too_many_distinct_values_is_not_a_class_label(tmp_path: Path) -> None:
    frame = pd.DataFrame({"x": range(200), "name": [f"n{i}" for i in range(200)]})
    meta = _table(tmp_path, frame, target={"column": "name", "task": "classification"})

    target = profiler.profile(meta)["table"]["target"]

    assert target["classes"] == [] and "too many classes" in target["warnings"][0]


def test_the_profile_is_cached_until_the_file_or_the_target_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    real = profiler.table_profile
    monkeypatch.setattr(profiler, "table_profile", lambda meta: calls.append(1) or real(meta))
    meta = _table(tmp_path, _labelled(100))

    profiler.profile(meta)
    profiler.profile(meta)
    profiler.profile({**meta, "target": {"column": "label", "task": "auto"}})

    assert len(calls) == 2


def test_simultaneous_requests_for_one_profile_compute_it_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time

    calls = []
    real = profiler.table_profile

    def slow(meta: dict[str, Any]) -> dict[str, Any]:
        calls.append(1)
        time.sleep(0.2)
        return real(meta)

    monkeypatch.setattr(profiler, "table_profile", slow)
    meta = _table(tmp_path, _labelled(100))
    results: list[dict[str, Any] | None] = []
    threads = [threading.Thread(target=lambda: results.append(profiler.profile(meta))) for _ in range(4)]

    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(calls) == 1 and len(results) == 4 and all(r is results[0] for r in results)


def test_a_parquet_table_with_list_and_array_columns_still_profiles(tmp_path: Path) -> None:
    """Hugging Face datasets bring list columns (token ids, embeddings); their cells cannot be hashed (unhashable
    type: 'numpy.ndarray'), so they are read as JSON text."""
    frame = pd.DataFrame(
        {
            "text": ["a", "b", "c", "d"],
            "label": [0, 1, 0, 1],
            "embedding": [np.array([1.0, 2.0])] * 4,
            "tags": [["x", "y"], ["z"], [], ["x", "y"]],
            "meta": [{"k": 1}, {"k": 2}, None, {"k": 1}],
        }
    )
    frame.to_parquet(tmp_path / "train.parquet")
    meta = {"id": "d1", "kind": "table", "path": str(tmp_path), "version": "v1"}

    columns = _columns(profiler.profile(meta))

    assert set(columns) == {"text", "label", "embedding", "tags", "meta"}
    assert columns["embedding"]["distinct"] == 1 and columns["tags"]["distinct"] == 3
    assert [c["name"] for c in profiler.column_samples(meta)["columns"]] == list(frame.columns)
    assert profiler.column_samples(meta)["columns"][3]["values"][0] == '["x", "y"]'
