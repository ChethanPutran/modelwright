"""Input drift (ISS-0167): the training input reference, the server's recorder, PSI per feature, MMD and their alerts."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import pytest_asyncio

from backend.core.engines.ml.runtime import input_stats
from backend.core.features.monitoring import alerts, drift
from backend.core.features.monitoring.scrape import CounterTracker
from backend.core.features.monitoring.store import MonitoringStore

DEPLOYMENT = "dep-1"
PROJECT = "proj-1"


def _reference(rng: np.random.Generator) -> dict:
    x = rng.normal(0, 1, size=(500, 3))
    features = input_stats.tabular_features(x, ["a", "b", "c"])
    return input_stats.build_reference("tabular", features, x)


def test_reference_bins_split_the_training_data_evenly_and_keep_a_sample(tmp_path: Path) -> None:
    ref = _reference(np.random.default_rng(0))
    assert len(ref["bins"]["a"]) == input_stats.BINS - 1
    assert all(abs(n - 50) <= 1 for n in ref["counts"]["a"])  # quantile edges: about 500 / 10 per bin
    assert len(ref["sample"]) == input_stats.SAMPLE_SIZE and len(ref["sample"][0]) == 3
    input_stats.write_reference(tmp_path, ref)
    assert input_stats.read_reference(tmp_path) == ref
    assert input_stats.read_reference(tmp_path / "missing") is None
    (tmp_path / input_stats.REFERENCE_FILE).write_text('{"format": 99}')
    assert input_stats.read_reference(tmp_path) is None  # an unknown format is not guessed at


def test_recorder_counts_inputs_in_the_reference_bins_and_keeps_recent_vectors() -> None:
    ref = _reference(np.random.default_rng(1))
    recorder = input_stats.Recorder(ref)
    x = np.full((300, 3), 5.0)  # far above every edge: the last bin
    recorder.observe(input_stats.tabular_features(x, ["a", "b", "c", "ignored"]), x)
    snap = recorder.snapshot()
    assert snap["input_hist"]["a"][-1] == 300 and sum(snap["input_hist"]["a"]) == 300
    assert len(snap["input_sample"]) == input_stats.SAMPLE_SIZE and snap["inputs_seen"] == 300


def test_image_features_and_vectors() -> None:
    dark = np.zeros((2, 3, 4, 4), dtype=np.float32)
    bright = np.ones((1, 3, 4, 4), dtype=np.float32)
    features = input_stats.image_features(np.concatenate([dark, bright]), [(10, 20), (10, 20), (30, 40)])
    assert features["brightness"].tolist() == [0.0, 0.0, 1.0] and features["contrast"].tolist() == [0.0, 0.0, 0.0]
    assert features["width"].tolist() == [10, 10, 30] and features["height"].tolist() == [20, 20, 40]
    assert input_stats.image_vectors(bright).tolist() == [[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]]


def test_mmd_is_small_for_the_same_distribution_and_large_for_a_shifted_one() -> None:
    rng = np.random.default_rng(2)
    reference = rng.normal(0, 1, size=(200, 4))
    same = rng.normal(0, 1, size=(200, 4))
    shifted = rng.normal(1.5, 1, size=(200, 4))
    assert input_stats.mmd(reference, same) < drift.MMD_WARNING
    assert input_stats.mmd(reference, shifted) > drift.MMD_CRITICAL
    with pytest.raises(ValueError, match="same length"):
        input_stats.mmd(reference, rng.normal(size=(10, 3)))


def test_counter_tracker_takes_differences_of_input_bin_counts() -> None:
    tracker = CounterTracker(fresh_seconds=120)
    doc = {"instance": "i", "started_at": 0, "requests": 1, "input_hist": {"a": [1, 2, 3]}}
    assert tracker.increment("c", doc, now=10_000) is None
    later = {**doc, "requests": 5, "input_hist": {"a": [4, 2, 10]}}
    inc = tracker.increment("c", later, now=10_060)
    assert inc is not None and inc["input_hist"] == {"a": [3, 0, 7]}


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> AsyncIterator[MonitoringStore]:
    found = MonitoringStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    yield found
    await found.close()


@pytest.mark.asyncio
async def test_input_drift_scores_each_feature_and_the_vectors_and_alerts_on_them(store: MonitoringStore) -> None:
    rng = np.random.default_rng(3)
    ref = _reference(rng)
    recorder = input_stats.Recorder(ref)
    window = drift.InputWindow()
    now = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)

    # Too few inputs: nothing is measured.
    few = rng.normal(0, 1, size=(10, 3))
    recorder.observe(input_stats.tabular_features(few, ["a", "b", "c"]), few)
    window.add(now - timedelta(minutes=5), recorder.snapshot()["input_hist"])
    window.set_sample("r0", recorder.snapshot()["input_sample"])
    assert await drift.measure_inputs(store, DEPLOYMENT, ref, window, now) == []

    # Feature "a" shifts; "b" and "c" do not.
    shifted = rng.normal(0, 1, size=(400, 3))
    shifted[:, 0] += 3
    fresh = input_stats.Recorder(ref)
    fresh.observe(input_stats.tabular_features(shifted, ["a", "b", "c"]), shifted)
    window = drift.InputWindow()
    window.add(now - timedelta(minutes=2 * drift.WINDOW_MINUTES), {"a": [999] * input_stats.BINS})  # too old
    window.add(now - timedelta(minutes=1), fresh.snapshot()["input_hist"])
    window.set_sample("r0", fresh.snapshot()["input_sample"])
    scores = {row["input"]: row for row in await drift.measure_inputs(store, DEPLOYMENT, ref, window, now)}
    assert scores["a"]["status"] == "critical" and scores["b"]["status"] == "good"
    assert scores[drift.MMD_INPUT]["measure"] == "mmd" and scores[drift.MMD_INPUT]["status"] != "good"
    stored = await store.drift(DEPLOYMENT, now - timedelta(minutes=1))
    assert {(d["input"], d["measure"]) for d in stored} >= {("a", "psi"), ("b", "psi"), (drift.MMD_INPUT, "mmd")}

    rules = [
        {"rule_id": None, "metric": "drift_mmd", "feature": None, "threshold": 0.01, "for_minutes": 30,
         "severity": "warning", "enabled": True},
        {"rule_id": None, "metric": "drift_psi", "feature": "b", "threshold": 0.2, "for_minutes": 30,
         "severity": "critical", "enabled": True},
    ]  # fmt: skip
    await store.replace_rules(PROJECT, DEPLOYMENT, rules)
    await alerts.evaluate(store, PROJECT, DEPLOYMENT, now, [])
    opened = await store.open_alerts(DEPLOYMENT)
    assert len(opened) == 1 and "MMD" in opened[0]["message"]  # feature b did not drift: its rule stays quiet
