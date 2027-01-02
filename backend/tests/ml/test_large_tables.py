"""A table too large to hold is read in chunks into a mapped file, with the same data as when held (D29 §5)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from backend.core.engines.ml.modalities import lazy
from backend.core.engines.ml.modalities.data import DataError
from backend.core.engines.ml.modalities.tabular import large
from backend.core.engines.ml.modalities.tabular.data import load_tabular
from backend.core.engines.model_studio.templates import get_template
from backend.core.engines.model_studio.trainer import GraphTrainingParams, train_graph
from backend.core.platform.config import settings


@pytest.fixture
def small_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "TEMP_PATH", tmp_path / "temp")
    monkeypatch.setattr(large, "CHUNK_ROWS", 7)


def _frame(rows: int = 53) -> pd.DataFrame:
    x = np.random.default_rng(0).normal(size=(rows, 3))
    frame = pd.DataFrame(x, columns=["a", "b", "c"])
    frame["label"] = np.where(x[:, 0] > 0, "up", "down")
    return frame


def _write(frame: pd.DataFrame, path: Path) -> Path:
    if path.suffix == ".parquet":
        frame.to_parquet(path, index=False)
    elif path.suffix == ".jsonl":
        frame.to_json(path, orient="records", lines=True)
    else:
        frame.to_csv(path, index=False)
    return path


@pytest.mark.parametrize("suffix", [".csv", ".jsonl", ".parquet"])
def test_the_same_data_as_when_held(
    suffix: str, small_limits: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write(_frame(), tmp_path / f"t{suffix}")
    held = load_tabular(path, "label", "auto")
    monkeypatch.setattr(lazy, "HELD_BYTES", 100)
    x, y, spec = load_tabular(path, "label", "auto")

    assert isinstance(x, np.memmap)
    assert np.array_equal(x, held[0])
    assert np.array_equal(y, held[1])
    assert spec == held[2]

    rows = np.arange(0, len(x), 2)
    mean, std = large.statistics(x, rows)
    np.testing.assert_allclose(mean, held[0][rows].mean(axis=0), atol=1e-6)
    np.testing.assert_allclose(std, held[0][rows].std(axis=0), atol=1e-6)
    np.testing.assert_allclose(large.standardize(x, mean, std), (held[0] - mean) / std, atol=1e-6)


def test_missing_values_are_refused(small_limits: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _frame()
    frame.loc[40, "b"] = np.nan
    monkeypatch.setattr(lazy, "HELD_BYTES", 100)
    with pytest.raises(DataError, match="missing values"):
        load_tabular(_write(frame, tmp_path / "t.csv"), "label", "auto")


def test_a_gan_reads_a_large_table_in_chunks(
    small_limits: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gan = pytest.importorskip("modelwright_generative.gan")
    frame = _frame()
    frame.loc[5, "a"] = np.nan  # a row with a gap is left out either way
    path = _write(frame, tmp_path / "g.csv")
    held = gan._numeric_rows(path)
    monkeypatch.setattr(lazy, "HELD_BYTES", 100)
    x, names, columns = gan._numeric_rows(path)

    assert isinstance(x, np.memmap)
    assert np.array_equal(x, held[0])
    assert (names, columns) == (held[1], held[2]) == (["a", "b", "c"], 3)


def test_a_graph_trains_the_same_from_a_mapped_table(
    small_limits: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    template = get_template("mlp_regressor")
    assert template is not None
    package = copy.deepcopy(template["package"])
    next(n for n in package["definitions"]["Model"]["nodes"] if n["id"] == "head")["params"]["out_features"] = 2
    x = np.random.default_rng(1).normal(size=(80, 16)).astype(np.float32)
    frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(16)])
    frame["label"] = np.where(x[:, 0] + x[:, 1] > 0, "yes", "no")
    data = _write(frame, tmp_path / "train.csv")

    def train(out: str) -> dict[str, Any]:
        params = GraphTrainingParams(
            package=package, dataset_path=str(data), output_dir=str(tmp_path / out), num_epochs=2, device="cpu"
        )
        return train_graph(params)

    held = train("held")
    monkeypatch.setattr(lazy, "HELD_BYTES", 100)
    mapped = train("mapped")

    for name, value in held["metrics"].items():
        if "time" not in name and "second" not in name:
            assert mapped["metrics"][name] == pytest.approx(value, abs=1e-4), name
