"""Tables too large to hold, read in chunks into a file that is mapped into memory (D29 §5, ISS-0414).

The features become a ``[rows, columns]`` float32 array on disk, so a batch reads only its rows and the system may drop
the rest from memory. Targets stay in memory: a few bytes a row.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.core.engines.ml.modalities import lazy
from backend.core.platform.config import settings

CHUNK_ROWS = 100_000


def too_large(path: Path) -> bool:
    """Whether the table would take more than ``lazy.HELD_BYTES`` to hold. A JSON array cannot be read in parts."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        return False
    if suffix == ".parquet":
        from pyarrow.parquet import ParquetFile

        shape = ParquetFile(path).metadata
        return bool(shape.num_rows * shape.num_columns * 4 > lazy.HELD_BYTES)
    return path.stat().st_size > lazy.HELD_BYTES


def chunks(path: Path) -> Iterator[pd.DataFrame]:
    """The table of ``read_table``, ``CHUNK_ROWS`` rows at a time."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        from pyarrow.parquet import ParquetFile

        for batch in ParquetFile(path).iter_batches(batch_size=CHUNK_ROWS):
            yield batch.to_pandas()
    elif suffix == ".jsonl":
        with pd.read_json(path, lines=True, chunksize=CHUNK_ROWS) as reader:
            yield from reader
    else:
        with pd.read_csv(path, sep="\t" if suffix == ".tsv" else ",", chunksize=CHUNK_ROWS) as reader:
            yield from reader


def mapped(shape: Sequence[int]) -> np.ndarray:
    """An empty float32 array in a temporary file; the file is gone once the array is."""
    folder = Path(settings.TEMP_PATH)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=folder) as into:
        into.truncate(int(np.prod(shape)) * 4)
        return np.memmap(into, dtype=np.float32, mode="r+", shape=tuple(shape))


def statistics(x: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of each column over ``rows``, a chunk at a time; a constant column gets 1."""
    rows = np.sort(rows)
    total = np.zeros(x.shape[1], dtype=np.float64)
    squares = np.zeros(x.shape[1], dtype=np.float64)
    for start in range(0, len(rows), CHUNK_ROWS):
        part = x[rows[start : start + CHUNK_ROWS]].astype(np.float64)
        total += part.sum(axis=0)
        squares += np.square(part).sum(axis=0)
    mean = total / len(rows)
    std = np.sqrt(np.maximum(squares / len(rows) - np.square(mean), 0.0))
    std[std == 0] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def standardize(x: np.ndarray, mean: Any, std: Any) -> np.ndarray:
    """``(x - mean) / std``, written over ``x`` a chunk at a time."""
    for start in range(0, len(x), CHUNK_ROWS):
        x[start : start + CHUNK_ROWS] = (x[start : start + CHUNK_ROWS] - mean) / std
    return x
