"""Pictures, clips and sounds read when a batch needs them, once they are too many to hold (D29 §5, ISS-0414).

``stack`` gives an ordinary array while the examples fit in ``HELD_BYTES`` decoded, as before. Above that it gives a
``ReadWhenNeeded``: the same length, shape and indexing, decoding only the rows asked for, so memory follows the batch.
A caller that treats it as a whole array still gets one, at the memory it would take.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

HELD_BYTES = 2 * 2**30
CHUNK = 256
_THREADS = 8  # decoding releases the GIL


class ReadWhenNeeded:
    dtype = np.dtype(np.float32)

    def __init__(self, count: int, item: Sequence[int], load: Callable[[int], np.ndarray]) -> None:
        self.shape = (count, *item)
        self.ndim = len(self.shape)
        self._load = load
        self._pool: ThreadPoolExecutor | None = None

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, key: Any) -> np.ndarray:
        rows = np.arange(len(self))[key]
        if rows.ndim == 0:
            return self._load(int(rows))
        out = np.empty((len(rows), *self.shape[1:]), dtype=self.dtype)
        if self._pool is None:
            self._pool = ThreadPoolExecutor(_THREADS, thread_name_prefix="read-rows")
        for at, value in enumerate(self._pool.map(self._load, rows.tolist())):
            out[at] = value
        return out

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        whole = self[:]
        return whole if dtype is None else whole.astype(dtype)

    def __getattr__(self, name: str) -> Any:  # ``reshape`` and the like: on the whole array
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(np.asarray(self), name)

    def __getstate__(self) -> dict[str, Any]:  # a pool does not cross to another process
        return {**self.__dict__, "_pool": None}


def stack(count: int, item: Sequence[int], load: Callable[[int], np.ndarray]) -> Any:
    """``count`` float32 examples of shape ``item``: an array, or read when needed when that would be too large."""
    rows = ReadWhenNeeded(count, item, load)
    if count * math.prod(item) * rows.dtype.itemsize > HELD_BYTES:
        return rows
    return rows[:]


class Rows:
    """A map-style torch dataset over examples and what goes with them, a batch read at a time."""

    def __init__(self, x: Any, *others: Any, rows: np.ndarray | None = None) -> None:
        self.x, self.others = x, others
        self.rows = np.arange(len(x)) if rows is None else rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[Any, ...]:
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: list[int]) -> list[tuple[Any, ...]]:
        rows = self.rows[indices]
        values = tensor(self.x, rows)
        return [(values[i], *(other[row] for other in self.others)) for i, row in enumerate(rows)]


def tensor(x: Any, key: Any) -> Any:
    """``x[key]`` as a torch tensor."""
    import torch

    return torch.from_numpy(np.asarray(x[key]))


def chunks(x: Any, rows: np.ndarray | None = None, size: int = CHUNK) -> Iterator[np.ndarray]:
    """``x`` (or those ``rows`` of it), a piece at a time."""
    total = len(x) if rows is None else len(rows)
    for start in range(0, total, size):
        yield x[start : start + size] if rows is None else x[rows[start : start + size]]


def moments(x: Any) -> tuple[np.ndarray, np.ndarray]:
    """The mean and deviation of every value of an example, over all examples."""
    if isinstance(x, np.ndarray):
        flat = x.reshape(len(x), -1)
        return flat.mean(0), flat.std(0)
    total = squares = np.zeros(math.prod(x.shape[1:]))
    for piece in chunks(x):
        flat = piece.reshape(len(piece), -1).astype(np.float64)
        total, squares = total + flat.sum(0), squares + (flat * flat).sum(0)
    mean = total / len(x)
    return mean, np.sqrt(np.maximum(squares / len(x) - mean * mean, 0.0))
