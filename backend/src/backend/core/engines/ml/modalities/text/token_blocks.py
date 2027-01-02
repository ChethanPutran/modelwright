"""A corpus as fixed blocks of token ids, kept in a file and mapped into memory (D29 §5, ISS-0414).

Packing reads the texts once, a few at a time, so memory does not grow with the corpus. The file takes four bytes a
token on disk.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from itertools import batched
from typing import IO, Any

import numpy as np

TEXTS_AT_A_TIME = 1000


class TokenBlocks:
    """A map-style dataset of blocks; a slice gives its columns, as a ``datasets.Dataset`` does."""

    def __init__(self, ids: np.ndarray, block: int) -> None:
        self.ids, self.block = ids, block

    def __len__(self) -> int:
        return len(self.ids) // self.block

    def _row(self, index: int) -> list[int]:
        start = index * self.block
        return [int(i) for i in self.ids[start : start + self.block].tolist()]

    def __getitem__(self, index: int | slice) -> dict[str, Any]:
        if isinstance(index, slice):
            rows = [self._row(i) for i in range(len(self))[index]]
            return {"input_ids": rows, "attention_mask": [[1] * self.block for _ in rows]}
        if not -len(self) <= index < len(self):
            raise IndexError(index)
        return {"input_ids": self._row(index % len(self)), "attention_mask": [1] * self.block}


def pack(
    texts: Iterable[str],
    encode: Callable[[list[str]], list[list[int]]],
    separator: list[int],
    block: int,
    padding: int,
    into: IO[bytes],
) -> tuple[TokenBlocks, int]:
    """(the blocks, how many ids they were cut from). The tail shorter than a block is left out; a corpus shorter
    than one block is padded to it."""
    count = 0
    for batch in batched(texts, TEXTS_AT_A_TIME):
        ids: list[int] = []
        for encoded in encode(list(batch)):
            ids.extend(encoded)
            ids.extend(separator)
        into.write(np.asarray(ids, dtype=np.int32).tobytes())
        count += len(ids)
    if 0 < count < block:
        into.write(np.full(block - count, padding, dtype=np.int32).tobytes())
        count = block
    if not count:
        return TokenBlocks(np.empty(0, dtype=np.int32), block), 0
    into.flush()
    return TokenBlocks(np.memmap(into, dtype=np.int32, mode="r", shape=(count,)), block), count
