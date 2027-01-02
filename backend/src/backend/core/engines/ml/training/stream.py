"""A source read as it goes (D29 §5): training on data that does not fit in memory.

A source component is streamed when it has ``shards(path)``, the names of the pieces of the data in a fixed order, and
``read(shard)``, which yields that piece's examples one at a time. Memory then holds the shuffle buffer and a few
batches, whatever the size of the data.

The order of an epoch's shards depends only on the data seed and the epoch. Each process of a distributed run takes its
own run of that order, all the same number of examples, so it opens only the shards its run lies in, whatever their
sizes; the examples of its run are then shuffled through a buffer. A resume replays the order and skips what was
already learnt from.
"""

from __future__ import annotations

import hashlib
import math
import queue
import random
import threading
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import batched, islice
from typing import Any

from torch import nn

PREFETCH = 4  # batches prepared ahead of the model
_WAIT = 0.1  # seconds between looks at whether the reader is still wanted
_DRAW = 2**64


def is_streamed(source: Any) -> bool:
    return callable(getattr(source, "shards", None)) and callable(getattr(source, "read", None))


def _held_out(seed: int, shard: str, index: int, fraction: float) -> bool:
    """Whether an example is a validation example: decided by the seed and where it is, without reading the rest."""
    digest = hashlib.blake2b(f"{seed}:{shard}:{index}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") / _DRAW < fraction


class Split:
    """The training or the validation examples of some shards; every pass over it reads them again."""

    def __init__(
        self, source: Any, shards: list[str], seed: int, fraction: float = 0.0, validation: bool = False
    ) -> None:
        self.source, self.shards, self.seed = source, shards, seed
        self.fraction, self.validation = fraction, validation

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for shard in self.shards:
            for index, example in enumerate(self.source.read(shard)):
                if _held_out(self.seed, shard, index, self.fraction) == self.validation:
                    yield example


class Mapped:
    """A split with the preprocessing applied, one example at a time."""

    def __init__(self, examples: Iterable[dict[str, Any]], prepare: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
        self.examples, self.prepare = examples, prepare

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return (self.prepare(example) for example in self.examples)


def count(source: Any, shards: list[str], seed: int, fraction: float) -> tuple[list[int], int]:
    """One pass: the training examples in each shard, and the validation examples in all."""
    training, validation = [0] * len(shards), 0
    for number, shard in enumerate(shards):
        for index, _ in enumerate(source.read(shard)):
            if _held_out(seed, shard, index, fraction):
                validation += 1
            else:
                training[number] += 1
    return training, validation


def _shuffled(examples: Iterable[Any], size: int, draw: random.Random) -> Iterator[Any]:
    buffer: list[Any] = []
    for example in examples:
        if len(buffer) < size:
            buffer.append(example)
            continue
        at = draw.randrange(size)
        yield buffer[at]
        buffer[at] = example
    draw.shuffle(buffer)
    yield from buffer


def _ahead(items: Iterator[Any]) -> Iterator[Any]:
    """``items`` produced by a thread, a few in advance, so the model does not wait for reading and preprocessing.
    What reading raises is raised here, after the items made before it."""
    made: queue.Queue[Any] = queue.Queue(PREFETCH)
    wanted = threading.Event()
    wanted.set()

    def run() -> None:
        for item in items:
            while wanted.is_set():
                try:
                    made.put(item, timeout=_WAIT)
                    break
                except queue.Full:
                    continue
            if not wanted.is_set():
                return

    reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stream-reader")
    running = reader.submit(run)
    try:
        while True:
            try:
                yield made.get(timeout=_WAIT)
            except queue.Empty:
                if running.done() and made.empty():
                    running.result()
                    return
    finally:
        wanted.clear()
        reader.shutdown(wait=False)


class StreamSource:
    """The loop's source over a streamed training split."""

    def __init__(
        self,
        train: Split,
        counts: list[int],
        prepare: Callable[[dict[str, Any]], dict[str, Any]],
        collate: Callable[[list[dict[str, Any]]], Any],
        *,
        batch_size: int,
        buffer: int,
        accumulation: int = 1,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.train, self.prepare, self.collate = train, prepare, collate
        self.batch_size, self.buffer, self.accumulation = batch_size, buffer, accumulation
        self.rank, self.world_size = rank, world_size
        self.counts = dict(zip(train.shards, counts, strict=True))
        self.take = sum(counts) // world_size  # examples this process sees in an epoch
        if not self.take:
            raise ValueError(f"{sum(counts)} training examples are fewer than the {world_size} processes")
        self.epoch = 0
        self.done = 0  # batches of this epoch learnt from
        self._resume: tuple[int, int] | None = None

    def __len__(self) -> int:
        return math.ceil(self.take / self.batch_size)

    def set_epoch(self, epoch: int) -> None:
        self.epoch, self.done = epoch, 0

    def _examples(self) -> Iterator[dict[str, Any]]:
        """This process's part of the epoch: the r-th run of ``take`` examples over the shards in the epoch's order.
        The shards that end before it are not opened, and those after it are never reached."""
        draw = random.Random(f"{self.train.seed}:{self.epoch}")
        shards = list(self.train.shards)
        draw.shuffle(shards)
        skip, first = self.rank * self.take, 0
        while skip >= self.counts[shards[first]]:
            skip -= self.counts[shards[first]]
            first += 1
        split = self.train
        mine = Split(split.source, shards[first:], split.seed, split.fraction, split.validation)
        return _shuffled(islice(mine, skip, skip + self.take), self.buffer, draw)

    def batches(self, model: nn.Module) -> Iterator[Any]:
        skip = 0
        if self._resume and self._resume[0] == self.epoch:
            skip, self._resume = self._resume[1], None
        self.done = skip
        examples = islice(self._examples(), skip * self.batch_size, None)  # skipped before preprocessing
        made = (self.collate([self.prepare(e) for e in chunk]) for chunk in batched(examples, self.batch_size))
        for batch in _ahead(made):
            yield batch
            self.done += 1  # counted when the next one is asked for: a stopped run holds one it never used

    def state_dict(self) -> dict[str, Any]:
        """Where a run stopped inside an epoch is, at the last whole optimizer step; empty between epochs."""
        done = self.done - self.done % self.accumulation
        return {"epoch": self.epoch, "batches": done} if 0 < done < len(self) else {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._resume = (int(state["epoch"]), int(state["batches"])) if state else None
