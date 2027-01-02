"""Text view of the record readers: which field of a record is its text. The readers live in `core.ml.runtime.records`."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from typing import Any, cast

from backend.core.engines.ml.runtime.records import (  # noqa: F401  (re-exported: the public surface of this module)
    DATA_SUFFIXES,
    SPLIT_FILES,
    CorpusError,
    iter_records,
    load_records,
    resolve_split,
    write_jsonl,
)

TEXT_FIELDS = ("content_clean", "content", "text", "body", "document")


def text_of(record: dict[str, Any], field: str | None = None) -> str:
    """The text of one record: `field` if given, else the first known text field."""
    if field and isinstance(record.get(field), str):
        return cast(str, record[field])
    for key in TEXT_FIELDS:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def iter_texts(path: str | Path, split: str | None = None, field: str | None = None, min_chars: int = 1) -> Iterator[str]:
    for record in iter_records(path, split):
        text = text_of(record, field).strip()
        if len(text) >= min_chars:
            yield text


def load_texts(path: str | Path, split: str | None = None, field: str | None = None, min_chars: int = 1) -> list[str]:
    texts = [text_of(r, field).strip() for r in load_records(path, split)]
    return [t for t in texts if len(t) >= min_chars]


class Texts:
    """Some texts of a dataset, read again on every pass and never held together."""

    def __init__(
        self, path: str, split: str, field: str | None, min_chars: int, start: int = 0, stop: int | None = None
    ) -> None:
        self.path, self.split, self.field, self.min_chars = path, split, field, min_chars
        self.start, self.stop = start, stop
        self._count: int | None = None

    def __iter__(self) -> Iterator[str]:
        return islice(iter_texts(self.path, self.split, self.field, self.min_chars), self.start, self.stop)

    def __len__(self) -> int:
        if self._count is None:
            self._count = sum(1 for _ in self)
        return self._count

    def part(self, start: int, stop: int | None = None) -> Texts:
        """The texts from ``start`` to ``stop`` of these."""
        return Texts(self.path, self.split, self.field, self.min_chars, start, stop)
