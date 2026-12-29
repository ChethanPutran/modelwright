"""The end of a worker's log (D28 phase 3, M8): the last lines, at most ``MAX_TAIL_BYTES``, read where the log is.

A node agent reads the log of one of its units on request (``agent.NodeAgent.answer_log_requests``); in local mode the
API reads its own log. Callers redact the text before it leaves the machine or the API (``redact_known``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

MAX_TAIL_BYTES = 64 * 1024
MAX_TAIL_LINES = 2000
DEFAULT_TAIL_LINES = 200


@dataclass(frozen=True)
class Tail:
    """The last lines of a log; ``truncated`` when the log holds more than was returned."""

    text: str
    truncated: bool
    size_bytes: int | None = None


def cut(data: bytes, lines: int, *, earlier: bool = False, size_bytes: int | None = None) -> Tail:
    """The last ``lines`` lines of ``data`` within ``MAX_TAIL_BYTES``. ``earlier``: the log goes on before ``data``,
    which starts mid-line (its first, partial line is dropped)."""
    partial = earlier or len(data) > MAX_TAIL_BYTES
    if len(data) > MAX_TAIL_BYTES:
        data = data[-MAX_TAIL_BYTES:]
    rows = data.decode("utf-8", errors="replace").splitlines()
    if partial and rows:
        rows = rows[1:]
    truncated = partial
    if len(rows) > lines:
        rows, truncated = rows[-lines:], True
    return Tail(text="\n".join(rows), truncated=truncated, size_bytes=size_bytes)


def read_tail(path: Path, lines: int) -> Tail:
    """The end of the file at ``path``; raises ``FileNotFoundError`` when there is none."""
    with path.open("rb") as log:
        size = os.fstat(log.fileno()).st_size
        start = max(0, size - MAX_TAIL_BYTES)
        log.seek(start)
        data = log.read(MAX_TAIL_BYTES)
        whole = start == 0 or (log.seek(start - 1) >= 0 and log.read(1) == b"\n")
    if start > 0 and whole:
        tail = cut(data, lines, size_bytes=size)
        return Tail(text=tail.text, truncated=True, size_bytes=size)
    return cut(data, lines, earlier=start > 0, size_bytes=size)
