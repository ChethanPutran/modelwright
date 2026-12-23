"""The output of a deployment's model servers (D26 §4): Docker containers' stdout and stderr, read once or followed.

Lines come as ``{"replica", "at", "text"}`` dicts (``at`` is the container runtime's timestamp, ISO 8601, or None).
``merge_lines`` merges several live sources (one per replica, or one ``kubectl logs`` process) into one iterator that
yields ``None`` as a heartbeat when nothing arrived for ``heartbeat`` seconds, so a caller can notice that its client
went away; setting ``stop`` ends it and closes the sources.
"""

from __future__ import annotations

import logging
import queue
import re
import threading
from collections.abc import Callable, Iterable, Iterator
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)

LogLine = dict[str, Any]
DEFAULT_TAIL = 200
MAX_TAIL = 5000
HEARTBEAT_SECONDS = 15.0
# Docker's --timestamps prefix: RFC 3339 with nanoseconds, then one space.
_TIMESTAMP = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2}))\s(.*)$", re.S)
_END = object()


def split_timestamp(raw: str) -> tuple[str | None, str]:
    """``("2026-12-22T07:00:00.1Z", "text")`` from a line with Docker's timestamp prefix, else ``(None, raw)``."""
    found = _TIMESTAMP.match(raw)
    return (found.group(1), found.group(2)) if found else (None, raw)


def line(replica: str, raw: str) -> LogLine:
    at, text = split_timestamp(raw.rstrip("\r\n"))
    return {"replica": replica, "at": at, "text": text}


def _lines_of(chunks: Iterable[bytes | str]) -> Iterator[str]:
    """Whole lines from a byte stream whose chunks need not end at a line break."""
    rest = ""
    for chunk in chunks:
        rest += chunk.decode(errors="replace") if isinstance(chunk, bytes) else chunk
        *whole, rest = rest.split("\n")
        yield from whole
    if rest:
        yield rest


def merge_lines(
    sources: list[tuple[str, Iterable[bytes | str]]],
    stop: threading.Event,
    closers: list[Callable[[], None]] | None = None,
    heartbeat: float = HEARTBEAT_SECONDS,
    parse: Callable[[str, str], LogLine] = line,
) -> Iterator[LogLine | None]:
    """Lines of every ``(replica, chunks)`` source as they arrive, ``None`` after ``heartbeat`` quiet seconds; ends when
    every source has ended or ``stop`` is set. ``closers`` (each source's close) run at the end, so the reading threads
    come out of a blocking read."""
    found: queue.Queue[Any] = queue.Queue()

    def pump(replica: str, chunks: Iterable[bytes | str]) -> None:
        try:
            for raw in _lines_of(chunks):
                if stop.is_set():
                    break
                found.put(parse(replica, raw))
        except Exception as exc:  # noqa: BLE001 - urllib3, docker or pipe errors: the reader reports, never dies silently
            if not stop.is_set():
                logger.info("Log stream of %s ended: %s", replica, exc)
                found.put({"replica": replica, "at": None, "text": f"(log stream ended: {exc})"})
        finally:
            found.put(_END)

    threads = [threading.Thread(target=pump, args=source, daemon=True) for source in sources]
    for thread in threads:
        thread.start()
    running = len(threads)
    try:
        while running and not stop.is_set():
            try:
                item = found.get(timeout=heartbeat)
            except queue.Empty:
                yield None
                continue
            if item is _END:
                running -= 1
            else:
                yield item
    finally:
        stop.set()
        for close in closers or []:
            try:
                close()
            except (OSError, ValueError) as exc:  # closing an already closed stream or a finished process
                logger.debug("Closing a log stream: %s", exc)


def docker_logs(
    deployment_id: str,
    replica: str | None = None,
    tail: int = DEFAULT_TAIL,
    follow: bool = False,
    stop: threading.Event | None = None,
    client: Any = None,
) -> Iterator[LogLine | None]:
    """The output of a Docker deployment's containers (``replica`` names one), the last ``tail`` lines of each, in
    time order; with ``follow``, then every new line until ``stop`` is set (``None`` = heartbeat)."""
    from backend.core.engines.ml.serving.deploy import _client, stack_containers

    client = client or _client()
    tail = max(1, min(int(tail), MAX_TAIL))
    containers = [c for c in stack_containers(client, deployment_id) if replica in (None, "", c.name)]
    if not follow:
        found = [line(c.name, raw) for c in containers for raw in _lines_of([c.logs(timestamps=True, tail=tail)])]
        yield from sorted(found, key=lambda entry: entry["at"] or "")
        return
    streams = [c.logs(stream=True, follow=True, timestamps=True, tail=tail) for c in containers]
    yield from merge_lines(
        [(c.name, s) for c, s in zip(containers, streams, strict=True)],
        stop or threading.Event(),
        closers=[s.close for s in streams if hasattr(s, "close")],
    )


# ---- Cloud endpoints (ISS-0547): providers are polled, so each poll returns lines already seen ----

_FRACTION = re.compile(r"\.(\d{6})\d+")


def iso_utc(value: datetime | str | float) -> str:
    """A provider's time (a datetime, RFC 3339 text with any fraction, or epoch milliseconds) as UTC ISO 8601 with
    milliseconds, e.g. ``2026-12-23T07:00:00.123Z``: one form, so times from one provider compare as text."""
    if isinstance(value, int | float):
        moment = datetime.fromtimestamp(value / 1000, UTC)
    elif isinstance(value, str):
        moment = datetime.fromisoformat(_FRACTION.sub(r".\1", value.replace("Z", "+00:00")))
    else:
        moment = value
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _key(entry: LogLine) -> tuple[Any, ...]:
    return entry.get("replica"), entry.get("at"), entry.get("text")


class CloudLogFollower:
    """Keeps only the lines of a poll not given before.

    Timestamped lines (``at``): those after ``since`` (the newest time given), plus those at exactly ``since`` that
    were not given (a provider's time filter is inclusive, or several lines share a millisecond). Lines without
    times (the provider returns its last N lines): those after the longest overlap with the previous poll's lines."""

    def __init__(self) -> None:
        self.since: str | None = None
        self._edge: set[tuple[Any, ...]] = set()
        self._previous: list[LogLine] = []

    def take(self, lines: list[LogLine]) -> list[LogLine]:
        if any(entry.get("at") for entry in lines):
            return self._timed(lines)
        overlap = next(
            (k for k in range(min(len(self._previous), len(lines)), 0, -1) if self._previous[-k:] == lines[:k]), 0
        )
        self._previous = lines
        return lines[overlap:]

    def _timed(self, lines: list[LogLine]) -> list[LogLine]:
        since = self.since
        fresh = [
            entry
            for entry in lines
            if entry.get("at")
            and (since is None or entry["at"] > since or (entry["at"] == since and _key(entry) not in self._edge))
        ]
        if fresh:
            newest = max(entry["at"] for entry in fresh)
            at_newest = {_key(entry) for entry in fresh if entry["at"] == newest}
            self._edge = (self._edge | at_newest) if newest == since else at_newest
            self.since = newest
        return fresh
