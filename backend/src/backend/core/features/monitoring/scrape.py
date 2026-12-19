"""Reading a model server's ``GET /metrics`` and turning its cumulative counters into increments.

Graph model servers also report per-feature input bin counts (``input_hist``, cumulative like the other counters) and
their most recent input vectors (``input_sample``, a snapshot, not a counter); see ``runtime/input_stats.py``.

The server's counters only grow while its process lives (``core/engines/ml/serving/metrics.py``), so a missed scrape loses
nothing: the next difference contains it. A restart shows as a new ``instance`` (or smaller counts); the new totals are
then the increment. A container first seen long after it started is only remembered, not counted, because its earlier
requests may already be in the buckets (the platform restarted); at most the requests between the platform's last
scrape and its restart are lost.
"""

from __future__ import annotations

import logging
from typing import Any

from backend.core.engines.ml.serving.metrics import METRICS_PATH
from backend.core.features.deployment.model_http import ModelServerUnreachableError

logger = logging.getLogger(__name__)

SCRAPE_TIMEOUT_SECONDS = 5.0
COUNTERS = ("requests", "errors", "forward_errors")
HTTP_OK = 200


class ScrapeError(RuntimeError):
    """The model server did not answer /metrics usefully (older image, down, wrong key)."""


def fetch_metrics(container: dict[str, Any], api_key: str = "") -> dict[str, Any]:
    """A model container's (or pod's) cumulative counters (blocking; call it in a thread).

    The call goes through the deployer, so in Compose the deploy runner makes it (``model_http``)."""
    from backend.core.features.deployment.deployer import get_deployer

    name = container.get("container")
    headers = {"X-API-Key": api_key} if api_key else {}
    try:
        answer = get_deployer().call_model(container, "GET", METRICS_PATH, None, headers, SCRAPE_TIMEOUT_SECONDS)
        if answer.status_code != HTTP_OK:
            raise ScrapeError(f"{name}{METRICS_PATH} answered {answer.status_code}")
        data = answer.json()
    except (ModelServerUnreachableError, ValueError) as exc:  # ValueError: not JSON
        raise ScrapeError(f"{name}{METRICS_PATH} failed: {exc}") from exc
    if not isinstance(data, dict) or "instance" not in data or "requests" not in data:
        raise ScrapeError(f"{name}{METRICS_PATH} is not a model server metrics document")
    return data


def _as_increment(snapshot: dict[str, Any]) -> dict[str, Any]:
    return {
        **{k: int(snapshot.get(k) or 0) for k in COUNTERS},
        "latency_hist": [int(n) for n in snapshot.get("latency_hist") or []],
        "class_counts": {str(k): int(v) for k, v in (snapshot.get("class_counts") or {}).items()},
        "input_hist": {
            str(k): [int(n) for n in v] for k, v in (snapshot.get("input_hist") or {}).items() if isinstance(v, list)
        },
    }


def _difference(now: list[int], before: list[int]) -> list[int]:
    return [max(0, n - (before[i] if i < len(before) else 0)) for i, n in enumerate(now)]


class CounterTracker:
    """Remembers the last snapshot per container and returns what happened since."""

    def __init__(self, fresh_seconds: float) -> None:
        self.fresh_seconds = fresh_seconds
        self._last: dict[str, dict[str, Any]] = {}

    def increment(self, key: str, snapshot: dict[str, Any], now: float) -> dict[str, Any] | None:
        """The increment since the last snapshot of ``key``; None when there is nothing to count yet."""
        previous = self._last.get(key)
        self._last[key] = snapshot
        if previous is None:
            started = float(snapshot.get("started_at") or 0)
            return _as_increment(snapshot) if now - started <= self.fresh_seconds else None
        restarted = previous.get("instance") != snapshot.get("instance") or int(snapshot.get("requests") or 0) < int(
            previous.get("requests") or 0
        )
        if restarted:
            return _as_increment(snapshot)
        now_inc, before = _as_increment(snapshot), _as_increment(previous)
        return {
            **{k: max(0, now_inc[k] - before[k]) for k in COUNTERS},
            "latency_hist": _difference(now_inc["latency_hist"], before["latency_hist"]),
            "input_hist": {
                name: _difference(counts, before["input_hist"].get(name, []))
                for name, counts in now_inc["input_hist"].items()
            },
            "class_counts": {
                label: n - before["class_counts"].get(label, 0)
                for label, n in now_inc["class_counts"].items()
                if n > before["class_counts"].get(label, 0)
            },
        }

    def keep_only(self, keys: set[str]) -> None:
        """Forget containers that are gone."""
        for key in set(self._last) - keys:
            del self._last[key]
