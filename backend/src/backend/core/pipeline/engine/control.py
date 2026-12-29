"""
Pause / resume / stop requests for running pipelines, steps and scrapers.

The API records a request here; running code polls it at safe points
(before starting a step, before each scraper request). Three scopes:

    execution:{execution_id}                         whole pipeline
    node:{execution_id}:{node_id}                    one step
    node:{execution_id}:{node_id}:scraper:{id}       one scraper of a step

A pause anywhere up the chain pauses the scope below it; a stop on a step
also stops its scrapers. With the shared-memory backend, steps run in other
processes, so requests are mirrored to a Redis hash those processes read.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    import redis

logger = logging.getLogger(__name__)

PAUSED = "paused"
STOPPED = "stopped"
ACTIONS = ("pause", "resume", "stop")
REDIS_KEY = "pipeline:controls"


def execution_key(execution_id: object) -> str:
    return f"execution:{execution_id}"


def node_key(execution_id: object, node_id: object) -> str:
    return f"node:{execution_id}:{node_id}"


def step_scope(execution_id: object, node_id: object, job_id: object) -> tuple[str, str]:
    """(execution, node) ids naming a step; standalone jobs use the job id."""
    if execution_id and node_id:
        return str(execution_id), str(node_id)
    return "job", str(job_id)


def scraper_key(execution_id: object, node_id: object, scraper_id: object) -> str:
    return f"{node_key(execution_id, node_id)}:scraper:{scraper_id}"


class RunControls:
    def __init__(self) -> None:
        self._local: dict[str, str] = {}
        self._lock = threading.Lock()
        self._redis: redis.Redis | None = None
        self._cache: tuple[float, dict[str, str]] = (0.0, {})
        self._cache_seconds = 1.0

    def enable_redis(self, url: str) -> None:
        """Share requests across processes (shared-memory orchestration)."""
        try:
            import redis

            self._redis = redis.Redis.from_url(url, decode_responses=True)
        except Exception:
            logger.warning("Run controls: Redis unavailable, using in-process state only", exc_info=True)
            self._redis = None

    # --- writing -----------------------------------------------------------

    def apply(self, key: str, action: str) -> str | None:
        """Record pause/resume/stop for `key`; returns the new state."""
        if action not in ACTIONS:
            raise ValueError(f"Unknown action {action!r}; expected one of {ACTIONS}")
        with self._lock:
            current = self._local.get(key)
            if current == STOPPED:
                return STOPPED  # a stop is final
            state = {"pause": PAUSED, "stop": STOPPED, "resume": None}[action]
            if state is None:
                self._local.pop(key, None)
            else:
                self._local[key] = state
        if self._redis is not None:
            try:
                if state is None:
                    self._redis.hdel(REDIS_KEY, key)
                else:
                    self._redis.hset(REDIS_KEY, key, state)
            except Exception:
                logger.warning("Run controls: could not mirror %s to Redis", key, exc_info=True)
        self._cache = (0.0, {})
        return state

    def clear_prefix(self, prefix: str, keep_stops: bool = False) -> None:
        """Forget every request under a scope (when an execution ends). ``keep_stops`` keeps this process's stops: a
        step's thread outlives its cancelled task and may not have looked at the stop yet (ISS-0661)."""
        with self._lock:
            for key in [k for k in self._local if k.startswith(prefix)]:
                if not (keep_stops and self._local[key] == STOPPED):
                    del self._local[key]
        if self._redis is not None:
            try:
                # The sync client returns plain values; its stubs also allow the async (Awaitable) form.
                keys = [k for k in cast("list[str]", self._redis.hkeys(REDIS_KEY)) if k.startswith(prefix)]
                if keys:
                    self._redis.hdel(REDIS_KEY, *keys)
            except Exception:
                logger.debug("Run controls: could not clear %s in Redis", prefix, exc_info=True)

    # --- reading -----------------------------------------------------------

    def _all(self) -> dict[str, str]:
        if self._redis is None:
            return self._local
        stamp, cached = self._cache
        if time.monotonic() - stamp < self._cache_seconds:
            return cached
        try:
            merged = {**self._local, **cast("dict[str, str]", self._redis.hgetall(REDIS_KEY))}
        except Exception:
            logger.debug("Run controls: could not read Redis, using in-process state", exc_info=True)
            merged = dict(self._local)
        self._cache = (time.monotonic(), merged)
        return merged

    def get(self, key: str) -> str | None:
        return self._all().get(key)

    def execution_paused(self, execution_id: object) -> bool:
        return self.get(execution_key(execution_id)) == PAUSED

    def node_state(self, execution_id: object, node_id: object) -> str | None:
        """STOPPED, PAUSED (the step or its pipeline is paused) or None."""
        state = self.get(node_key(execution_id, node_id))
        if state == STOPPED:
            return STOPPED
        if state == PAUSED or self.execution_paused(execution_id):
            return PAUSED
        return None

    def scraper_state(self, execution_id: object, node_id: object, scraper_id: object) -> str | None:
        step = self.node_state(execution_id, node_id)
        own = self.get(scraper_key(execution_id, node_id, scraper_id))
        if STOPPED in (step, own):
            return STOPPED
        if PAUSED in (step, own):
            return PAUSED
        return None


controls = RunControls()
