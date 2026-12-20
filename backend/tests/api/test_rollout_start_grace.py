"""A rollout another process is still starting is not failed as interrupted (ISS-0351)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

from backend.core.features.rollouts.controller import START_GRACE, RolloutController

NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)


class FakeStore:
    def __init__(self, rollouts: list[dict[str, Any]]) -> None:
        self.rollouts = rollouts

    async def active(self) -> list[dict[str, Any]]:
        return self.rollouts


class FakeEngine:
    def __init__(self, rollouts: list[dict[str, Any]]) -> None:
        self.store = FakeStore(rollouts)
        self.failed: list[str] = []

    @staticmethod
    def starting(rollout_id: str) -> bool:
        return False  # this process is not starting it

    async def fail_interrupted(self, rollout: dict[str, Any], now: datetime) -> None:
        self.failed.append(rollout["rollout_id"])


def _rollout(rollout_id: str, age: timedelta) -> dict[str, Any]:
    return {"rollout_id": rollout_id, "started_at": NOW - age, "stages": [{"position": 0, "started_at": None}]}


def test_only_a_rollout_older_than_the_grace_is_failed_as_interrupted(monkeypatch: Any) -> None:
    from backend.core.features.rollouts import controller

    monkeypatch.setattr(controller, "current_stage", lambda r: r["stages"][0])
    engine = FakeEngine([_rollout("fresh", timedelta(minutes=2)), _rollout("old", START_GRACE + timedelta(minutes=1))])
    asyncio.run(RolloutController(engine).tick(NOW))  # type: ignore[arg-type]
    assert engine.failed == ["old"]
