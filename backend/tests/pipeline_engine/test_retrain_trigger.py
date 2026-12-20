"""D22 §4.6: an automation re-runs a pipeline whose training step missed its target, within a run budget."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from backend.core.features.automations.engine import Engine

NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)


class _Store:
    def __init__(self, done: int = 0) -> None:
        self.done = done

    async def runs(self, automation_id: str, limit: int, before: Any = None) -> list[dict[str, Any]]:
        return [{}] * min(self.done, limit)


class _Platform:
    def __init__(self, *runs: dict[str, Any]) -> None:
        self._runs = list(runs)

    async def runs(self, project_id: str) -> list[dict[str, Any]]:
        return self._runs


def _run(target_met: bool | None, status: str = "completed", pipeline: str = "pl1") -> dict[str, Any]:
    signals = None if target_met is None else {"target_met": target_met, "stop_reason": "x"}
    return {
        "pipeline_id": pipeline,
        "status": status,
        "ended_at": (NOW - timedelta(minutes=5)).isoformat(),
        "run_number": 4,
        "steps": [{"type": "training", "signals": signals}],
    }


def _automation(max_runs: int = 3) -> dict[str, Any]:
    return {
        "id": "a1",
        "project_id": "p",
        "created_at": NOW - timedelta(hours=1),
        "last_checked_at": None,
        "trigger": {"type": "target_not_met", "config": {"pipeline_id": "pl1", "max_runs": max_runs}},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("run", "done", "fires"),
    [
        (_run(False), 0, True),
        (_run(True), 0, False),  # the target was met: stop retraining
        (_run(None), 0, False),  # no target was set
        (_run(False, status="failed"), 0, False),
        (_run(False, pipeline="other"), 0, False),
        (_run(False), 3, False),  # the budget of runs is spent
    ],
)
async def test_the_trigger_fires_only_for_a_missed_target_within_budget(
    run: dict[str, Any], done: int, fires: bool
) -> None:
    engine = Engine(_Store(done), _Platform(run))  # type: ignore[arg-type]
    firing = await engine.check(_automation(), NOW)
    assert (firing is not None) is fires
    if fires:
        assert "missed its target" in firing.summary
