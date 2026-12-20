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


class _DriftPlatform:
    def __init__(self, rows: list[dict[str, Any]] | None, missing: bool = False) -> None:
        self.rows, self.missing, self.asked = rows or [], missing, []

    async def drift(self, project_id: str, deployment_id: str, since: datetime) -> list[dict[str, Any]]:
        self.asked.append((project_id, deployment_id))
        if self.missing:
            raise LookupError(deployment_id)
        return self.rows


def _drift_automation(level: str = "critical") -> dict[str, Any]:
    return {
        "id": "a2",
        "project_id": "p",
        "created_at": NOW - timedelta(hours=1),
        "last_checked_at": None,
        "trigger": {"type": "drift", "config": {"deployment_id": "dep1", "level": level}},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("level", "statuses", "fires"),
    [
        ("critical", ["good", "warning"], False),
        ("critical", ["good", "critical"], True),
        ("warning", ["warning"], True),
        ("warning", ["good"], False),
    ],
)
async def test_the_drift_trigger_fires_at_the_chosen_level(level: str, statuses: list[str], fires: bool) -> None:
    rows = [
        {"input": "f1", "measure": "psi", "score": 0.1 * (i + 1), "status": s, "at": NOW}
        for i, s in enumerate(statuses)
    ]
    platform = _DriftPlatform(rows)
    firing = await Engine(_Store(), platform).check(_drift_automation(level), NOW)  # type: ignore[arg-type]
    assert (firing is not None) is fires and platform.asked == [("p", "dep1")]
    if fires:
        assert "Drift" in firing.summary and "f1" in firing.summary


@pytest.mark.asyncio
async def test_drift_of_a_deployment_that_is_gone_does_not_fire() -> None:
    assert await Engine(_Store(), _DriftPlatform(None, missing=True)).check(_drift_automation(), NOW) is None  # type: ignore[arg-type]


class _ModelStatusPlatform:
    def __init__(self, status: str, inputs: list[str] | None = None, missing: bool = False) -> None:
        self.status, self.inputs, self.missing = status, inputs or ["/var/data/corpus.jsonl"], missing

    async def model_status(self, project_id: str, deployment_id: str) -> dict[str, Any]:
        if self.missing:
            raise LookupError(deployment_id)
        return {"status": self.status, "changes": [{"input": i, "status": self.status} for i in self.inputs]}


class _LastRunStore:
    def __init__(self, last_summary: str | None = None) -> None:
        self.last = last_summary

    async def runs(self, automation_id: str, limit: int, before: Any = None) -> list[dict[str, Any]]:
        return [{"trigger_summary": self.last}] if self.last else []


def _watching(level: str = "invalid") -> dict[str, Any]:
    return {
        "id": "a3",
        "project_id": "p",
        "created_at": NOW - timedelta(hours=1),
        "last_checked_at": None,
        "trigger": {"type": "dependency_changed", "config": {"deployment_id": "dep1", "level": level}},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("level", "status", "fires"),
    [
        ("invalid", "invalid", True),
        ("invalid", "stale", False),  # a compatible change does not retrain at the 'invalid' level
        ("stale", "stale", True),
        ("stale", "current", False),
        ("stale", "unknown", False),
    ],
)
async def test_the_inputs_changed_trigger_fires_at_the_chosen_level(level: str, status: str, fires: bool) -> None:
    firing = await Engine(_LastRunStore(), _ModelStatusPlatform(status)).check(_watching(level), NOW)  # type: ignore[arg-type]
    assert (firing is not None) is fires
    if fires:
        assert "corpus.jsonl" in firing.summary and status in firing.summary


@pytest.mark.asyncio
async def test_the_inputs_changed_trigger_fires_once_for_each_set_of_changed_inputs() -> None:
    platform = _ModelStatusPlatform("invalid")
    first = await Engine(_LastRunStore(), platform).check(_watching(), NOW)  # type: ignore[arg-type]
    assert first is not None
    assert await Engine(_LastRunStore(first.summary), platform).check(_watching(), NOW) is None  # type: ignore[arg-type]
    other = _ModelStatusPlatform("invalid", ["/var/data/corpus.jsonl", "/var/tok/tokenizer.json"])
    again = await Engine(_LastRunStore(first.summary), other).check(_watching(), NOW)  # type: ignore[arg-type]
    assert again is not None and "tokenizer.json" in again.summary


@pytest.mark.asyncio
async def test_the_inputs_changed_trigger_ignores_a_deployment_that_is_gone() -> None:
    gone = _ModelStatusPlatform("invalid", missing=True)
    assert await Engine(_LastRunStore(), gone).check(_watching(), NOW) is None  # type: ignore[arg-type]
