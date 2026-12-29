"""Evaluation reports of policies: written by plugin stages, listed beside the other reports, compared with the policy
evaluated before in the same environment, and printed."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, cast

import pytest

from backend.api.schemas.evaluation import EvaluationReport, EvaluationReportSummary
from backend.core.engines.ml.evaluation.policy_report import Condition, write_policy_report
from backend.core.features.evaluation.reports import PREVIOUS_VERSION, EvaluationReports, ReportNotFoundError
from backend.core.features.registry.store import RegistryStore
from backend.core.features.reports.evaluation_pdf import render_evaluation_report
from backend.core.pipeline.engine.run_store import RunStore


class _Registry:
    async def versions_by_uri(self, *_: Any) -> list[dict[str, Any]]:
        return []


class _Runs:
    """The steps of one project, newest first; the arguments pick by type and job as the run store does."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def add(self, job_id: str, path: Path, step_type: str = "plugin_stage", key: str = "report") -> None:
        day = len(self.rows) + 1
        self.rows.insert(0, {"job_id": job_id, "execution_id": f"e-{job_id}", "status": "completed", "type": step_type,
                             "outputs": {key: str(path)}, "ended_at": f"2026-12-{day:02d}T10:00:00Z"})  # fmt: skip

    async def steps(self, types: list[str], _project: str, job_id: str | None = None, **_: Any) -> list[dict[str, Any]]:
        return [r for r in self.rows if r["type"] in types and job_id in (None, r["job_id"])]


def _write(path: Path, wins: list[bool], environment: str = "Rover") -> Path:
    calm = Condition("Variation 0", [1.0, 3.0], [10, 20], [True, True])
    windy = Condition("Variation 1", [0.0, 1.0], [30, 40], wins)
    write_policy_report(path, "/m/policy", environment, [calm, windy], {"algorithm": "ppo"})
    return path


@pytest.fixture
def runs() -> _Runs:
    return _Runs()


@pytest.fixture
def reports(runs: _Runs) -> EvaluationReports:
    return EvaluationReports(cast(RunStore, runs), cast(RegistryStore, _Registry()))


def test_a_policy_report_shows_its_conditions(tmp_path: Path, runs: _Runs, reports: EvaluationReports) -> None:
    runs.add("j1", _write(tmp_path / "1.json", [True, False]))
    [listed] = asyncio.run(reports.list_reports("default"))
    EvaluationReportSummary.model_validate(listed)
    assert (listed["task"], listed["dataset_name"], listed["samples"], listed["sample_unit"]) == (
        "policy", "Rover", 4, "episodes",
    )  # fmt: skip
    assert listed["headline"] == {"success_rate": 0.75, "mean_return": 1.25}
    assert listed["headline_labels"] == {"success_rate": "Success rate", "mean_return": "Average return"}

    found = asyncio.run(reports.get("default", "j1", PREVIOUS_VERSION))
    EvaluationReport.model_validate(found)
    assert [(t["label"], t["value"], t["higher_is_better"]) for t in found["tiles"]] == [
        ("Success rate", 0.75, True), ("Average return", 1.25, True), ("Episode length", 25.0, False),
    ]  # fmt: skip
    assert [(s["name"], s["samples"], s["delta_vs_overall"]["success_rate"]) for s in found["slices"]] == [
        ("Variation 0", 2, 0.25), ("Variation 1", 2, -0.25),
    ]  # fmt: skip
    assert found["baseline"] is None and found["per_class"] == [] and found["report_uri"].endswith("1.json")
    assert render_evaluation_report(found).startswith(b"%PDF")


def test_it_is_compared_with_the_policy_before_it_in_the_same_environment(
    tmp_path: Path, runs: _Runs, reports: EvaluationReports
) -> None:
    runs.add("old", _write(tmp_path / "1.json", [False, False]))
    runs.add("elsewhere", _write(tmp_path / "2.json", [True, True], "Gridworld"))
    runs.add("new", _write(tmp_path / "3.json", [True, True]))
    found = asyncio.run(reports.get("default", "new", PREVIOUS_VERSION))
    assert found["baseline"]["report_id"] == "old" and found["tiles"][0]["delta"] == 0.5
    assert asyncio.run(reports.get("default", "old", PREVIOUS_VERSION))["baseline"] is None


def test_another_report_of_a_plugin_is_not_an_evaluation(
    tmp_path: Path, runs: _Runs, reports: EvaluationReports
) -> None:
    other = tmp_path / "other.json"
    other.write_text('{"metrics": {"loss": 1}}')
    runs.add("mine", other)
    runs.add("text", other, "model_evaluation", "report_path")
    assert [r["report_id"] for r in asyncio.run(reports.list_reports("default"))] == ["text"]
    with pytest.raises(ReportNotFoundError):
        asyncio.run(reports.get("default", "mine"))


def test_a_condition_without_episodes_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="conditions"):
        write_policy_report(tmp_path / "r.json", "/m", "Rover", [Condition("Calm", [], [], [])], {})
