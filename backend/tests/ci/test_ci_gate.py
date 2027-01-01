"""``scripts/ci_gate.py`` decides which workflows a pull request triggers from their own path filters."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ci_gate", ROOT / "scripts" / "ci_gate.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["ci_gate"] = module
    spec.loader.exec_module(module)
    return module


gate = _load()


def test_a_docs_only_change_triggers_no_gated_workflow() -> None:
    assert gate.expected_checks(["TODO.md", "docs/design/ISSUES.md", "ReadMe.md"]) == {}


def test_a_backend_markdown_change_does_not_trigger_backend_tests() -> None:
    expected = gate.expected_checks(["backend/notes.md"])
    assert "backend" not in expected


def test_a_backend_python_change_triggers_tests_and_code_standards() -> None:
    expected = gate.expected_checks(["backend/src/backend/main.py"])
    assert expected["backend"] == ["tests"]
    assert set(expected["code-standards"]) == {"ruff", "mypy", "architecture"}
    assert "frontend" not in expected


def test_a_frontend_change_triggers_only_the_frontend_job() -> None:
    assert gate.expected_checks(["frontend/src/App.jsx"]) == {"frontend": ["lint-build"]}


def test_the_sdk_triggers_the_mcp_server_that_uses_it() -> None:
    assert gate.expected_checks(["sdk/src/modelwright/client.py"]) == {"mcp-server": ["mcp-server"]}


def test_the_worker_package_triggers_its_own_workflow() -> None:
    assert gate.expected_checks(["modelwright-worker/src/modelwright_worker/main.py"]) == {
        "modelwright-worker": ["modelwright-worker"]
    }


def test_the_compose_file_triggers_the_compose_job() -> None:
    assert gate.expected_checks(["docker-compose.yml"]) == {"docker": ["compose"]}


def test_a_script_triggers_code_standards_and_the_gate_workflow_file_alone_triggers_nothing_gated() -> None:
    assert "code-standards" in gate.expected_checks(["scripts/check_pr_body.py"])
    assert gate.expected_checks([".github/workflows/gate.yml"]) == {}


def test_a_workflow_file_retriggers_its_own_workflow() -> None:
    assert "backend" in gate.expected_checks([".github/workflows/backend.yml"])


def test_glob_rules() -> None:
    assert gate.matches(["backend/**", "!**/*.md"], "backend/a/b.py")
    assert not gate.matches(["backend/**", "!**/*.md"], "backend/a/README.md")
    assert gate.matches(["backend/**/*.py"], "backend/src/x/y.py")
    assert not gate.matches(["backend/**/*.py"], "backend/x.txt")
    assert gate.matches(["scripts/**"], "scripts/lint_baseline/ruff.json")
    assert not gate.matches(["ruff.toml"], "backend/ruff.toml")


def test_status_of_waits_for_missing_and_unfinished_jobs_and_reports_failures() -> None:
    done = {"name": "tests", "status": "completed", "conclusion": "success"}
    running = {"name": "ruff", "status": "in_progress", "conclusion": None}
    failed = {"name": "mypy", "status": "completed", "conclusion": "failure"}
    runs = [done, running, failed]
    assert gate.status_of("tests", runs) == "passed"
    assert gate.status_of("ruff", runs) == "pending"
    assert gate.status_of("mypy", runs) == "failed"
    assert gate.status_of("lint-build", runs) == "pending"


def test_a_skipped_job_counts_as_passed_and_a_cancelled_one_as_failed() -> None:
    assert gate.status_of("a", [{"name": "a", "status": "completed", "conclusion": "skipped"}]) == "passed"
    assert gate.status_of("a", [{"name": "a", "status": "completed", "conclusion": "cancelled"}]) == "failed"


def test_a_failed_github_call_is_tried_again_before_the_gate_gives_up(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = [(1, ""), (0, '{"ok": true}')]

    def run(*args: object, **kwargs: object) -> SimpleNamespace:
        code, out = answers.pop(0) if answers else (1, "")
        return SimpleNamespace(returncode=code, stdout=out, stderr="HTTP 502")

    monkeypatch.setattr(gate.subprocess, "run", run)
    monkeypatch.setattr(gate.time, "sleep", lambda seconds: None)
    assert gate._gh("x") == {"ok": True}
    with pytest.raises(RuntimeError, match="did not answer"):
        gate._gh("x")
