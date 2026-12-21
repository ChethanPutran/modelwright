"""The runner's --detach: background start, start-up failure report and the one-instance guard."""

from __future__ import annotations

import os
import signal
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from backend.core.pipeline.engine.orchestration import runner

_SLEEP_COMMAND = [sys.executable, "-c", "import time; print('worker up', flush=True); time.sleep(60)"]


@pytest.fixture
def started_pids() -> Iterator[list[int]]:
    pids: list[int] = []
    yield pids
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def test_detach_starts_a_background_process_and_records_its_pid(tmp_path: Path, started_pids: list[int]) -> None:
    pid, log_path = runner.detach(_SLEEP_COMMAND, "pipeline-worker", tmp_path, startup_check_seconds=0.5)
    started_pids.append(pid)

    assert os.getsid(pid) == pid  # its own session: closing the terminal does not stop it
    assert (tmp_path / "pipeline-worker.pid").read_text(encoding="utf-8") == str(pid)
    assert log_path == tmp_path / "pipeline-worker.log"
    assert "worker up" in log_path.read_text(encoding="utf-8")


def test_detach_refuses_a_second_copy_while_the_first_runs(tmp_path: Path, started_pids: list[int]) -> None:
    pid, _ = runner.detach(_SLEEP_COMMAND, "pipeline-worker", tmp_path, startup_check_seconds=0.5)
    started_pids.append(pid)

    with pytest.raises(runner.DetachError, match=f"already running in the background \\(pid {pid}\\)"):
        runner.detach(_SLEEP_COMMAND, "pipeline-worker", tmp_path, startup_check_seconds=0.5)


def test_detach_starts_again_when_the_recorded_process_has_exited(tmp_path: Path, started_pids: list[int]) -> None:
    (tmp_path / "pipeline-worker.pid").write_text("999999999", encoding="utf-8")

    pid, _ = runner.detach(_SLEEP_COMMAND, "pipeline-worker", tmp_path, startup_check_seconds=0.5)
    started_pids.append(pid)

    assert (tmp_path / "pipeline-worker.pid").read_text(encoding="utf-8") == str(pid)


def test_detach_reports_the_log_when_the_process_dies_while_starting(tmp_path: Path) -> None:
    failing = [sys.executable, "-c", "import sys; print('redis unreachable', flush=True); sys.exit(3)"]

    with pytest.raises(runner.DetachError, match="exited with code 3") as raised:
        runner.detach(failing, "pipeline-worker", tmp_path, startup_check_seconds=10)

    assert "redis unreachable" in str(raised.value)
    assert not (tmp_path / "pipeline-worker.pid").exists()


def test_detach_flag_is_refused_for_submit_demo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["runner", "submit-demo", "-d"])

    with pytest.raises(SystemExit) as raised:
        runner.main()

    assert raised.value.code == 2


def test_detach_flag_restarts_the_runner_in_the_background(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[list[str], str, Path]] = []

    def fake_detach(command: list[str], name: str, log_dir: Path) -> tuple[int, Path]:
        calls.append((command, name, log_dir))
        return 4242, log_dir / f"{name}.log"

    monkeypatch.setattr(runner, "detach", fake_detach)
    monkeypatch.setattr(runner.settings, "LOG_PATH", tmp_path)
    monkeypatch.setattr(sys, "argv", ["runner", "pipeline-worker", "--detach", "--worker-id", "gpu-1"])

    runner.main()

    assert calls == [
        (
            [sys.executable, "-m", runner.RUNNER_MODULE, "pipeline-worker", "--worker-id", "gpu-1"],
            "pipeline-worker-gpu-1",
            tmp_path,
        )
    ]
    assert "pid 4242" in capsys.readouterr().out
