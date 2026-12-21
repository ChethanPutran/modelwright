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


def test_worker_flags_pass_through_detach_and_unit_ids_make_safe_file_names(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[tuple[list[str], str]] = []
    monkeypatch.setattr(runner, "detach", lambda command, name, log_dir: calls.append((command, name)) or (1, log_dir))
    monkeypatch.setattr(runner.settings, "LOG_PATH", tmp_path)
    argv = ["runner", "pipeline-worker", "-d", "--worker-id", "box/w0", "--gpus", "1", "--pools", "gpu,cpu"]
    monkeypatch.setattr(sys, "argv", [*argv, "--machine-id", "box", "--gpu-memory-fraction", "0.5"])

    runner.main()

    ((command, name),) = calls
    assert command[3:] == [
        "pipeline-worker", "--worker-id", "box/w0", "--machine-id", "box",
        "--gpus", "1", "--pools", "gpu,cpu", "--gpu-memory-fraction", "0.5",
    ]  # fmt: skip
    assert name == "pipeline-worker-box/w0"


def test_detach_turns_a_unit_id_into_one_file_name(tmp_path: Path, started_pids: list[int]) -> None:
    pid, log_path = runner.detach(_SLEEP_COMMAND, "pipeline-worker-box/w0", tmp_path, startup_check_seconds=0.5)
    started_pids.append(pid)
    assert log_path == tmp_path / "pipeline-worker-box_w0.log"


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--gpus", "zero"], "invalid literal"),
        (["--pools", "tpu"], "unknown pool"),
        (["--gpu-memory-fraction", "2"], "at most 1"),
    ],
)
def test_bad_worker_flags_are_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], flags: list[str], message: str
) -> None:
    monkeypatch.setattr(sys, "argv", ["runner", "pipeline-worker", *flags])
    with pytest.raises(SystemExit) as raised:
        runner.main()
    assert raised.value.code == 2 and message in capsys.readouterr().err


def test_gpus_are_pinned_before_the_worker_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    async def fake_worker(
        worker_id: str | None, machine_id: str | None, pools: list[str], gpus: list[int], unit_id: str | None
    ) -> None:
        seen.update(cuda=os.environ.get("CUDA_VISIBLE_DEVICES"), worker=worker_id, pools=pools, gpus=gpus, unit=unit_id)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setattr(runner, "run_pipeline_worker", fake_worker)
    monkeypatch.setattr(
        sys, "argv", ["runner", "pipeline-worker", "--gpus", "2,3", "--pools", "gpu", "--unit-id", "b/w1"]
    )

    runner.main()

    assert seen == {"cuda": "2,3", "worker": None, "pools": ["gpu"], "gpus": [2, 3], "unit": "b/w1"}
    runner.pin_gpus([])
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    runner.pin_gpus(None)  # leaves it as it is
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""


def test_the_default_worker_id_is_unique_on_the_host() -> None:
    from backend.core.pipeline.engine.orchestration.worker import default_worker_id

    first, second = default_worker_id(), default_worker_id()
    assert first != second and first.rsplit("-", 1)[0] == second.rsplit("-", 1)[0]


def test_sigterm_drains_the_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    class Worker:
        stopped = False

        async def stop(self) -> None:
            Worker.stopped = True

    async def scenario() -> None:
        runner.stop_on_signal(Worker())  # type: ignore[arg-type]
        os.kill(os.getpid(), signal.SIGTERM)
        for _ in range(50):
            if Worker.stopped:
                return
            await asyncio.sleep(0.02)

    try:
        asyncio.run(scenario())
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
    assert Worker.stopped
