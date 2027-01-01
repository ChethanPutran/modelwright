"""The ``mw-worker`` command: settings file, connection checks, agent process and status text. No Redis and no
backend process is started; a small local script stands in for the node agent."""

from __future__ import annotations

import importlib.util
import os
import socket
import stat
import subprocess
import sys
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from modelwright_worker import agent, connection, main, status
from modelwright_worker.home import WorkerError, WorkerHome
from redis import Redis
from redis.exceptions import AuthenticationError

NOW = datetime(2027, 1, 1, 12, 0, tzinfo=UTC)
SETTINGS = ("REDIS_URL", "MW_JOIN_TOKEN", "MW_TUNNEL", "ARTIFACT_STORE", "S3_BUCKET")


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> WorkerHome:
    """An empty worker folder, with none of this shell's own settings in the way."""
    for name in SETTINGS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MW_HOME", str(tmp_path / "worker"))
    return WorkerHome.from_environment(os.environ)


@pytest.fixture
def fake_agent(tmp_path: Path) -> Iterator[subprocess.Popen[bytes]]:
    """A process whose command line is a node agent's, with its pid file in ``tmp_path``."""
    command = [sys.executable, "-c", "import time; time.sleep(60)", agent.RUNNER_MODULE, agent.AGENT_MODE]
    process = subprocess.Popen(command)
    (tmp_path / "node-agent.pid").write_text(str(process.pid))
    yield process
    process.kill()
    process.wait()


@dataclass
class FakeWorker:
    worker_id: str
    machine_id: str
    last_seen: datetime
    status: str = "healthy"
    active_tasks: int = 0
    capacity: int = 1


@dataclass
class FakeTask:
    name: str
    state: str
    assigned_worker: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = NOW
    started_at: datetime | None = None


def test_without_mw_home_the_folder_is_the_one_an_installed_backend_uses() -> None:
    assert WorkerHome.from_environment({}).path == Path.home() / ".modelwright"


def test_init_writes_the_settings_to_a_file_only_its_owner_can_read(
    home: WorkerHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REDIS_URL", "redis://:pa$$'w%23rd@server:6379/0")
    monkeypatch.setenv("MW_JOIN_TOKEN", "mwj_token")
    assert main.main(["init", "--tunnel", "-L 16379:redis:6379 user@server"]) == 0
    monkeypatch.undo()
    assert home.settings() == {
        "REDIS_URL": "redis://:pa$$'w%23rd@server:6379/0",
        "MW_JOIN_TOKEN": "mwj_token",
        "MW_TUNNEL": "-L 16379:redis:6379 user@server",
    }
    assert stat.S_IMODE(home.env_file.stat().st_mode) == 0o600
    assert (home.path / "var").is_dir()


def test_init_again_keeps_the_settings_it_is_not_given(home: WorkerHome, monkeypatch: pytest.MonkeyPatch) -> None:
    home.create({"REDIS_URL": "redis://old:6379/0", "S3_BUCKET": "artifacts"})
    home.env_file.chmod(0o644)
    monkeypatch.setenv("REDIS_URL", "redis://new:6379/0")
    assert main.main(["init"]) == 0
    assert home.settings() == {"REDIS_URL": "redis://new:6379/0", "S3_BUCKET": "artifacts"}
    assert stat.S_IMODE(home.env_file.stat().st_mode) == 0o600


def test_init_without_a_redis_address_writes_nothing(home: WorkerHome, capsys: pytest.CaptureFixture[str]) -> None:
    assert main.main(["init"]) == 1
    assert "REDIS_URL is needed" in capsys.readouterr().err
    assert not home.path.exists()


def test_the_shell_wins_over_the_file_and_an_empty_join_token_is_left_out(home: WorkerHome) -> None:
    home.create({"REDIS_URL": "redis://file:6379/0", "MW_JOIN_TOKEN": "mwj_token"})
    environment = home.environment({"REDIS_URL": "redis://shell:6379/0", "MW_JOIN_TOKEN": ""})
    assert environment == {"REDIS_URL": "redis://shell:6379/0", "MW_HOME": str(home.path)}


def test_a_command_before_init_says_to_run_init(home: WorkerHome, capsys: pytest.CaptureFixture[str]) -> None:
    assert main.main(["start"]) == 1
    assert "Run 'mw-worker init' first" in capsys.readouterr().err


def test_the_tunnel_runs_ssh_in_the_background_and_fails_when_a_forward_fails() -> None:
    command = connection.tunnel_command("-L 127.0.0.1:16379:redis:6379 user@server")
    assert command[:3] == ["ssh", "-f", "-N"]
    assert "ExitOnForwardFailure=yes" in command
    assert command[-3:] == ["-L", "127.0.0.1:16379:redis:6379", "user@server"]


@pytest.mark.parametrize(
    "url", ["server:6379", "http://server:6379", "redis://:pa#ss@server:6379/0", "redis://server:port"]
)
def test_a_wrong_redis_address_is_refused_without_repeating_it(url: str) -> None:
    with pytest.raises(WorkerError, match="REDIS_URL is not a valid address") as refused:
        connection.redis_address(url)
    assert url not in str(refused.value)


def test_a_closed_port_points_to_the_tunnel_when_one_is_set() -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))  # bound but not listening: connections are refused
        url = f"redis://:secret@127.0.0.1:{probe.getsockname()[1]}/0"
        with pytest.raises(WorkerError, match="mw-worker tunnel") as refused:
            connection.check_redis({"REDIS_URL": url, "MW_TUNNEL": "user@server"})
    assert "secret" not in str(refused.value)


def test_start_does_not_start_the_agent_when_redis_refuses_the_password(
    home: WorkerHome, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(_client: object) -> None:
        raise AuthenticationError("invalid username-password pair")

    started: list[object] = []
    monkeypatch.setattr(Redis, "ping", refuse)
    monkeypatch.setattr(agent, "start", lambda *args: started.append(args))
    with socket.create_server(("127.0.0.1", 0)) as server:
        home.create({"REDIS_URL": f"redis://:wrong@127.0.0.1:{server.getsockname()[1]}/0"})
        assert main.main(["start"]) == 1
    assert "Redis refused the login" in capsys.readouterr().err
    assert started == []


def test_stop_ends_the_agent_and_removes_its_pid_file(tmp_path: Path, fake_agent: subprocess.Popen[bytes]) -> None:
    (found,) = agent.running_agents(tmp_path)
    assert found.pid == fake_agent.pid
    agent.stop(found)
    assert fake_agent.poll() is not None or not agent.running_agents(tmp_path)
    assert not found.pid_file.exists()


def test_a_pid_file_whose_number_belongs_to_another_program_is_not_an_agent(tmp_path: Path) -> None:
    (tmp_path / "node-agent.pid").write_text(str(os.getpid()))
    (tmp_path / "node-agent-other.pid").write_text("not a number")
    assert agent.running_agents(tmp_path) == []


def test_status_shows_this_machines_workers_and_their_unfinished_jobs() -> None:
    workers = [
        FakeWorker("here-1", "here", NOW - timedelta(seconds=5), active_tasks=1),
        FakeWorker("here-2", "here", NOW - timedelta(minutes=3)),
        FakeWorker("there-1", "there", NOW),
    ]
    tasks = [
        FakeTask("t", "running", "here-1", {"label": "Train"}, started_at=NOW - timedelta(minutes=61)),
        FakeTask("done", "succeeded", "here-1"),
        FakeTask("waiting", "queued"),
    ]
    mine = status.report(workers, tasks, "here", NOW)
    assert "there-1" not in mine
    assert "STALE" not in mine.splitlines()[1]
    assert "STALE" in mine.splitlines()[2]
    assert "Jobs (1):" in mine
    assert "Train" in mine
    assert "1h01m" in mine
    everything = status.report(workers, tasks, None, NOW)
    assert "there-1" in everything
    assert "Jobs (2):" in everything
    assert "1 queued, 1 running, 1 succeeded" in everything


def test_the_package_pins_the_backend_of_this_repository() -> None:
    root = Path(__file__).resolve().parents[2]
    backend = tomllib.loads((root / "backend" / "pyproject.toml").read_text())["project"]["version"]
    own = tomllib.loads((root / "modelwright-worker" / "pyproject.toml").read_text())
    assert own["project"]["version"] == backend
    assert f"backend=={backend}" in own["project"]["dependencies"]
    assert [entry["version"] for entry in own["tool"]["uv"]["dependency-metadata"]] == [backend]


def test_the_runner_the_command_starts_exists_in_the_backend() -> None:
    assert importlib.util.find_spec("backend") is not None
    runner = Path(__file__).resolve().parents[2] / "backend" / "src" / Path(*agent.RUNNER_MODULE.split("."))
    source = runner.with_suffix(".py").read_text()
    assert all(text in source for text in (f'"{agent.AGENT_MODE}"', '"--layout"', '"--stop-units"', '"--detach"'))


def test_a_failed_request_to_stop_the_workers_shows_why(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent, "RUNNER_MODULE", "modelwright_worker.no_such_module")
    with pytest.raises(WorkerError, match=r"(?s)could not be asked to stop:.*no_such_module"):
        agent.drain_workers(os.environ)
