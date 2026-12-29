"""The start scripts run the API and the UI on the port named by ``MW_PORT`` (ISS-0577)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
TIMEOUT_SECONDS = 30


def _fake_command(folder: Path, name: str, body: str) -> None:
    command = folder / name
    command.write_text(f"#!/bin/bash\n{body}\n", encoding="utf-8")
    command.chmod(0o755)


def _run(script: str, tmp_path: Path, **variables: str) -> subprocess.CompletedProcess[str]:
    """Run a copy of a start script in an empty project, with stand-ins for uv, node, npm and curl."""
    project, commands = tmp_path / "project", tmp_path / "bin"
    for folder in (project / "scripts", project / "backend" / ".venv", project / "frontend" / "node_modules", commands):
        folder.mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / script, project / "scripts" / script)
    _fake_command(commands, "uv", 'echo "uv $*"')
    _fake_command(commands, "node", "echo v24.14.1")
    _fake_command(commands, "npm", 'echo "npm $* api=$VITE_API_URL"')
    _fake_command(commands, "curl", 'echo "curl $*" >&2')
    env = {key: value for key, value in os.environ.items() if key not in {"MW_PORT", "VITE_API_URL"}}
    env |= {"PATH": f"{commands}:{env['PATH']}", **variables}
    return subprocess.run(
        ["bash", f"scripts/{script}"],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
        check=False,
    )


@pytest.mark.parametrize(("variables", "port"), [({}, "8000"), ({"MW_PORT": "8100"}, "8100")])
def test_the_backend_listens_on_mw_port(tmp_path: Path, variables: dict[str, str], port: str) -> None:
    result = _run("start_backend.sh", tmp_path, **variables)
    assert result.returncode == 0, result.stderr
    assert "python -m uvicorn backend.main:app" in result.stdout
    assert f"--port {port} " in result.stdout
    assert f"http://localhost:{port}/docs" in result.stdout


@pytest.mark.parametrize("port", ["abc", "0", "70000", "80 --reload"])
def test_the_backend_refuses_a_port_that_is_not_one(tmp_path: Path, port: str) -> None:
    result = _run("start_backend.sh", tmp_path, MW_PORT=port)
    assert result.returncode == 1
    assert "MW_PORT must be a port number" in result.stdout
    assert "uvicorn" not in result.stdout


def test_the_frontend_calls_the_backend_on_mw_port(tmp_path: Path) -> None:
    result = _run("start_frontend.sh", tmp_path, MW_PORT="8100")
    assert "npm run dev api=http://localhost:8100/api/v1" in result.stdout
    assert "http://localhost:8100/docs" in result.stderr


def test_an_exported_api_url_wins_over_mw_port(tmp_path: Path) -> None:
    result = _run("start_frontend.sh", tmp_path, MW_PORT="8100", VITE_API_URL="http://api.test/api/v1")
    assert "npm run dev api=http://api.test/api/v1" in result.stdout


def test_a_new_frontend_env_file_names_the_variable_vite_reads(tmp_path: Path) -> None:
    result = _run("start_frontend.sh", tmp_path)
    assert result.returncode == 0, result.stderr
    env_file = tmp_path / "project" / "frontend" / ".env"
    assert env_file.read_text(encoding="utf-8") == "VITE_API_URL=http://localhost:8000/api/v1\n"
    assert "npm run dev api=\n" in result.stdout  # nothing exported, so frontend/.env decides
