"""Processes opening one new SQLite database at the same moment migrate it one at a time (ISS-0286).

A stack's first start runs the API, the coordinator and the workers against one empty ``runs.db``. Each used to run
every migration; the loser died with ``table pipeline_runs already exists`` and its run store stayed off.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import time
from pathlib import Path

from sqlalchemy import create_engine, inspect

PROCESSES = 4
ROUNDS = 3

CHILD = textwrap.dedent(
    """
    import asyncio, sys, time
    from pathlib import Path
    from sqlalchemy.ext.asyncio import create_async_engine
    from backend.core.platform.database.base import migrate_engine

    db, go = sys.argv[1], Path(sys.argv[2])

    async def main() -> None:
        engine = create_async_engine(f"sqlite+aiosqlite:///{db}")
        while not go.exists():  # every process is imported and ready before any starts
            time.sleep(0.002)
        await migrate_engine(engine)
        await engine.dispose()

    asyncio.run(main())
    """
)


def _round(folder: Path, number: int) -> list[subprocess.CompletedProcess[str]]:
    db, go = folder / f"runs{number}.db", folder / f"go{number}"
    children = [
        subprocess.Popen(
            [sys.executable, "-c", CHILD, str(db), str(go)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(PROCESSES)
    ]
    time.sleep(3)  # imports (SQLAlchemy, Alembic, the models) finish; the children now spin on the go file
    go.touch()
    results = []
    for child in children:
        out, err = child.communicate(timeout=120)
        results.append(subprocess.CompletedProcess(child.args, child.returncode, out, err))
    return results


def test_processes_migrating_one_new_database_at_once_all_succeed(tmp_path: Path) -> None:
    for number in range(ROUNDS):
        results = _round(tmp_path, number)
        failures = [r.stderr[-600:] for r in results if r.returncode != 0]
        assert not failures, failures
        tables = set(inspect(create_engine(f"sqlite:///{tmp_path / f'runs{number}.db'}")).get_table_names())
        assert {"pipeline_runs", "alembic_version"} <= tables


def test_a_second_open_of_a_migrated_database_changes_nothing(tmp_path: Path) -> None:
    first = _round(tmp_path, 0)
    assert all(r.returncode == 0 for r in first), [r.stderr[-400:] for r in first]
    db = tmp_path / "runs0.db"
    again = subprocess.run(
        [sys.executable, "-c", CHILD, str(db), str(tmp_path / "go0")], capture_output=True, text=True, timeout=120
    )
    assert again.returncode == 0, again.stderr[-600:]
