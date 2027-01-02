"""Processes opening one new SQLite database at the same moment migrate it one at a time (ISS-0286).

A stack's first start runs the API, the coordinator and the workers against one empty ``runs.db``. Each used to run
every migration; the loser died with ``table pipeline_runs already exists`` and its run store stayed off.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest
from alembic.runtime.migration import MigrationContext
from sqlalchemy import create_engine, inspect

from backend.core.platform.database import base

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


def test_an_interrupted_migration_leaves_nothing_behind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A server stopped halfway through its first migration can be started again."""
    url = f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}"

    async def open_database() -> None:
        engine = base.create_engine(url)
        try:
            await base.migrate_engine(engine)
        finally:
            await engine.dispose()

    def tables() -> set[str]:
        engine = create_engine(f"sqlite:///{tmp_path / 'runs.db'}")
        try:
            return set(inspect(engine).get_table_names())
        finally:
            engine.dispose()

    run_migrations = MigrationContext.run_migrations

    def stopped_after_the_tables(self: MigrationContext, **kw: object) -> None:
        run_migrations(self, **kw)
        raise asyncio.CancelledError

    with monkeypatch.context() as patched, pytest.raises(asyncio.CancelledError):
        patched.setattr(MigrationContext, "run_migrations", stopped_after_the_tables)
        asyncio.run(open_database())
    assert tables() == set()
    asyncio.run(open_database())
    assert "pipeline_runs" in tables()


def test_threads_with_loops_of_their_own_migrate_one_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A step's thread opens a store while the API does: Alembic's globals are shared by both (ISS-0734)."""
    inside, most = 0, 0
    migrate = base.migrate

    def watched(connection: object) -> None:
        nonlocal inside, most
        inside += 1
        most = max(most, inside)
        time.sleep(0.1)
        try:
            migrate(connection)  # type: ignore[arg-type]
        finally:
            inside -= 1

    monkeypatch.setattr(base, "migrate", watched)
    failures: list[BaseException] = []

    def open_database(number: int) -> None:
        async def main() -> None:
            engine = base.create_engine(f"sqlite+aiosqlite:///{tmp_path / f'{number}.db'}")
            try:
                await base.migrate_engine(engine)
            finally:
                await engine.dispose()

        try:
            asyncio.run(main())
        except BaseException as exc:  # reported to the test's thread
            failures.append(exc)

    threads = [threading.Thread(target=open_database, args=(n,), daemon=True) for n in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)

    assert not any(t.is_alive() for t in threads) and not failures and most == 1
