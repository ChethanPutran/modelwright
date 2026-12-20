"""A Hub import reads its token secret on a worker, in a new event loop (ISS-0215).

A shared-memory worker runs every step in its own event loop. The process's cached secret store has an engine bound to
the loop that first used it, so the job reads through a store of its own.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from backend.core.features.data_sources.connections import SECRET_STAGE
from backend.core.features.stages import data_jobs
from backend.core.platform.config import settings
from backend.core.tenancy.secrets.store import SecretAccessError, get_secret_store, reset_secret_store

TOKEN = "hf_fake_token_value"


def test_the_import_reads_its_token_secret_from_another_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "RUNTIME_PATH", tmp_path)
    asyncio.run(reset_secret_store())

    async def api_process() -> None:  # the API creates the secret and keeps its cached store
        await get_secret_store().create(
            "p1", "HF_TOKEN", TOKEN, "project", None, "project", [SECRET_STAGE], ("u1", "Asha")
        )

    async def worker_step() -> str:  # a new loop, as on a worker
        return await data_jobs.read_secret("p1", "HF_TOKEN", "run #1 · Hub import")

    async def refused_step() -> str:
        return await data_jobs.read_secret("p1", "OTHER", "run #1 · Hub import")

    asyncio.run(api_process())
    assert asyncio.run(worker_step()) == TOKEN
    assert asyncio.run(worker_step()) == TOKEN  # and again, in yet another loop
    with pytest.raises(SecretAccessError):
        asyncio.run(refused_step())
    asyncio.run(reset_secret_store())
