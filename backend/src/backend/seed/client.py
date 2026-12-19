"""The API the activity areas of the demo go through: the app itself, called in-process over ASGI.

Records made this way take the same path as a user's clicks: the routes' validation, the services, the stores and
the auth middleware (which writes the audit log). ``running_app`` starts the app's lifespan (orchestrator, samplers)
when the seed runs as a command; when the server seeds itself on first start, its lifespan is already running.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI

from backend.core.platform.config import settings

logger = logging.getLogger(__name__)

SEED_USER_AGENT = "modelwright-demo-seed"
REQUEST_TIMEOUT_SECONDS = 120.0
OK_STATUSES = range(200, 300)
# Polls that may fail in a row before ``wait_for`` gives up: under load SQLite can answer "database is locked" and the
# auth middleware then refuses the request (ISS-0221); the next poll usually succeeds.
POLL_RETRIES = 5


class SeedApiError(RuntimeError):
    """A request of the demo seed was refused; the message has the route's answer."""


class SeedClient:
    """Calls the app's API as the demo project (``X-Project-Id``); every error is a ``SeedApiError``."""

    def __init__(self, http: httpx.AsyncClient, project_id: str) -> None:
        self.http = http
        self.project_id = project_id

    async def call(self, method: str, path: str, body: Any = None, **kwargs: Any) -> Any:
        """The JSON answer of ``method path`` (None for an empty answer)."""
        headers = {"X-Project-Id": self.project_id, **kwargs.pop("headers", {})}
        response = await self.http.request(
            method, f"{settings.API_V1_PREFIX}{path}", json=body, headers=headers, **kwargs
        )
        if response.status_code not in OK_STATUSES:
            raise SeedApiError(f"{method} {path} answered {response.status_code}: {response.text[:500]}")
        return response.json() if response.content else None

    async def get(self, path: str, **kwargs: Any) -> Any:
        return await self.call("GET", path, **kwargs)

    async def post(self, path: str, body: Any = None, **kwargs: Any) -> Any:
        return await self.call("POST", path, body, **kwargs)

    async def put(self, path: str, body: Any = None) -> Any:
        return await self.call("PUT", path, body)

    async def patch(self, path: str, body: Any = None) -> Any:
        return await self.call("PATCH", path, body)

    async def delete(self, path: str) -> Any:
        return await self.call("DELETE", path)

    async def wait_for(self, path: str, done: Any, timeout: float, poll: float = 1.0) -> Any:
        """GET ``path`` until ``done(answer)``; SeedApiError after ``timeout`` seconds."""
        waited = 0.0
        failures = 0
        while True:
            try:
                answer = await self.get(path)
            except SeedApiError as exc:
                failures += 1
                if failures > POLL_RETRIES:
                    raise
                logger.warning("Polling %s failed (%d of %d), retrying: %s", path, failures, POLL_RETRIES, exc)
                await asyncio.sleep(poll)
                waited += poll
                continue
            failures = 0
            if done(answer):
                return answer
            if waited >= timeout:
                raise SeedApiError(f"{path} was not done after {timeout:.0f} s: {str(answer)[:300]}")
            await asyncio.sleep(poll)
            waited += poll


def app() -> FastAPI:
    """The API application (imported late: importing it sets up logging and the routes)."""
    from backend.main import app as api

    return api


@asynccontextmanager
async def running_app(start: bool) -> AsyncIterator[FastAPI]:
    """The app, with its lifespan started here when ``start`` (the command line) and stopped afterwards."""
    api = app()
    if not start:
        yield api
        return
    async with api.router.lifespan_context(api):
        yield api


@asynccontextmanager
async def seed_client(api: FastAPI, project_id: str) -> AsyncIterator[SeedClient]:
    """A client of ``api`` acting in ``project_id``."""
    transport = httpx.ASGITransport(app=api)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://demo-seed",
        headers={"User-Agent": SEED_USER_AGENT},
        timeout=REQUEST_TIMEOUT_SECONDS,
    ) as http:
        yield SeedClient(http, project_id)
