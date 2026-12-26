"""A fake Modelwright API and a real MCP client talking to the real server app, all in this process (no sockets)."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx
import httpx2
import pytest
from mcp import Client as McpClient
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult
from modelwright_mcp.app import build_app
from modelwright_mcp.config import Config
from modelwright_mcp.gateway import Gateway
from starlette.applications import Starlette
from starlette.types import ASGIApp

MCP_TOKEN = "mcp-token-0123456789-0123456789-0123456789"
API_TOKEN = "lft_the-modelwright-token"
RUN_ID = "0e7c3d0a-4a43-4c39-9a1e-6e6c1b0f2b12"
SERVER_URL = "http://127.0.0.1:9101"


@dataclass
class FakeModelwright:
    """Answers ``"METHOD /path"`` with a set body or (status, body); keeps every request it got."""

    answers: dict[str, Any] = field(default_factory=dict)
    requests: list[httpx.Request] = field(default_factory=list)
    release: threading.Event = field(default_factory=threading.Event)
    slow: set[str] = field(default_factory=set)
    is_down: bool = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.is_down:
            raise httpx.ConnectError("connection refused")
        key = f"{request.method} {request.url.path.removeprefix('/api/v1')}"
        if key in self.slow:
            self.release.wait(10)
        answer = self.answers.get(key, (404, {"detail": "Not Found"}))
        status, body = answer if isinstance(answer, tuple) else (200, answer)
        return httpx.Response(status, json=body)

    @property
    def calls(self) -> list[str]:
        return [f"{r.method} {r.url.path.removeprefix('/api/v1')}" for r in self.requests]


@pytest.fixture
def api() -> Iterator[FakeModelwright]:
    fake = FakeModelwright()
    yield fake
    fake.release.set()


def make_app(api: FakeModelwright, call_seconds: float = 5.0, extra_hosts: tuple[str, ...] = ()) -> ASGIApp:
    config = Config(mcp_token=MCP_TOKEN, token=API_TOKEN, project="p_demo", extra_hosts=extra_hosts)
    http = httpx.Client(transport=httpx.MockTransport(api), timeout=call_seconds)
    return build_app(config, Gateway(config, http, call_seconds))


@asynccontextmanager
async def running(app: Any) -> AsyncIterator[ASGIApp]:
    """The app with its lifespan started, as uvicorn runs it."""
    inner = app._app
    assert isinstance(inner, Starlette)
    async with inner.router.lifespan_context(inner):
        yield app


@asynccontextmanager
async def connected(app: ASGIApp) -> AsyncIterator[McpClient]:
    headers = {"Authorization": f"Bearer {MCP_TOKEN}"}
    async with (
        running(app) as started,
        httpx2.AsyncClient(transport=httpx2.ASGITransport(app=started), headers=headers) as http,
        McpClient(streamable_http_client(f"{SERVER_URL}/mcp", http_client=http)) as client,
    ):
        yield client


Call = Callable[..., CallToolResult]


@pytest.fixture
def call(api: FakeModelwright) -> Call:
    """``call(tool, **arguments)`` through a real client; it checks the result against the tool's output schema."""

    def run(tool: str, *, call_seconds: float = 5.0, **arguments: Any) -> CallToolResult:
        async def scenario() -> CallToolResult:
            async with connected(make_app(api, call_seconds)) as client:
                return await client.call_tool(tool, arguments)

        return asyncio.run(scenario())

    return run


def data(result: CallToolResult) -> dict[str, Any]:
    assert not result.is_error, result.content
    assert isinstance(result.structured_content, dict)
    assert json.loads(text(result)) == result.structured_content  # clients that read only text get the same object
    return result.structured_content


def text(result: CallToolResult) -> str:
    block = result.content[0]
    assert block.type == "text"
    return block.text


def error(result: CallToolResult) -> str:
    assert result.is_error
    return text(result)


def in_session[T](app: ASGIApp, scenario: Callable[[McpClient], Awaitable[T]]) -> T:
    async def go() -> T:
        async with connected(app) as client:
            return await scenario(client)

    return asyncio.run(go())


def release_soon(api: FakeModelwright) -> None:
    """Let a held request end shortly after the tool has given up, so the test does not wait for its thread."""
    timer = threading.Timer(0.5, api.release.set)
    timer.daemon = True
    timer.start()
