"""Who may call the server: the token, the Host header, and the settings it refuses to start with."""

from __future__ import annotations

import asyncio
import logging

import httpx2
import pytest
from modelwright_mcp import main as command
from modelwright_mcp.config import ConfigError, load
from starlette.types import ASGIApp

from tests.conftest import MCP_TOKEN, SERVER_URL, FakeModelwright, make_app, running

LIST_TOOLS = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
ACCEPT = {"Accept": "application/json, text/event-stream"}


def _post(app: ASGIApp, headers: dict[str, str], path: str = "/mcp") -> httpx2.Response:
    async def go() -> httpx2.Response:
        async with (
            running(app) as started,
            httpx2.AsyncClient(transport=httpx2.ASGITransport(app=started)) as http,
        ):
            return await http.post(f"{SERVER_URL}{path}", json=LIST_TOOLS, headers={**ACCEPT, **headers})

    return asyncio.run(go())


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong"},
        {"Authorization": f"Bearer {MCP_TOKEN}x"},
        {"Authorization": f"Basic {MCP_TOKEN}"},
        {"Authorization": MCP_TOKEN},
        {"Authorization": "Bearer "},
    ],
)
@pytest.mark.parametrize("path", ["/mcp", "/other"])
def test_a_missing_or_wrong_token_is_401(api: FakeModelwright, headers: dict[str, str], path: str) -> None:
    response = _post(make_app(api), headers, path)
    assert response.status_code == 401 and response.headers["www-authenticate"] == "Bearer"
    assert MCP_TOKEN not in response.text and api.calls == []


def test_the_right_token_needs_no_session(api: FakeModelwright) -> None:
    response = _post(make_app(api), {"Authorization": f"Bearer {MCP_TOKEN}"})
    assert response.status_code == 200 and len(response.json()["result"]["tools"]) == 12
    assert "mcp-session-id" not in response.headers


def test_an_unknown_host_header_is_refused_and_a_configured_one_is_not(api: FakeModelwright) -> None:
    docker = {"Authorization": f"Bearer {MCP_TOKEN}", "Host": "host.docker.internal:9101"}
    assert _post(make_app(api), docker).status_code == 421
    assert _post(make_app(api, extra_hosts=("host.docker.internal",)), docker).status_code == 200
    evil = {**docker, "Host": "evil.example"}
    assert _post(make_app(api, extra_hosts=("host.docker.internal",)), evil).status_code == 421


def test_a_browser_page_is_refused(api: FakeModelwright) -> None:
    headers = {"Authorization": f"Bearer {MCP_TOKEN}", "Origin": "https://evil.example"}
    assert _post(make_app(api), headers).status_code == 403


def test_the_defaults_listen_on_this_machine_only() -> None:
    config = load({"MW_MCP_TOKEN": MCP_TOKEN})
    assert (config.host, config.port, config.url) == ("127.0.0.1", 9101, "http://127.0.0.1:8100/api/v1")
    assert config.token is None and MCP_TOKEN not in repr(config)


@pytest.mark.parametrize(
    ("env", "names"),
    [
        ({}, "MW_MCP_TOKEN"),
        ({"MW_MCP_TOKEN": "x" * 31}, "MW_MCP_TOKEN"),
        ({"MW_MCP_TOKEN": MCP_TOKEN, "MW_TOKEN": MCP_TOKEN}, "two different tokens"),
        ({"MW_MCP_TOKEN": MCP_TOKEN, "MW_MCP_PORT": "http"}, "MW_MCP_PORT"),
        ({"MW_MCP_TOKEN": MCP_TOKEN, "MW_MCP_PORT": "70000"}, "MW_MCP_PORT"),
    ],
)
def test_it_does_not_start_with_unsafe_or_wrong_settings(env: dict[str, str], names: str) -> None:
    with pytest.raises(ConfigError, match=names) as refused:
        load(env)
    assert MCP_TOKEN not in str(refused.value)


def test_the_command_takes_no_arguments_and_refuses_a_missing_token(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(command, "serve", lambda config: pytest.fail("it started"))
    monkeypatch.setattr("sys.argv", ["modelwright-mcp", "--token", MCP_TOKEN])
    with caplog.at_level(logging.INFO):
        assert command.main() == 2
        monkeypatch.setattr("sys.argv", ["modelwright-mcp"])
        monkeypatch.setenv("MW_MCP_TOKEN", "short-secret")
        assert command.main() == 2
    assert MCP_TOKEN not in caplog.text and "short-secret" not in caplog.text
