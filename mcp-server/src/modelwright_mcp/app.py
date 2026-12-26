"""The HTTP app: the MCP endpoint at ``/mcp`` behind a bearer-token check and the library's ``Host`` header check."""

from __future__ import annotations

import hmac

from mcp.server.transport_security import TransportSecuritySettings
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from modelwright_mcp.config import Config
from modelwright_mcp.gateway import Gateway
from modelwright_mcp.tools import build_server

UNAUTHORIZED = 401
MAX_REQUEST_BYTES = 256 * 1024  # tool arguments are a few short strings


class RequireToken:
    """Answers 401 to every HTTP request without the MCP token; nothing behind it sees such a request."""

    def __init__(self, app: ASGIApp, token: str) -> None:
        self._app = app
        self._token = token.encode()

    def _is_allowed(self, scope: Scope) -> bool:
        sent = Headers(scope=scope).getlist("authorization")
        if len(sent) != 1:
            return False
        scheme, _, token = sent[0].partition(" ")
        return scheme.lower() == "bearer" and hmac.compare_digest(token.strip().encode(), self._token)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan" or (scope["type"] == "http" and self._is_allowed(scope)):
            await self._app(scope, receive, send)
            return
        if scope["type"] != "http":  # this server has no WebSocket: close instead of answering
            await send({"type": "websocket.close"})
            return
        response = JSONResponse(
            {"error": "Send the MCP server's token as Authorization: Bearer <token>."},
            status_code=UNAUTHORIZED,
            headers={"WWW-Authenticate": "Bearer"},
        )
        await response(scope, receive, send)


def build_app(config: Config, gateway: Gateway | None = None) -> ASGIApp:
    """The ASGI app for ``config``. Stateless: the client opens a new connection for every call."""
    server = build_server(gateway or Gateway(config))
    app = server.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        max_request_body_size=MAX_REQUEST_BYTES,
        transport_security=TransportSecuritySettings(allowed_hosts=config.allowed_hosts),
        host=config.host,
    )
    return RequireToken(app, config.mcp_token)
