"""ISS-0001: API token authentication for HTTP routes and WebSockets."""

from __future__ import annotations

import pytest
from fastapi import APIRouter, Depends, FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.core.platform.config import settings
from backend.core.tenancy.identity import auth


def _app() -> FastAPI:
    api = APIRouter()

    @api.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.get("/jobs")
    async def jobs() -> list[str]:
        return []

    ws = APIRouter(prefix="/ws", dependencies=[Depends(auth.require_websocket_token)])

    @ws.websocket("/client/{client_id}")
    async def client(websocket: WebSocket, client_id: str) -> None:
        await websocket.accept(subprotocol=auth.websocket_subprotocol(websocket))
        await websocket.send_text(client_id)
        await websocket.close()

    app = FastAPI()
    app.add_middleware(auth.TokenAuthMiddleware, prefix="/api/v1")
    app.add_middleware(CORSMiddleware, allow_origins=["http://ui"], allow_methods=["*"], allow_headers=["*"])
    app.include_router(api, prefix="/api/v1")
    app.include_router(ws)
    return app


@pytest.fixture
def token(monkeypatch: pytest.MonkeyPatch) -> str:
    value = auth.new_token()
    monkeypatch.setattr(settings, "API_TOKENS", f"{auth.hash_token('lft_other')}, {auth.hash_token(value)}")
    return value


def test_requests_need_a_valid_token(token: str) -> None:
    client = TestClient(_app())
    assert client.get("/api/v1/jobs").status_code == 401
    assert client.get("/api/v1/jobs", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/v1/jobs", headers={"Authorization": f"Basic {token}"}).status_code == 401
    assert client.get("/api/v1/jobs", headers={"Authorization": f"Bearer {token}"}).status_code == 200


def test_health_and_cors_preflight_stay_open_and_401_is_readable_cross_origin(token: str) -> None:
    client = TestClient(_app())
    assert client.get("/api/v1/health").status_code == 200
    preflight = client.options(
        "/api/v1/jobs",
        headers={
            "Origin": "http://ui",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "authorization",
        },
    )
    assert preflight.status_code == 200
    denied = client.get("/api/v1/jobs", headers={"Origin": "http://ui"})
    assert denied.status_code == 401
    assert denied.headers["access-control-allow-origin"] == "http://ui"
    assert denied.headers["www-authenticate"] == "Bearer"


def test_websockets_take_the_token_as_a_subprotocol(token: str) -> None:
    client = TestClient(_app())
    for protocols in ([], [auth.WS_SUBPROTOCOL], [auth.WS_SUBPROTOCOL, "lft_wrong"], [token]):
        with (
            pytest.raises(WebSocketDisconnect) as closed,
            client.websocket_connect("/ws/client/c1", subprotocols=protocols),
        ):
            pass
        assert closed.value.code == 1008
    with pytest.raises(WebSocketDisconnect):  # a query parameter is not accepted (it would end up in access logs)
        with client.websocket_connect(f"/ws/client/c1?token={token}"):
            pass
    with client.websocket_connect("/ws/client/c1", subprotocols=[auth.WS_SUBPROTOCOL, token]) as ws:
        assert ws.accepted_subprotocol == auth.WS_SUBPROTOCOL
        assert ws.receive_text() == "c1"


def test_websockets_still_take_the_subprotocol_name_from_before_the_rename(token: str) -> None:
    client = TestClient(_app())
    with client.websocket_connect("/ws/client/c1", subprotocols=["llm-platform.bearer", token]) as ws:
        assert ws.accepted_subprotocol == "llm-platform.bearer"
        assert ws.receive_text() == "c1"


def test_no_tokens_configured_means_open(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "API_TOKENS", "")
    assert TestClient(_app()).get("/api/v1/jobs").status_code == 200


def test_malformed_setting_fails_instead_of_turning_auth_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "API_TOKENS", "lft_plaintext_token")
    with pytest.raises(auth.AuthConfigError):
        auth.check_configuration()
    client = TestClient(_app(), raise_server_exceptions=True)
    assert client.get("/api/v1/health").status_code == 200
    with pytest.raises(auth.AuthConfigError):  # protected routes fail closed
        client.get("/api/v1/jobs")
