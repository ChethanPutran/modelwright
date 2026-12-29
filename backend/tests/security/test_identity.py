"""ISS-0001 slice 2: stored API tokens, roles, and OIDC access tokens."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import APIRouter, Depends, FastAPI, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.api.routes import auth as auth_routes
from backend.core.platform.config import settings
from backend.core.tenancy.identity import auth, oidc
from backend.core.tenancy.identity import store as identity

ISSUER = "https://idp.example.test/realms/platform"
CLIENT_ID = "modelwright-ui"


def _app() -> FastAPI:
    api = APIRouter()

    @api.get("/jobs")
    async def jobs() -> list[str]:
        return []

    @api.post("/training/add")
    async def add_training() -> dict[str, bool]:
        return {"ok": True}

    @api.post("/model-studio/validate")
    async def validate() -> dict[str, bool]:
        return {"ok": True}

    @api.post("/deployment/deploy")
    async def deploy() -> dict[str, bool]:
        return {"ok": True}

    @api.put("/settings/")
    async def update_settings() -> dict[str, bool]:
        return {"ok": True}

    @api.get("/settings/")
    async def read_settings() -> dict[str, bool]:
        return {"ok": True}

    ws = APIRouter(prefix="/ws", dependencies=[Depends(auth.require_websocket_token)])

    @ws.websocket("/client/{client_id}")
    async def client(websocket: WebSocket, client_id: str) -> None:
        await websocket.accept(subprotocol=auth.websocket_subprotocol(websocket))
        await websocket.send_text(client_id)
        await websocket.close()

    app = FastAPI()
    app.add_middleware(auth.TokenAuthMiddleware, prefix="/api/v1")
    app.include_router(api, prefix="/api/v1")
    app.include_router(auth_routes.router, prefix="/api/v1")
    app.include_router(ws)
    return app


@pytest.fixture
def admin_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    asyncio.run(identity.reset_identity_store())
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    value = auth.new_token()
    monkeypatch.setattr(settings, "API_TOKENS", auth.hash_token(value))
    auth._oidc_cache.clear()
    yield value
    asyncio.run(identity.reset_identity_store())
    auth._oidc_cache.clear()


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_roles_decide_what_a_stored_token_may_do(admin_token: str) -> None:
    with TestClient(_app()) as client:
        admin = _bearer(admin_token)
        assert client.get("/api/v1/auth/me", headers=admin).json()["role"] == "admin"
        dev = client.post("/api/v1/auth/users", json={"name": "Dana", "role": "developer"}, headers=admin).json()
        created = client.post(
            "/api/v1/auth/tokens", json={"name": "laptop", "user_id": dev["id"]}, headers=admin
        ).json()
        token = created["token"]
        assert token.startswith(auth.TOKEN_PREFIX) and created["role"] == "developer"
        assert token not in str(client.get("/api/v1/auth/tokens?all_users=true", headers=admin).json())

        as_dev = _bearer(token)
        assert client.get("/api/v1/jobs", headers=as_dev).status_code == 200
        assert client.post("/api/v1/training/add", headers=as_dev).status_code == 200
        assert client.post("/api/v1/deployment/deploy", headers=as_dev).status_code == 403
        assert client.put("/api/v1/settings/", headers=as_dev).status_code == 403
        assert client.get("/api/v1/settings/", headers=as_dev).status_code == 403  # ISS-0699
        assert client.get("/api/v1/settings/", headers=admin).status_code == 200
        assert client.get("/api/v1/auth/users", headers=as_dev).status_code == 403
        assert client.get("/api/v1/auth/me", headers=as_dev).json()["name"] == "Dana"

        # A user's own tokens: at most their role; a viewer token reads and validates but does not write.
        assert (
            client.post("/api/v1/auth/tokens", json={"name": "x", "role": "admin"}, headers=as_dev).status_code == 400
        )
        viewer = client.post("/api/v1/auth/tokens", json={"name": "ci", "role": "viewer"}, headers=as_dev).json()
        as_viewer = _bearer(viewer["token"])
        assert client.get("/api/v1/jobs", headers=as_viewer).status_code == 200
        assert client.post("/api/v1/model-studio/validate", headers=as_viewer).status_code == 200
        assert client.post("/api/v1/training/add", headers=as_viewer).status_code == 403
        assert [t["name"] for t in client.get("/api/v1/auth/tokens", headers=as_dev).json()] == ["ci", "laptop"]

        # Demoting the owner limits their tokens; disabling or revoking stops them.
        client.patch(f"/api/v1/auth/users/{dev['id']}", json={"role": "viewer"}, headers=admin)
        assert client.post("/api/v1/training/add", headers=as_dev).status_code == 403
        assert client.delete(f"/api/v1/auth/tokens/{viewer['id']}", headers=as_dev).json()["state"] == "revoked"
        assert client.get("/api/v1/jobs", headers=as_viewer).status_code == 401
        client.patch(f"/api/v1/auth/users/{dev['id']}", json={"disabled": True}, headers=admin)
        assert client.get("/api/v1/jobs", headers=as_dev).status_code == 401
        assert client.get("/api/v1/jobs", headers=_bearer(auth.new_token())).status_code == 401


def test_expired_tokens_and_other_users_tokens(admin_token: str) -> None:
    with TestClient(_app()) as client:
        admin = _bearer(admin_token)
        a = client.post("/api/v1/auth/users", json={"name": "a", "role": "maintainer"}, headers=admin).json()
        b = client.post("/api/v1/auth/users", json={"name": "b", "role": "developer"}, headers=admin).json()
        assert client.post("/api/v1/auth/users", json={"name": "A", "role": "viewer"}, headers=admin).status_code == 400
        ta = client.post("/api/v1/auth/tokens", json={"name": "t", "user_id": a["id"]}, headers=admin).json()
        tb = client.post("/api/v1/auth/tokens", json={"name": "t", "user_id": b["id"]}, headers=admin).json()
        assert client.post("/api/v1/deployment/deploy", headers=_bearer(ta["token"])).status_code == 200
        # b may not revoke a's token or make tokens for a.
        assert client.delete(f"/api/v1/auth/tokens/{ta['id']}", headers=_bearer(tb["token"])).status_code == 403
        assert (
            client.post(
                "/api/v1/auth/tokens", json={"name": "t", "user_id": a["id"]}, headers=_bearer(tb["token"])
            ).status_code
            == 403
        )

    async def expire() -> None:
        store = identity.get_identity_store()
        async with store._session() as session, session.begin():
            row = await session.get(identity.ApiToken, ta["id"])
            assert row is not None
            row.expires_at = row.created_at

    asyncio.run(expire())
    asyncio.run(identity.reset_identity_store())
    with TestClient(_app()) as client:
        assert client.get("/api/v1/jobs", headers=_bearer(ta["token"])).status_code == 401
        states = {t["id"]: t["state"] for t in client.get("/api/v1/auth/tokens?all_users=true", headers=admin).json()}
        assert states[ta["id"]] == "expired"


def test_websockets_accept_stored_tokens(admin_token: str) -> None:
    with TestClient(_app()) as client:
        token = client.post("/api/v1/auth/tokens", json={"name": "ws"}, headers=_bearer(admin_token)).json()["token"]
        with client.websocket_connect("/ws/client/c1", subprotocols=[auth.WS_SUBPROTOCOL, token]) as socket:
            assert socket.receive_text() == "c1"
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect("/ws/client/c1", subprotocols=[auth.WS_SUBPROTOCOL, auth.new_token()]) as socket,
        ):
            socket.receive_text()


# --- OIDC ----------------------------------------------------------------------------------------------------------


def _key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture
def idp(admin_token: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[rsa.RSAPrivateKey]:
    key = _key()
    jwk = jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key(), as_dict=True)
    documents: dict[str, dict[str, Any]] = {
        f"{ISSUER}/.well-known/openid-configuration": {
            "issuer": ISSUER,
            "jwks_uri": f"{ISSUER}/certs",
            "authorization_endpoint": f"{ISSUER}/auth",
            "token_endpoint": f"{ISSUER}/token",
        },
        f"{ISSUER}/certs": {"keys": [{**jwk, "kid": "k1", "use": "sig", "alg": "RS256"}]},
    }
    monkeypatch.setattr(settings, "OIDC_ISSUER", ISSUER)
    monkeypatch.setattr(settings, "OIDC_CLIENT_ID", CLIENT_ID)
    monkeypatch.setattr(settings, "OIDC_ROLE_CLAIM", "realm_access.roles")
    monkeypatch.setattr(settings, "OIDC_DEFAULT_ROLE", "viewer")
    verifier = oidc.OidcVerifier(ISSUER, CLIENT_ID, "realm_access.roles", "viewer", fetch_json=documents.__getitem__)
    monkeypatch.setattr(oidc, "_verifier", verifier)
    yield key


def _jwt(key: rsa.RSAPrivateKey, roles: list[str] | None = None, kid: str = "k1", **claims: Any) -> str:
    now = int(time.time())
    payload: dict[str, Any] = {
        "iss": ISSUER,
        "aud": CLIENT_ID,
        "sub": "user-123",
        "preferred_username": "erin",
        "email": "erin@example.test",
        "iat": now,
        "exp": now + 300,
        **claims,
    }
    if roles is not None:
        payload["realm_access"] = {"roles": roles}
    return jwt.encode(payload, key, algorithm="RS256", headers={"kid": kid})


def test_oidc_access_tokens_sign_users_in_with_their_role(idp: rsa.RSAPrivateKey, admin_token: str) -> None:
    with TestClient(_app()) as client:
        config = client.get("/api/v1/auth/config").json()
        assert config["auth_enabled"] and config["oidc"]["client_id"] == CLIENT_ID
        assert config["oidc"]["token_endpoint"] == f"{ISSUER}/token"
        assert [r["id"] for r in config["roles"]] == ["viewer", "developer", "maintainer", "admin"]

        maintainer = _bearer(_jwt(idp, ["offline_access", "llm-platform:maintainer"]))
        me = client.get("/api/v1/auth/me", headers=maintainer).json()
        assert (me["name"], me["role"], me["via"]) == ("erin", "maintainer", "oidc")
        assert client.post("/api/v1/deployment/deploy", headers=maintainer).status_code == 200
        assert client.put("/api/v1/settings/", headers=maintainer).status_code == 403

        # No role claim: the default role (viewer).
        plain = _bearer(_jwt(idp, None, sub="user-456"))
        assert client.get("/api/v1/jobs", headers=plain).status_code == 200
        assert client.post("/api/v1/training/add", headers=plain).status_code == 403

        for bad in (
            _jwt(idp, ["admin"], aud="another-client"),
            _jwt(idp, ["admin"], iss="https://evil.example.test"),
            _jwt(idp, ["admin"], exp=int(time.time()) - 120),
            _jwt(_key(), ["admin"]),
            _jwt(idp, ["admin"], kid="unknown"),
        ):
            assert client.get("/api/v1/jobs", headers=_bearer(bad)).status_code == 401
        unsigned = jwt.encode({"iss": ISSUER, "aud": CLIENT_ID, "sub": "x", "exp": time.time() + 60}, "k", "HS256")
        assert client.get("/api/v1/jobs", headers=_bearer(unsigned)).status_code == 401

        # Signed-in users appear in the user list; disabling one refuses them once the short cache lapses.
        users = {u["subject"]: u for u in client.get("/api/v1/auth/users", headers=_bearer(admin_token)).json()}
        erin = users["oidc:user-123"]
        assert (erin["name"], erin["email"], erin["role"]) == ("erin", "erin@example.test", "maintainer")
        client.patch(f"/api/v1/auth/users/{erin['id']}", json={"disabled": True}, headers=_bearer(admin_token))
        auth._oidc_cache.clear()
        assert client.get("/api/v1/jobs", headers=maintainer).status_code == 401


def test_roles_from_claims_and_action_mapping() -> None:
    assert oidc.roles_from("viewer modelwright:admin other") == ["viewer", "admin"]
    assert oidc.roles_from("llm-platform:developer") == ["developer"]  # the prefix from before the rename
    assert oidc.roles_from(["Developer", 3]) == ["developer"]
    assert oidc.roles_from(None) == []
    assert oidc.claim({"a": {"b": ["x"]}}, "a.b") == ["x"]
    assert auth.action_for("GET", "/deployment/containers") == "read"
    assert auth.action_for("DELETE", "/deployment/containers/x") == "deploy"
    assert auth.action_for("POST", "/pipelines/validate") == "read"
    assert auth.action_for("POST", "/pipelines/execute") == "write"
    assert auth.action_for("POST", "/settings/reset") == "admin"
    assert auth.action_for("GET", "/settings/") == "admin"  # reading settings is for admins too (ISS-0699)
    assert auth.action_for("GET", "/settings/catalog") == "admin"
    assert auth.action_for("POST", "/settings/validate") == "read"  # checks a body, stores nothing
    assert auth.action_for("POST", "/recipes/rc_1/estimate") == "read"  # computes and stores nothing
    assert auth.action_for("POST", "/recipes/rc_1/run") == "write"
    assert auth.action_for("PUT", "/checkpoints/retention") == "deploy"
    assert auth.action_for("POST", "/sweeps") == "write"


@pytest.mark.asyncio
async def test_first_requests_at_the_same_moment_share_one_user(tmp_path: Path) -> None:
    """ISS-0657: both looked, found nobody and created the user; the second answered 503."""
    store = identity.IdentityStore(f"sqlite+aiosqlite:///{tmp_path / 'x.db'}")
    try:
        await store.ready()
        users = await asyncio.gather(*(store.upsert_user("env:admin", "admin", "admin") for _ in range(8)))
        assert len({u["id"] for u in users}) == 1
        assert len(await store.list_users()) == 1
        made = await asyncio.gather(*(store.create_user("bot", "viewer") for _ in range(4)), return_exceptions=True)
        assert all(isinstance(m, dict | identity.IdentityError) for m in made)
        assert len(await store.list_users()) == 2
    finally:
        await store.close()
