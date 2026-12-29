"""API token authentication (ISS-0001, d17 §3 first slice).

Tokens are random strings handed to people or scripts; the server keeps only their sha256 hashes, in the
``API_TOKENS`` setting (comma separated, ``sha256:<hex>``). When the setting is empty authentication is off, as before,
and the server logs a warning at startup. OIDC sign-in and per-project roles are later steps of d17.

Create a token::

    cd backend && .venv/bin/python -m backend.core.tenancy.identity.auth

HTTP requests to the API send ``Authorization: Bearer <token>``. Browsers cannot set headers on WebSockets, so they
offer two subprotocols, ``modelwright.bearer`` and the token (``new WebSocket(url, ["modelwright.bearer", token])``);
the server accepts with ``modelwright.bearer`` (or ``llm-platform.bearer``, the name before the rename, if that was
offered). Unlike a query parameter, this keeps the token out of access logs.

Slice 2 (d17 §9): a bearer token is one of

- a hash listed in ``API_TOKENS``: the bootstrap admin (``local:admin``);
- a personal token created through ``/auth/tokens`` (``core/tenancy/identity.py``), with the role of the token and its owner;
- an OIDC access token (a JWT), when ``OIDC_ISSUER`` is set (``core/oidc.py``).

Authentication is on when ``API_TOKENS`` or ``OIDC_ISSUER`` is set. Each request then needs the role for its action:
reads need ``viewer``; creating, editing and running need ``developer``; deployments need ``maintainer``; settings and
other people's users and tokens need ``admin``. The principal is left in ``request.state.principal``.

Requests act in one project (ISS-0045), named by the ``X-Project-Id`` header (``default`` when absent). The role
checked is the caller's role in that project (``IdentityStore.project_role``), and the project is left in
``request.state.project_id`` for the routes that list or open runs, graphs and datasets. ``/auth`` and ``/projects``
are not project-scoped: they check the platform role.
"""

from __future__ import annotations

import hmac
import logging
import re
import secrets
import time
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

import anyio
from fastapi import HTTPException, Request, WebSocket, WebSocketException, status
from sqlalchemy.exc import SQLAlchemyError
from starlette.responses import JSONResponse

from backend.core.platform.config import settings
from backend.core.tenancy.audit import events as audit_events
from backend.core.tenancy.audit.store import AuditRecord, get_audit_store
from backend.core.tenancy.identity import oidc
from backend.core.tenancy.identity.store import (
    ANONYMOUS,
    ENV_ADMIN,
    TOKEN_PREFIX,
    Action,
    Principal,
    get_identity_store,
    hash_token,
    new_token,
)
from backend.core.tenancy.projects import DEFAULT_PROJECT, request_project

logger = logging.getLogger(__name__)

WS_SUBPROTOCOL = "modelwright.bearer"
LEGACY_WS_SUBPROTOCOL = "llm-platform.bearer"  # clients built before the rename to Modelwright
_HASH = re.compile(r"^sha256:[0-9a-f]{64}$")
# Paths under the API prefix that stay open: load balancers and compose health checks call them.
OPEN_PATHS = ("/health", "/auth/config", "/auth/invites/accept")  # accept: the invite token is the credential
# POST routes that only compute an answer from the request body: viewers may call them.
READ_ONLY_POSTS = (
    "/data-pipelines/code",
    "/experiments/estimate",
    "/model-studio/validate",
    "/model-studio/codegen",
    "/model-studio/code-sync",
    "/pipelines/validate",
    "/pipelines/inputs",
    "/settings/validate",
    "/tokenization/encode",
    "/tokenization/decode",
)
READ_ONLY_POST_PREFIX, READ_ONLY_POST_SUFFIX = "/recipes/", "/estimate"
JWT_DOTS = 2  # header.payload.signature
PROJECT_HEADER = b"x-project-id"
# Check the platform role; the routes handle projects themselves (the audit log and compute are workspace-wide).
UNSCOPED_PREFIXES = ("/auth/", "/projects", "/audit/", "/compute/")
OIDC_CACHE_SECONDS = 60
OIDC_CACHE_SIZE = 1000

Scope = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]
Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


class AuthConfigError(ValueError):
    """``API_TOKENS`` holds something that is not a token hash."""


def token_hashes(raw: str | None = None) -> list[str]:
    """Parse the configured hashes; a malformed entry is an error (never silently turns authentication off)."""
    raw = settings.API_TOKENS if raw is None else raw
    entries = [e.strip() for e in re.split(r"[,\s]+", raw or "") if e.strip()]
    bad = [e for e in entries if not _HASH.match(e)]
    if bad:
        raise AuthConfigError(
            f"API_TOKENS must list sha256:<64 hex> hashes; {len(bad)} entry(ies) are not. "
            "Create tokens with `python -m backend.core.tenancy.identity.auth` and put only the hash in the setting."
        )
    return entries


def auth_enabled() -> bool:
    return bool(token_hashes()) or oidc.oidc_enabled()


def _env_token(token: str) -> bool:
    presented = hash_token(token)
    return any(hmac.compare_digest(presented, h) for h in token_hashes())


# OIDC tokens verified recently: token hash -> (principal, monotonic expiry). Saves a signature check and a database
# write per request; a disabled user is refused again within OIDC_CACHE_SECONDS.
_oidc_cache: dict[str, tuple[Principal, float]] = {}


async def _oidc_principal(token: str) -> Principal | None:
    key = hash_token(token)
    cached = _oidc_cache.get(key)
    if cached and cached[1] > time.monotonic():
        return cached[0]
    verifier = oidc.get_verifier()
    try:
        claims = await anyio.to_thread.run_sync(verifier.verify, token)
        principal = verifier.principal(claims)
    except oidc.OidcError as exc:
        logger.info("OIDC token refused: %s", exc)
        return None
    except OSError as exc:  # the provider could not be reached
        logger.error("OIDC provider unreachable: %s", exc)
        return None
    user = await get_identity_store().upsert_user(principal.subject, principal.name, principal.role, principal.email)
    if user["disabled"]:
        return None
    principal = Principal(**{**principal.__dict__, "user_id": user["id"]})
    if len(_oidc_cache) >= OIDC_CACHE_SIZE:
        _oidc_cache.clear()
    lifetime = min(OIDC_CACHE_SECONDS, max(0.0, float(claims["exp"]) - time.time()))
    _oidc_cache[key] = (principal, time.monotonic() + lifetime)
    return principal


async def authenticate(token: str | None) -> Principal | None:
    """The caller behind a bearer token; ANONYMOUS (an admin) when authentication is off; None when refused."""
    if not auth_enabled():
        return ANONYMOUS
    if not token:
        return None
    if _env_token(token):
        return ENV_ADMIN
    try:
        if token.startswith(TOKEN_PREFIX):
            return await get_identity_store().principal_for_token_hash(hash_token(token))
        if token.count(".") == JWT_DOTS and oidc.oidc_enabled():
            return await _oidc_principal(token)
    except SQLAlchemyError as exc:
        logger.error("Identity store unavailable, refusing the request: %s", exc)
    return None


def action_for(method: str, path: str) -> Action:
    """The action a request performs; ``path`` is relative to the API prefix."""
    if path.startswith("/settings") and path.rstrip("/") not in READ_ONLY_POSTS:
        # Settings hold the installation's hosts, buckets, paths and limits: only admins read them (ISS-0699).
        return "admin"
    if method in ("GET", "HEAD") or (method == "POST" and path.rstrip("/") in READ_ONLY_POSTS):
        return "read"
    if method == "POST" and path.startswith(READ_ONLY_POST_PREFIX) and path.rstrip("/").endswith(READ_ONLY_POST_SUFFIX):
        return "read"  # a recipe estimate computes and stores nothing
    if path.startswith("/auth/"):
        return "read"  # the routes check ownership and the admin role themselves
    if (
        path.startswith("/notifications")
        or path.startswith("/notification-settings")
        or path.rstrip("/") in ("/onboarding/dismiss", "/onboarding/tour/complete")
    ):
        return "read"  # one's own read marks and first-run choice change nothing anyone else sees
    if path.startswith("/plugins"):
        return "admin"  # plugin code runs in the API process, so only admins register, enable or approve plugins
    if path.startswith("/deployment") or path.startswith("/rollouts"):
        return "deploy"
    if path.startswith("/secrets"):
        return "deploy"  # maintainers and above manage secrets (d17 §9)
    if path.startswith("/checkpoints/retention"):
        return "deploy"  # the project's retention policy deletes checkpoints of every later run: maintainers
    return "write"


def check_configuration() -> None:
    """Called at startup: fail on a malformed setting, warn when authentication is off."""
    if oidc.oidc_enabled() and not settings.OIDC_CLIENT_ID:
        raise AuthConfigError("OIDC_ISSUER is set but OIDC_CLIENT_ID is empty")
    if auth_enabled():
        logger.info(
            "API authentication is on (%d bootstrap token(s), OIDC %s)",
            len(token_hashes()),
            settings.OIDC_ISSUER or "off",
        )
    else:
        logger.warning(
            "API authentication is OFF (API_TOKENS and OIDC_ISSUER are empty): anyone who can reach the API can "
            "use it. Keep the port on localhost or set API_TOKENS (see SECURITY.md)."
        )


def current_principal(request: Request) -> Principal:
    """Route dependency: the caller the middleware authenticated (ANONYMOUS outside the API prefix)."""
    principal: Principal | None = getattr(request.state, "principal", None)
    return principal or ANONYMOUS


def current_project(request: Request) -> str:
    """Route dependency: the project the request acts in (``default`` outside the API prefix)."""
    project_id: str | None = getattr(request.state, "project_id", None)
    return project_id or DEFAULT_PROJECT


def require(principal: Principal, action: Action) -> None:
    if not principal.can(action):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Your role ({principal.role}) does not allow this ({action})",
        )


def _header(headers: list[tuple[bytes, bytes]], wanted: bytes) -> str | None:
    for name, value in headers:
        if name.lower() == wanted:
            return value.decode("latin-1").strip() or None
    return None


def _bearer(headers: list[tuple[bytes, bytes]]) -> str | None:
    for name, value in headers:
        if name.lower() == b"authorization":
            scheme, _, token = value.decode("latin-1").partition(" ")
            return token.strip() if scheme.lower() == "bearer" else None
    return None


class TokenAuthMiddleware:
    """Authenticates API requests and checks the role for their action. CORS preflight and open paths pass."""

    def __init__(self, app: ASGIApp, prefix: str) -> None:
        self.app = app
        self.prefix = prefix.rstrip("/")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not self._protected(scope):
            await self.app(scope, receive, send)
            return
        principal = await authenticate(_bearer(scope.get("headers", [])))
        if principal is None:
            response = JSONResponse(
                {"detail": "Authentication required: send a valid API token (Authorization: Bearer <token>)"},
                status_code=status.HTTP_401_UNAUTHORIZED,
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, send)
            return
        path = scope["path"][len(self.prefix) :]
        method = scope.get("method", "GET")
        audited = audit_events.match(method, path)
        project_id = _header(scope.get("headers", []), PROJECT_HEADER) or DEFAULT_PROJECT
        unscoped = path.startswith(UNSCOPED_PREFIXES)
        if not unscoped:
            try:
                role = await get_identity_store().project_role(principal, project_id)
            except SQLAlchemyError as exc:  # a busy or unreachable store is not a missing membership (ISS-0221)
                logger.error("Identity store unavailable, answering 503: %s", exc)
                response = JSONResponse(
                    {"detail": "The database is busy or unavailable; try again in a moment"},
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    headers={"Retry-After": "2"},
                )
                await response(scope, receive, send)
                return
            if role is None:
                response = JSONResponse(
                    {"detail": f"Project {project_id!r} does not exist or you are not a member"},
                    status_code=status.HTTP_403_FORBIDDEN,
                )
                await response(scope, receive, send)
                await _record_audit(scope, audited, principal, project_id, status.HTTP_403_FORBIDDEN)
                return
            principal = principal.acting_as(role)
        event_project = None if unscoped else project_id
        action = action_for(method, path)
        if not principal.can(action):
            response = JSONResponse(
                {"detail": f"Your role ({principal.role}) does not allow this ({action})"},
                status_code=status.HTTP_403_FORBIDDEN,
            )
            await response(scope, receive, send)
            await _record_audit(scope, audited, principal, event_project, status.HTTP_403_FORBIDDEN)
            return
        state = scope.setdefault("state", {})
        state["principal"], state["project_id"] = principal, project_id
        token = request_project.set(project_id)
        sent: dict[str, int] = {}

        async def send_and_note_status(message: MutableMapping[str, Any]) -> None:
            if message["type"] == "http.response.start":
                sent["status"] = int(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, send_and_note_status if audited else send)
        finally:
            request_project.reset(token)
            if audited:
                status_code = sent.get("status", status.HTTP_500_INTERNAL_SERVER_ERROR)
                await _record_audit(scope, audited, principal, event_project, status_code)

    def _protected(self, scope: Scope) -> bool:
        path: str = scope.get("path", "")
        if scope.get("method") == "OPTIONS" or not path.startswith(self.prefix + "/"):
            return False
        return path[len(self.prefix) :] not in OPEN_PATHS


async def _record_audit(
    scope: Scope,
    audited: audit_events.AuditMatch | None,
    principal: Principal,
    project_id: str | None,
    status_code: int,
) -> None:
    """Append the audit event of an audited request; details the route added (``audit_events.annotate``) win.

    A failure to write is logged, never turned into an error for a request that has already been answered."""
    if audited is None:
        return
    details: dict[str, Any] = scope.get("state", {}).get(audit_events.AUDIT_STATE_KEY, {})
    headers = scope.get("headers", [])
    client = scope.get("client")
    record = AuditRecord(
        actor_id=principal.user_id or principal.subject,
        actor_name=principal.name,
        action=details.get("action", audited.rule.action),
        resource_type=audited.rule.resource_type,
        resource_id=details.get("resource_id", audited.resource_id),
        resource_label=details.get("resource_label", ""),
        summary=details.get("summary", ""),
        project_id=audited.project_id or project_id,
        ip=client[0] if client else None,
        client=audit_events.client_label(_header(headers, b"user-agent")),
        outcome=audit_events.outcome_for(status_code),
        request_id=_header(headers, b"x-request-id") or f"req_{secrets.token_hex(4)}",
        changes=details.get("changes", {}),
        context=details.get("context", {}),
    )
    try:
        await get_audit_store().record(record)
    except SQLAlchemyError as exc:
        logger.error("Could not record the audit event %s on %s: %s", record.action, record.resource_type, exc)


def _offered_protocols(websocket: WebSocket) -> list[str]:
    raw = websocket.headers.get("sec-websocket-protocol", "")
    return [p.strip() for p in raw.split(",") if p.strip()]


def websocket_subprotocol(websocket: WebSocket) -> str | None:
    """The subprotocol to accept with: ours when the client offered it (browsers fail the handshake otherwise)."""
    offered = _offered_protocols(websocket)
    return next((p for p in (WS_SUBPROTOCOL, LEGACY_WS_SUBPROTOCOL) if p in offered), None)


async def require_websocket_token(websocket: WebSocket) -> None:
    """Router dependency for WebSockets: the token is the subprotocol offered after ``modelwright.bearer``.

    The project is the ``project`` query parameter (``default`` when absent); the caller needs a role in it. The
    principal and project are left in ``websocket.state`` so subscriptions and broadcasts stay in the project."""
    offered = _offered_protocols(websocket)
    marker = next((p for p in (WS_SUBPROTOCOL, LEGACY_WS_SUBPROTOCOL) if p in offered[:-1]), None)
    token = offered[offered.index(marker) + 1] if marker else None
    principal = await authenticate(token)
    if principal is None:
        raise WebSocketException(code=status.WS_1008_POLICY_VIOLATION, reason="Authentication required")
    project_id = websocket.query_params.get("project") or DEFAULT_PROJECT
    try:
        role = await get_identity_store().project_role(principal, project_id)
    except SQLAlchemyError as exc:
        logger.error("Identity store unavailable, refusing the WebSocket: %s", exc)
        role = None
    if role is None or not principal.acting_as(role).can("read"):
        raise WebSocketException(code=status.WS_1008_POLICY_VIOLATION, reason="Not a member of this project")
    websocket.state.principal = principal.acting_as(role)
    websocket.state.project_id = project_id


def main() -> None:
    token = new_token()
    print("New API token (shown once; give it to the user or script that calls the API):")  # noqa: T201 (CLI output)
    print(f"  {token}")  # noqa: T201
    print("Add its hash to backend/.env (comma-separate several):")  # noqa: T201
    print(f"  API_TOKENS={hash_token(token)}")  # noqa: T201


if __name__ == "__main__":
    main()
