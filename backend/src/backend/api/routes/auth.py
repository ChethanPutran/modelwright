"""Sign-in configuration, the current user, users and API tokens (ISS-0001, d17 §9)."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError

from backend.api.schemas.capabilities import Capabilities
from backend.api.schemas.invites import Invite, InviteRequest
from backend.core.platform import mail
from backend.core.tenancy.audit.events import annotate
from backend.core.tenancy.identity import auth, oidc
from backend.core.tenancy.identity.store import (
    ACTION_ROLE,
    MAX_TOKEN_DAYS,
    ROLE_DESCRIPTIONS,
    ROLE_LABELS,
    ROLES,
    IdentityError,
    IdentityNotFoundError,
    InviteConflictError,
    Principal,
    Role,
    get_identity_store,
)
from backend.core.tenancy.projects import DEFAULT_PROJECT

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["auth"])


class CreateTokenRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    role: Role | None = Field(None, description="At most the owner's role; default the owner's role")
    expires_days: int | None = Field(90, ge=1, le=MAX_TOKEN_DAYS, description="Empty = never expires")
    user_id: str | None = Field(None, description="Admins only: create the token for this user")


class CreateUserRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    role: Role = "viewer"
    email: str | None = Field(None, max_length=255)


class UpdateProfileRequest(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=255)
    email: str | None = Field(None, max_length=255, description="Empty clears it")


class UpdateUserRequest(BaseModel):
    role: Role | None = None
    disabled: bool | None = None


def _bad_request(exc: IdentityError) -> HTTPException:
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


async def _own_user_id(principal: Principal) -> str:
    return await get_identity_store().user_id_for(principal)


@router.get("/config")
async def sign_in_config() -> dict[str, Any]:
    """Open: tells the UI whether to ask for a token, offer single sign-on, or neither."""
    try:
        provider = oidc.client_config()
    except (oidc.OidcError, OSError) as exc:
        logger.error("OIDC discovery failed: %s", exc)
        provider = {"enabled": False, "error": "The identity provider could not be reached"}
    return {
        "auth_enabled": auth.auth_enabled(),
        "roles": [{"id": r, "label": ROLE_LABELS[r], "description": ROLE_DESCRIPTIONS[r]} for r in ROLES],
        "oidc": provider,
    }


@router.get("/me")
async def me(principal: Principal = Depends(auth.current_principal)) -> dict[str, Any]:
    return {**principal.to_dict(), "auth_enabled": auth.auth_enabled()}


@router.patch("/me")
async def update_me(
    body: UpdateProfileRequest, request: Request, principal: Principal = Depends(auth.current_principal)
) -> dict[str, Any]:
    """Edit your own display name and email. Not for single sign-on users (the provider owns them) nor for the
    bootstrap admin or the no-sign-in user, who have no profile of their own."""
    if principal.via == "oidc":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Your profile is managed by your sign-in provider"
        )
    if not principal.user_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Sign in as a user to edit a profile")
    if body.name is None and body.email is None:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail="Send a name and/or an email")
    store = get_identity_store()
    before = await store.user(principal.user_id)
    try:
        user = await store.update_profile(principal.user_id, body.name, body.email)
    except IdentityNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except IdentityError as exc:
        raise _bad_request(exc) from exc
    if before is not None:
        changes = {k: (before[k], user[k]) for k in ("name", "email") if before[k] != user[k]}
        annotate(
            request,
            action="resource_updated",
            resource_id=user["id"],
            resource_label=user["name"],
            summary=f"{user['name']} edited their profile ({', '.join(changes) or 'no change'})",
            changes={
                k: (str(a) if a is not None else None, str(b) if b is not None else None)
                for k, (a, b) in changes.items()
            },
        )
    return {**principal.to_dict(), "name": user["name"], "email": user["email"], "auth_enabled": auth.auth_enabled()}


@router.get("/capabilities", response_model=Capabilities)
async def capabilities(request: Request, principal: Principal = Depends(auth.current_principal)) -> Capabilities:
    """What the caller may do in the project named by ``X-Project-Id``; the UI disables what the server would refuse.

    Derived from the same role table the middleware enforces (``ACTION_ROLE``), so the two cannot drift."""
    project_id = request.headers.get("x-project-id", "").strip() or DEFAULT_PROJECT
    try:
        project_role = await get_identity_store().project_role(principal, project_id)
    except SQLAlchemyError as exc:
        logger.error("Identity store unavailable, answering 503: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="The database is busy or unavailable"
        ) from exc
    acting = principal.acting_as(project_role) if project_role else None
    return Capabilities(
        auth_enabled=auth.auth_enabled(),
        project_id=project_id,
        platform_role=principal.role,
        project_role=project_role,
        allowed={action: bool(acting and acting.can(action)) for action in ACTION_ROLE},
        platform_allowed={action: principal.can(action) for action in ACTION_ROLE},
        required_role=dict(ACTION_ROLE),
        role_labels=dict(ROLE_LABELS),
    )


@router.get("/tokens")
async def list_tokens(
    all_users: bool = False, principal: Principal = Depends(auth.current_principal)
) -> list[dict[str, Any]]:
    if all_users:
        auth.require(principal, "admin")
        return await get_identity_store().list_tokens()
    return await get_identity_store().list_tokens(await _own_user_id(principal))


@router.post("/tokens", status_code=status.HTTP_201_CREATED)
async def create_token(
    body: CreateTokenRequest, request: Request, principal: Principal = Depends(auth.current_principal)
) -> dict[str, Any]:
    """Returns the token once, in ``token``; only its hash is stored."""
    owner = await _own_user_id(principal)
    if body.user_id and body.user_id != owner:
        auth.require(principal, "admin")
        owner = body.user_id
    try:
        secret, record = await get_identity_store().create_token(owner, body.name, body.role, body.expires_days)
    except IdentityError as exc:
        raise _bad_request(exc) from exc
    logger.info("API token %s (%s) created for user %s by %s", record["id"], record["role"], owner, principal.subject)
    annotate(
        request,
        resource_id=record["id"],
        resource_label=record["name"],
        summary=f"{record['name']} · {record['role']}",
        context={"role": record["role"], "user_id": owner},
    )
    return {**record, "token": secret}


@router.delete("/tokens/{token_id}")
async def revoke_token(
    token_id: str, request: Request, principal: Principal = Depends(auth.current_principal)
) -> dict[str, Any]:
    store = get_identity_store()
    token = await store.token(token_id)
    if token is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No such token")
    annotate(request, resource_label=token["name"])
    if token["user_id"] != await _own_user_id(principal):
        auth.require(principal, "admin")
    record = await store.revoke_token(token_id)
    logger.info("API token %s revoked by %s", token_id, principal.subject)
    return record


def _annotate_user_change(request: Request, before: dict[str, Any], after: dict[str, Any]) -> None:
    """Audit details of a user update: a role change, or disabling (``user_disabled``), with before and after."""
    changes: dict[str, tuple[str | None, str | None]] = {}
    if before["role"] != after["role"]:
        changes["role"] = (before["role"], after["role"])
    if before["disabled"] != after["disabled"]:
        changes["disabled"] = (str(before["disabled"]).lower(), str(after["disabled"]).lower())
    role_part = f": {before['role']} → {after['role']}" if "role" in changes else ""
    annotate(
        request,
        action="user_disabled" if after["disabled"] and not before["disabled"] else None,
        resource_label=after["name"],
        summary=f"{after['name']}{role_part}" + (" · disabled" if after["disabled"] else ""),
        changes=changes,
    )


@router.get("/users")
async def list_users(principal: Principal = Depends(auth.current_principal)) -> list[dict[str, Any]]:
    auth.require(principal, "admin")
    return await get_identity_store().list_users()


@router.post("/users", status_code=status.HTTP_201_CREATED)
async def create_user(
    body: CreateUserRequest, request: Request, principal: Principal = Depends(auth.current_principal)
) -> dict[str, Any]:
    """A local user or service account; it signs in with tokens an admin creates for it."""
    auth.require(principal, "admin")
    try:
        user = await get_identity_store().create_user(body.name, body.role, body.email)
    except IdentityError as exc:
        raise _bad_request(exc) from exc
    logger.info("User %s (%s) created by %s", user["subject"], user["role"], principal.subject)
    annotate(request, resource_id=user["id"], resource_label=user["name"], summary=f"{user['name']} · {user['role']}")
    return user


@router.patch("/users/{user_id}")
async def update_user(
    user_id: str, body: UpdateUserRequest, request: Request, principal: Principal = Depends(auth.current_principal)
) -> dict[str, Any]:
    """Change a role or disable a user (their tokens stop working). OIDC users get their role from the provider."""
    auth.require(principal, "admin")
    if user_id == principal.user_id and (body.disabled or (body.role and body.role != "admin")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Admins cannot demote or disable themselves"
        )
    before = await get_identity_store().user(user_id)
    try:
        user = await get_identity_store().update_user(user_id, body.role, body.disabled)
    except IdentityError as exc:
        raise _bad_request(exc) from exc
    if before is not None:
        _annotate_user_change(request, before, user)
    logger.info("User %s updated by %s: %s", user_id, principal.subject, body.model_dump(exclude_none=True))
    return user


@router.delete("/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_user(
    user_id: str, request: Request, principal: Principal = Depends(auth.current_principal)
) -> Response:
    """Remove a user: their project memberships and tokens go; the audit log and run history keep their name. Not
    yourself, the bootstrap admin or the last admin; disable a user instead to keep the account."""
    auth.require(principal, "admin")
    if user_id == principal.user_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Admins cannot delete themselves")
    try:
        removed = await get_identity_store().delete_user(user_id)
    except IdentityNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except IdentityError as exc:
        raise _bad_request(exc) from exc
    logger.info("User %s deleted by %s", user_id, principal.subject)
    annotate(
        request, resource_id=user_id, resource_label=removed["name"], summary=f"{removed['name']} · {removed['role']}"
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


class AcceptInviteRequest(BaseModel):
    token: str = Field(..., min_length=8, max_length=256, description="the token of the invite link")
    name: str = Field(..., min_length=1, max_length=255, description="the new user's name")


def _accept_url(request: Request, token: str) -> str:
    """The invite link: the UI's invite page (``frontend/src/pages/AcceptInvite.jsx``) with the one-time token in the
    fragment, which stays out of access logs. The page is on the address the admin's browser is on; a call without
    an ``Origin`` (a script) gets the API's own address, which the UI shares in Docker."""
    origin = request.headers.get("origin") or ""
    base = origin if origin.startswith(("http://", "https://")) else str(request.base_url)
    return f"{base.rstrip('/')}/invite#token={token}"


async def _with_link(request: Request, token: str, invite: dict[str, Any]) -> Invite:
    """The invite with its link, emailed to the person when a mail server is set up. A failed email does not undo the
    invite: the answer says why, and the admin can pass the link on."""
    url = _accept_url(request, token)
    emailed, error = None, None
    if mail.is_configured():
        text = (
            f"{invite['invited_by']['name']} invited you to Modelwright.\n\n"
            f"Open this link to join. It works once, until {invite['expires_at']:%d %B %Y}:\n{url}\n\n"
            "Do not forward it: whoever opens it joins in your place. If you did not expect this, ignore it.\n"
        )
        try:
            await asyncio.to_thread(mail.send, invite["email"], "You are invited to Modelwright", text)
            emailed = True
        except mail.MailError as exc:
            emailed, error = False, str(exc)
            logger.warning("Invite %s was not emailed: %s", invite["id"], exc)
    return Invite.model_validate({**invite, "accept_url": url, "emailed": emailed, "email_error": error})


@router.get("/invites", response_model=list[Invite])
async def list_invites(principal: Principal = Depends(auth.current_principal)) -> list[Invite]:
    """Open invites (pending, or expired and not yet resent or cancelled)."""
    auth.require(principal, "admin")
    return [Invite.model_validate(i) for i in await get_identity_store().list_invites()]


@router.post("/invites", response_model=Invite, status_code=status.HTTP_201_CREATED)
async def create_invite(
    body: InviteRequest, request: Request, principal: Principal = Depends(auth.current_principal)
) -> Invite:
    """Invite an email address with a role: emailed when a mail server is set up (SMTP_HOST); accept_url is the link."""
    auth.require(principal, "admin")
    try:
        token, invite = await get_identity_store().create_invite(
            body.email, body.role, (principal.user_id or principal.subject, principal.name)
        )
    except InviteConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except IdentityError as exc:
        raise _bad_request(exc) from exc
    annotate(
        request,
        resource_id=invite["id"],
        resource_label=invite["email"],
        summary=f"{invite['email']} · {invite['role']}",
    )
    logger.info("Invite %s (%s) created by %s", invite["id"], invite["role"], principal.subject)
    return await _with_link(request, token, invite)


@router.post("/invites/accept", status_code=status.HTTP_201_CREATED)
async def accept_invite(body: AcceptInviteRequest) -> dict[str, Any]:
    """Open (the invitee has no token yet): create the invited user and return their first API token, once."""
    try:
        token, user = await get_identity_store().accept_invite(body.token, body.name)
    except IdentityError as exc:
        raise _bad_request(exc) from exc
    logger.info("Invite accepted: user %s (%s)", user["id"], user["role"])
    return {"user": user, "token": token}


@router.post("/invites/{invite_id}/resend", response_model=Invite)
async def resend_invite(
    invite_id: str, request: Request, principal: Principal = Depends(auth.current_principal)
) -> Invite:
    """A new link and validity period; the previous link stops working."""
    auth.require(principal, "admin")
    try:
        token, invite = await get_identity_store().resend_invite(invite_id)
    except IdentityError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    annotate(request, resource_label=invite["email"], summary=f"{invite['email']} · resent")
    return await _with_link(request, token, invite)


@router.delete("/invites/{invite_id}", status_code=status.HTTP_204_NO_CONTENT)
async def cancel_invite(
    invite_id: str, request: Request, principal: Principal = Depends(auth.current_principal)
) -> Response:
    auth.require(principal, "admin")
    try:
        invite = await get_identity_store().cancel_invite(invite_id)
    except IdentityError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    annotate(request, resource_label=invite["email"], summary=f"{invite['email']} · invite cancelled")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
