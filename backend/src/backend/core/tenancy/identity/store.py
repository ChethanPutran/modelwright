"""Users, roles and personal API tokens (ISS-0001, d17 §9).

Roles are platform-wide and ordered: ``viewer`` reads, ``developer`` creates and runs, ``maintainer`` also deploys,
``admin`` also manages users, tokens of others and settings.

Projects (ISS-0045, migration 0004) group runs, graphs and datasets. In the shared ``default`` project everyone has
their platform role; in other projects a user has the role of their membership, and platform admins are admins
everywhere. A token's own role caps the role it acts with in every project.

Tokens are random ``lft_`` strings shown once; the store keeps their sha256 hash. A token carries a role no higher
than its owner's, and the effective role is the lower of the two when it is used, so demoting or disabling a user
also limits their tokens. The tables live in the run-history database (``RUN_STORE_URL``), migration 0003.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import secrets
import uuid
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from sqlalchemy import Boolean, DateTime, ForeignKey, String, Text, delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from backend.core.platform.database.base import create_engine
from backend.core.tenancy.projects import DEFAULT_PROJECT

logger = logging.getLogger(__name__)

Role = Literal["viewer", "developer", "maintainer", "admin"]
ROLES: tuple[Role, ...] = ("viewer", "developer", "maintainer", "admin")
Action = Literal["read", "write", "run", "deploy", "admin"]
ACTION_ROLE: dict[Action, Role] = {
    "read": "viewer",
    "write": "developer",
    "run": "developer",
    "deploy": "maintainer",
    "admin": "admin",
}
# What the Team screen calls each role (d21 "Team").
ROLE_LABELS: dict[Role, str] = {"viewer": "Viewer", "developer": "Editor", "maintainer": "Maintainer", "admin": "Owner"}
ROLE_DESCRIPTIONS: dict[Role, str] = {
    "viewer": "reads everything",
    "developer": "also creates, edits and runs",
    "maintainer": "also deploys",
    "admin": "also manages users, tokens and settings",
}
ROLE_PREFIX = "modelwright:"
LEGACY_ROLE_PREFIX = "llm-platform:"  # IdP roles configured before the rename to Modelwright
TOKEN_PREFIX = "lft_"  # API tokens (`python -m backend.core.tenancy.identity.auth` creates one); only their hash is stored
MAX_TOKEN_DAYS = 3650
LAST_USED_EVERY = timedelta(minutes=1)
INVITE_DAYS = 14
INVITE_TOKEN_PREFIX = "mwi_"
EMAIL_MAX_LENGTH = 254
EMAIL_MIN_DOMAIN_LABELS = 2  # "example.org"


def hash_token(token: str) -> str:
    return "sha256:" + hashlib.sha256(token.encode()).hexdigest()


def new_token() -> str:
    return TOKEN_PREFIX + secrets.token_urlsafe(32)


def is_email(value: str) -> bool:
    """A plausible email address: one "@", a non-empty local part, a dotted domain, no whitespace. Checked without a
    backtracking regex, so a long crafted value cannot slow the server down."""
    if len(value) > EMAIL_MAX_LENGTH or any(c.isspace() for c in value) or value.count("@") != 1:
        return False
    local, domain = value.split("@")
    labels = domain.split(".")
    return bool(local) and len(labels) >= EMAIL_MIN_DOMAIN_LABELS and all(labels)
PROJECT_ID = re.compile(r"^(default|p_[0-9a-f]{12})$")  # how often a token's last_used_at is written


class IdentityError(ValueError):
    """A request to the identity store that cannot be honoured (unknown role, user, token)."""


class IdentityNotFoundError(IdentityError):
    """No such user or project member."""


class InviteConflictError(IdentityError):
    """The email already belongs to a user or has a pending invite."""


def rank(role: str) -> int:
    return ROLES.index(role) if role in ROLES else -1


def parse_role(value: str) -> Role | None:
    value = value.strip().lower().removeprefix(ROLE_PREFIX).removeprefix(LEGACY_ROLE_PREFIX)
    return value if value in ROLES else None


def lower_role(a: Role, b: Role) -> Role:
    return a if rank(a) <= rank(b) else b


@dataclass(frozen=True)
class Principal:
    """Who is calling. ``via``: anonymous (auth off), env-token (``API_TOKENS``), token (stored) or oidc."""

    subject: str
    name: str
    role: Role
    via: Literal["anonymous", "env-token", "token", "oidc"]
    user_id: str | None = None
    token_id: str | None = None
    email: str | None = None
    cap: Role = "admin"  # a restricted token's role: the most it may act with in any project

    def can(self, action: Action) -> bool:
        return rank(self.role) >= rank(ACTION_ROLE[action])

    def acting_as(self, role: Role) -> Principal:
        """The same caller with the role they hold in one project."""
        return replace(self, role=role)

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "name": self.name,
            "role": self.role,
            "via": self.via,
            "user_id": self.user_id,
            "email": self.email,
        }


ANONYMOUS = Principal(subject="anonymous", name="Local user", role="admin", via="anonymous")
ENV_ADMIN_SUBJECT = "local:admin"
ENV_ADMIN = Principal(subject=ENV_ADMIN_SUBJECT, name="admin", role="admin", via="env-token")


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    subject: Mapped[str] = mapped_column(String(255), unique=True)
    name: Mapped[str] = mapped_column(String(255))
    email: Mapped[str | None] = mapped_column(String(255), nullable=True)
    role: Mapped[str] = mapped_column(String(32))
    disabled: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), unique=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    created_by: Mapped[str | None] = mapped_column(String(255), nullable=True)


class ProjectMember(Base):
    __tablename__ = "project_members"

    project_id: Mapped[str] = mapped_column(String(64), ForeignKey("projects.id"), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id"), primary_key=True)
    role: Mapped[str] = mapped_column(String(32))
    added_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class InviteRow(Base):
    """An invitation of an email address with a role (d21 Team, migration 0012). Only the token's hash is kept."""

    __tablename__ = "invites"

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    email: Mapped[str] = mapped_column(String(255), index=True)
    role: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16))
    token_hash: Mapped[str] = mapped_column(String(80), unique=True)
    invited_by_id: Mapped[str] = mapped_column(String(255))
    invited_by_name: Mapped[str] = mapped_column(String(255))
    sent_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    accepted_user_id: Mapped[str | None] = mapped_column(String(36), nullable=True)


class ApiToken(Base):
    __tablename__ = "api_tokens"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id"), index=True)
    name: Mapped[str] = mapped_column(String(255))
    token_hash: Mapped[str] = mapped_column(String(80), unique=True)
    prefix: Mapped[str] = mapped_column(String(16))
    role: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


def _aware(value: datetime | None) -> datetime | None:
    """SQLite returns naive datetimes; everything here is UTC."""
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _iso(value: datetime | None) -> str | None:
    value = _aware(value)
    return value.isoformat() if value else None


def user_dict(user: User) -> dict[str, Any]:
    return {
        "id": user.id,
        "subject": user.subject,
        "name": user.name,
        "email": user.email,
        "role": user.role,
        "disabled": user.disabled,
        "created_at": _iso(user.created_at),
        "last_seen_at": _iso(user.last_seen_at),
    }


def invite_dict(invite: InviteRow) -> dict[str, Any]:
    expires = _aware(invite.expires_at)
    status = invite.status
    if status == "pending" and expires is not None and expires <= datetime.now(UTC):
        status = "expired"
    return {
        "id": invite.id,
        "email": invite.email,
        "role": invite.role,
        "status": status,
        "invited_by": {"id": invite.invited_by_id, "name": invite.invited_by_name, "kind": "user"},
        "sent_at": _aware(invite.sent_at),
        "expires_at": expires,
    }


def token_dict(token: ApiToken) -> dict[str, Any]:
    now = datetime.now(UTC)
    expires = _aware(token.expires_at)
    state = "revoked" if token.revoked_at else "expired" if expires and expires <= now else "active"
    return {
        "id": token.id,
        "user_id": token.user_id,
        "name": token.name,
        "prefix": token.prefix,
        "role": token.role,
        "state": state,
        "created_at": _iso(token.created_at),
        "expires_at": _iso(token.expires_at),
        "last_used_at": _iso(token.last_used_at),
        "revoked_at": _iso(token.revoked_at),
    }


class IdentityStore:
    """Async store of users and tokens; the schema is migrated on first use."""

    def __init__(self, url: str) -> None:
        self.url = url
        self._engine: AsyncEngine = create_engine(url)
        self._session = async_sessionmaker(self._engine, expire_on_commit=False)
        self._ready = False
        self._lock = asyncio.Lock()

    async def ready(self) -> None:
        if self._ready:
            return
        async with self._lock:
            if not self._ready:
                from backend.core.platform.database.base import migrate_engine

                await migrate_engine(self._engine)
                self._ready = True

    async def close(self) -> None:
        await self._engine.dispose()

    # --- users -----------------------------------------------------------------------------------------------------

    async def upsert_user(self, subject: str, name: str, role: Role, email: str | None = None) -> dict[str, Any]:
        """Create the user or refresh name, email and role (OIDC: the identity provider is authoritative)."""
        try:
            return await self._write_user(subject, name, role, email)
        except IntegrityError:  # another request created the user since we looked: it is there now
            return await self._write_user(subject, name, role, email)

    async def _write_user(self, subject: str, name: str, role: Role, email: str | None) -> dict[str, Any]:
        await self.ready()
        now = datetime.now(UTC)
        async with self._session() as session, session.begin():
            user = (await session.execute(select(User).where(User.subject == subject))).scalar_one_or_none()
            if user is None:
                user = User(id=str(uuid.uuid4()), subject=subject, created_at=now, disabled=False)
                session.add(user)
            user.name, user.email, user.role, user.last_seen_at = name, email, role, now
        return user_dict(user)

    async def create_user(self, name: str, role: Role, email: str | None = None) -> dict[str, Any]:
        """A local user or service account, signing in with tokens only."""
        if parse_role(role) is None:
            raise IdentityError(f"Unknown role {role!r}; choose one of {', '.join(ROLES)}")
        subject = f"local:{name.strip().lower()}"
        if not name.strip():
            raise IdentityError("A user needs a name")
        if await self.user_by_subject(subject) is not None:
            raise IdentityError(f"A user named {name!r} already exists")
        try:
            return await self._write_user(subject, name.strip(), role, email)
        except IntegrityError as exc:
            raise IdentityError(f"A user named {name!r} already exists") from exc

    async def user_by_subject(self, subject: str) -> dict[str, Any] | None:
        await self.ready()
        async with self._session() as session:
            user = (await session.execute(select(User).where(User.subject == subject))).scalar_one_or_none()
        return user_dict(user) if user else None

    async def user(self, user_id: str) -> dict[str, Any] | None:
        await self.ready()
        async with self._session() as session:
            user = await session.get(User, user_id)
        return user_dict(user) if user else None

    async def user_id_for(self, principal: Principal) -> str:
        """The user record behind a caller. The bootstrap admin (API_TOKENS) and the anonymous user get one on demand."""
        if principal.user_id:
            return principal.user_id
        subject = ENV_ADMIN_SUBJECT if principal.via in ("env-token", "anonymous") else principal.subject
        user = await self.user_by_subject(subject) or await self.upsert_user(subject, "admin", "admin")
        return str(user["id"])

    async def list_users(self) -> list[dict[str, Any]]:
        await self.ready()
        async with self._session() as session:
            users = (await session.execute(select(User).order_by(User.created_at))).scalars().all()
        return [user_dict(u) for u in users]

    async def update_user(self, user_id: str, role: Role | None = None, disabled: bool | None = None) -> dict[str, Any]:
        await self.ready()
        if role is not None and parse_role(role) is None:
            raise IdentityError(f"Unknown role {role!r}; choose one of {', '.join(ROLES)}")
        async with self._session() as session, session.begin():
            user = await session.get(User, user_id)
            if user is None:
                raise IdentityError(f"No user {user_id}")
            if role is not None:
                user.role = role
            if disabled is not None:
                user.disabled = disabled
        return user_dict(user)

    async def update_profile(self, user_id: str, name: str | None = None, email: str | None = None) -> dict[str, Any]:
        """A person's own display name and email (the sign-in identity, ``subject``, never changes)."""
        await self.ready()
        async with self._session() as session, session.begin():
            user = await session.get(User, user_id)
            if user is None:
                raise IdentityNotFoundError(f"No user {user_id}")
            if name is not None:
                if not name.strip():
                    raise IdentityError("A name cannot be empty")
                user.name = name.strip()
            if email is not None:
                user.email = email.strip() or None
        return user_dict(user)

    async def delete_user(self, user_id: str) -> dict[str, Any]:
        """Remove a user with their project memberships and tokens; returns the removed user. Refused for the
        bootstrap admin and for the last enabled admin. Audit events and run records keep the user's id and name."""
        await self.ready()
        async with self._session() as session, session.begin():
            user = await session.get(User, user_id)
            if user is None:
                raise IdentityNotFoundError(f"No user {user_id}")
            if user.subject == ENV_ADMIN_SUBJECT:
                raise IdentityError("The bootstrap admin (API_TOKENS) cannot be deleted")
            if user.role == "admin" and not user.disabled:
                others = await session.execute(
                    select(User.id).where(User.role == "admin", User.disabled.is_(False), User.id != user_id)
                )
                if others.first() is None:
                    raise IdentityError("The last admin cannot be deleted")
            removed = user_dict(user)
            await session.execute(delete(ProjectMember).where(ProjectMember.user_id == user_id))
            await session.execute(delete(ApiToken).where(ApiToken.user_id == user_id))
            await session.delete(user)
        return removed

    # --- tokens ----------------------------------------------------------------------------------------------------

    async def create_token(
        self, user_id: str, name: str, role: Role | None = None, expires_days: int | None = None
    ) -> tuple[str, dict[str, Any]]:
        """Returns the token (shown once) and its record. ``role`` defaults to, and may not exceed, the owner's."""

        await self.ready()
        async with self._session() as session, session.begin():
            user = await session.get(User, user_id)
            if user is None or user.disabled:
                raise IdentityError("Tokens can only be created for an existing, enabled user")
            owner_role = parse_role(user.role) or "viewer"
            wanted = parse_role(role) if role else owner_role
            if wanted is None:
                raise IdentityError(f"Unknown role {role!r}; choose one of {', '.join(ROLES)}")
            if rank(wanted) > rank(owner_role):
                raise IdentityError(f"A token cannot have a higher role ({wanted}) than its owner ({owner_role})")
            if expires_days is not None and not 1 <= expires_days <= MAX_TOKEN_DAYS:
                raise IdentityError(f"expires_days must be between 1 and {MAX_TOKEN_DAYS}")
            secret = new_token()
            now = datetime.now(UTC)
            token = ApiToken(
                id=str(uuid.uuid4()),
                user_id=user.id,
                name=name.strip() or "token",
                token_hash=hash_token(secret),
                prefix=secret[:10],
                role=wanted,
                created_at=now,
                expires_at=now + timedelta(days=expires_days) if expires_days else None,
            )
            session.add(token)
        return secret, token_dict(token)

    async def list_tokens(self, user_id: str | None = None) -> list[dict[str, Any]]:
        await self.ready()
        query = select(ApiToken).order_by(ApiToken.created_at.desc())
        if user_id is not None:
            query = query.where(ApiToken.user_id == user_id)
        async with self._session() as session:
            tokens = (await session.execute(query)).scalars().all()
        return [token_dict(t) for t in tokens]

    async def token(self, token_id: str) -> dict[str, Any] | None:
        await self.ready()
        async with self._session() as session:
            token = await session.get(ApiToken, token_id)
        return token_dict(token) if token else None

    async def revoke_token(self, token_id: str) -> dict[str, Any]:
        await self.ready()
        async with self._session() as session, session.begin():
            token = await session.get(ApiToken, token_id)
            if token is None:
                raise IdentityError(f"No token {token_id}")
            if token.revoked_at is None:
                token.revoked_at = datetime.now(UTC)
        return token_dict(token)

    async def principal_for_token_hash(self, token_hash: str) -> Principal | None:
        """The principal a stored token stands for, or None (unknown, revoked, expired, or the owner is disabled)."""
        await self.ready()
        now = datetime.now(UTC)
        async with self._session() as session, session.begin():
            row = (
                await session.execute(
                    select(ApiToken, User)
                    .join(User, User.id == ApiToken.user_id)
                    .where(ApiToken.token_hash == token_hash)
                )
            ).one_or_none()
            if row is None:
                return None
            token, user = row
            expires = _aware(token.expires_at)
            if token.revoked_at is not None or (expires and expires <= now) or user.disabled:
                return None
            owner_role, token_role = parse_role(user.role), parse_role(token.role)
            if owner_role is None or token_role is None:
                return None
            last = _aware(token.last_used_at)
            if last is None or now - last >= LAST_USED_EVERY:
                token.last_used_at = now
                user.last_seen_at = now
        return Principal(
            subject=user.subject,
            name=user.name,
            role=lower_role(owner_role, token_role),
            # A token made at its owner's role acts as the owner, project roles included; one limited below the
            # owner's role keeps that limit in every project.
            cap="admin" if rank(token_role) >= rank(owner_role) else token_role,
            via="token",
            user_id=user.id,
            token_id=token.id,
            email=user.email,
        )

    # --- invites ---------------------------------------------------------------------------------------------------

    async def list_invites(self) -> list[dict[str, Any]]:
        """Invites that are pending or expired (newest first); accepted and cancelled ones are history."""
        await self.ready()
        async with self._session() as session:
            rows = (
                (
                    await session.execute(
                        select(InviteRow).where(InviteRow.status == "pending").order_by(InviteRow.sent_at.desc())
                    )
                )
                .scalars()
                .all()
            )
        return [invite_dict(r) for r in rows]

    async def create_invite(self, email: str, role: Role, invited_by: tuple[str, str]) -> tuple[str, dict[str, Any]]:
        """A new invite and its one-time token (returned once). ``invited_by`` is (user id, name)."""

        email = email.strip().lower()
        if not is_email(email):
            raise IdentityError(f"{email!r} is not an email address")
        if parse_role(role) is None:
            raise IdentityError(f"Unknown role {role!r}; choose one of {', '.join(ROLES)}")
        await self.ready()
        token = INVITE_TOKEN_PREFIX + secrets.token_urlsafe(32)
        now = datetime.now(UTC)
        async with self._session() as session, session.begin():
            users = (await session.execute(select(User))).scalars().all()
            if any((u.email or "").lower() == email for u in users):
                raise InviteConflictError(f"A user with {email} already exists")
            pending = (
                await session.execute(select(InviteRow).where(InviteRow.email == email, InviteRow.status == "pending"))
            ).scalars()
            if any((_aware(p.expires_at) or now) > now for p in pending):
                raise InviteConflictError(f"{email} already has a pending invite; resend it instead")
            invite = InviteRow(
                id=f"inv_{secrets.token_hex(3)}",
                email=email,
                role=role,
                status="pending",
                token_hash=hash_token(token),
                invited_by_id=invited_by[0],
                invited_by_name=invited_by[1],
                sent_at=now,
                expires_at=now + timedelta(days=INVITE_DAYS),
            )
            session.add(invite)
        return token, invite_dict(invite)

    async def resend_invite(self, invite_id: str) -> tuple[str, dict[str, Any]]:
        """A new token and validity period for a pending or expired invite; the old link stops working."""

        await self.ready()
        token = INVITE_TOKEN_PREFIX + secrets.token_urlsafe(32)
        now = datetime.now(UTC)
        async with self._session() as session, session.begin():
            invite = await session.get(InviteRow, invite_id)
            if invite is None or invite.status != "pending":
                raise IdentityError(f"No open invite {invite_id}")
            invite.token_hash, invite.sent_at, invite.expires_at = hash_token(token), now, now + timedelta(days=INVITE_DAYS)
        return token, invite_dict(invite)

    async def cancel_invite(self, invite_id: str) -> dict[str, Any]:
        await self.ready()
        async with self._session() as session, session.begin():
            invite = await session.get(InviteRow, invite_id)
            if invite is None or invite.status != "pending":
                raise IdentityError(f"No open invite {invite_id}")
            invite.status = "cancelled"
        return invite_dict(invite)

    async def accept_invite(self, token: str, name: str) -> tuple[str, dict[str, Any]]:
        """Create the invited user (a local user with the invite's role and email) and their first API token."""

        await self.ready()
        async with self._session() as session:
            invite = (
                await session.execute(select(InviteRow).where(InviteRow.token_hash == hash_token(token)))
            ).scalar_one_or_none()
        if invite is None or invite_dict(invite)["status"] != "pending":
            raise IdentityError("This invite link is not valid (unknown, used, cancelled or expired)")
        user = await self.create_user(name, parse_role(invite.role) or "viewer", invite.email)
        secret, _ = await self.create_token(str(user["id"]), "invite", None, None)
        async with self._session() as session, session.begin():
            row = await session.get(InviteRow, invite.id)
            if row is not None:
                row.status, row.accepted_user_id = "accepted", str(user["id"])
        return secret, user

    # --- projects --------------------------------------------------------------------------------------------------

    async def project_role(self, principal: Principal, project_id: str) -> Role | None:
        """The role the caller acts with in a project; None when the project is unknown or they are not a member."""
        if project_id == DEFAULT_PROJECT:
            return principal.role
        if principal.role == "admin":
            return "admin" if await self.project(project_id) is not None else None
        if not principal.user_id:
            return None
        await self.ready()
        async with self._session() as session:
            member = await session.get(ProjectMember, (project_id, principal.user_id))
        role = parse_role(member.role) if member else None
        return lower_role(role, principal.cap) if role else None

    async def project(self, project_id: str) -> dict[str, Any] | None:
        if not PROJECT_ID.match(project_id):
            return None
        await self.ready()
        async with self._session() as session:
            project = await session.get(Project, project_id)
        return _project_dict(project) if project else None

    async def projects_for(self, principal: Principal) -> list[dict[str, Any]]:
        """Projects the caller can open, each with ``role``: all of them for admins, else default plus memberships."""
        await self.ready()
        async with self._session() as session:
            projects = (await session.execute(select(Project).order_by(Project.created_at))).scalars().all()
            memberships: dict[str, str] = {}
            if principal.user_id:
                rows = await session.execute(select(ProjectMember).where(ProjectMember.user_id == principal.user_id))
                memberships = {m.project_id: m.role for m in rows.scalars()}
        out = []
        for project in projects:
            if principal.role == "admin":
                role: Role | None = "admin"
            elif project.id == DEFAULT_PROJECT:
                role = principal.role
            else:
                member = parse_role(memberships.get(project.id, ""))
                role = lower_role(member, principal.cap) if member else None
            if role is not None:
                out.append({**_project_dict(project), "role": role})
        return out

    async def create_project(self, name: str, description: str | None, creator: str) -> dict[str, Any]:
        """A new project; the creating user (by id) becomes its admin."""
        name = name.strip()
        if not name:
            raise IdentityError("A project needs a name")
        await self.ready()
        async with self._session() as session, session.begin():
            taken = (await session.execute(select(Project).where(Project.name == name))).scalar_one_or_none()
            if taken is not None:
                raise IdentityError(f"A project named {name!r} already exists")
            if await session.get(User, creator) is None:
                raise IdentityError("Unknown user")
            now = datetime.now(UTC)
            project = Project(
                id=f"p_{uuid.uuid4().hex[:12]}", name=name, description=description, created_at=now, created_by=creator
            )
            session.add(project)
            await session.flush()
            session.add(ProjectMember(project_id=project.id, user_id=creator, role="admin", added_at=now))
        return _project_dict(project)

    async def update_project(
        self, project_id: str, name: str | None = None, description: str | None = None
    ) -> dict[str, Any]:
        if project_id == DEFAULT_PROJECT:
            raise IdentityError("The default project cannot be changed")
        await self.ready()
        async with self._session() as session, session.begin():
            project = await session.get(Project, project_id)
            if project is None:
                raise IdentityError(f"No project {project_id}")
            if name is not None:
                name = name.strip()
                taken = (
                    await session.execute(select(Project).where(Project.name == name, Project.id != project_id))
                ).scalar_one_or_none()
                if not name or taken is not None:
                    raise IdentityError(
                        f"A project named {name!r} already exists" if name else "A project needs a name"
                    )
                project.name = name
            if description is not None:
                project.description = description
        return _project_dict(project)

    async def delete_project(self, project_id: str) -> None:
        """Remove a project and its memberships (the caller checks that nothing is left in it)."""
        if project_id == DEFAULT_PROJECT:
            raise IdentityError("The default project cannot be deleted")
        await self.ready()
        async with self._session() as session, session.begin():
            if await session.get(Project, project_id) is None:
                raise IdentityError(f"No project {project_id}")
            await session.execute(delete(ProjectMember).where(ProjectMember.project_id == project_id))
            await session.execute(delete(Project).where(Project.id == project_id))

    async def members(self, project_id: str) -> list[dict[str, Any]]:
        await self.ready()
        async with self._session() as session:
            rows = await session.execute(
                select(ProjectMember, User)
                .join(User, User.id == ProjectMember.user_id)
                .where(ProjectMember.project_id == project_id)
                .order_by(ProjectMember.added_at)
            )
            return [
                {"user_id": u.id, "name": u.name, "email": u.email, "role": m.role, "added_at": _iso(m.added_at)}
                for m, u in rows.all()
            ]

    async def set_member(self, project_id: str, user_id: str, role: Role) -> dict[str, Any]:
        if project_id == DEFAULT_PROJECT:
            raise IdentityError("Everyone is in the default project with their platform role")
        if parse_role(role) is None:
            raise IdentityError(f"Unknown role {role!r}; choose one of {', '.join(ROLES)}")
        await self.ready()
        async with self._session() as session, session.begin():
            if await session.get(Project, project_id) is None:
                raise IdentityError(f"No project {project_id}")
            if await session.get(User, user_id) is None:
                raise IdentityError(f"No user {user_id}")
            member = await session.get(ProjectMember, (project_id, user_id))
            if member is None:
                member = ProjectMember(project_id=project_id, user_id=user_id, added_at=datetime.now(UTC))
                session.add(member)
            elif member.role == "admin" and role != "admin":
                await _keep_an_admin(session, project_id, user_id)
            member.role = role
        return {"project_id": project_id, "user_id": user_id, "role": role}

    async def remove_member(self, project_id: str, user_id: str) -> None:
        await self.ready()
        async with self._session() as session, session.begin():
            member = await session.get(ProjectMember, (project_id, user_id))
            if member is None:
                raise IdentityNotFoundError("Not a member")
            if member.role == "admin":
                await _keep_an_admin(session, project_id, user_id)
            await session.execute(
                delete(ProjectMember).where(ProjectMember.project_id == project_id, ProjectMember.user_id == user_id)
            )


async def _keep_an_admin(session: Any, project_id: str, leaving: str) -> None:
    """A project must keep at least one admin member."""
    others = await session.execute(
        select(ProjectMember).where(
            ProjectMember.project_id == project_id, ProjectMember.role == "admin", ProjectMember.user_id != leaving
        )
    )
    if others.first() is None:
        raise IdentityError("A project needs at least one admin")


def _project_dict(project: Project) -> dict[str, Any]:
    return {
        "id": project.id,
        "name": project.name,
        "description": project.description,
        "created_at": _iso(project.created_at),
    }


_store: IdentityStore | None = None


def get_identity_store() -> IdentityStore:
    global _store
    if _store is None:
        from backend.core.platform.database.base import default_url

        _store = IdentityStore(default_url())
    return _store


async def reset_identity_store() -> None:
    """Tests: drop the cached store so the next call reads the settings again."""
    global _store
    if _store is not None:
        await _store.close()
    _store = None
