"""Request and response models of the invites routes (contracts from docs/design/d21)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract
from backend.api.schemas.common import UserRef


class Invite(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "inv_8a1f02",
        "email": "li@lab.example",
        "role": "developer",
        "status": "pending",
        "invited_by": {"id": "u_chethan04", "name": "Chethan", "kind": "user"},
        "sent_at": "2026-12-16T10:00:00Z",
        "expires_at": "2026-12-30T10:00:00Z",
        "accept_url": None,
        "emailed": None,
        "email_error": None,
    }
    id: str
    email: str
    role: Literal["viewer", "developer", "maintainer", "admin"]
    status: Literal["pending", "accepted", "cancelled", "expired"]
    invited_by: UserRef
    sent_at: datetime
    expires_at: datetime
    accept_url: str | None = Field(None, description="only in the POST/resend response, once")
    emailed: bool | None = Field(None, description="in the same responses: sent by email; null = email is not set up")
    email_error: str | None = Field(None, description="why the email was not sent")


class InviteRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"email": "li@lab.example", "role": "developer"}
    email: str = Field(description="email address")
    role: Literal["viewer", "developer", "maintainer", "admin"] = Field(description="default viewer")
