"""What the caller may do in the open project (GET /auth/capabilities, ISS-0231, ISS-0272)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from backend.core.tenancy.identity.store import Action, Role


class Capabilities(BaseModel):
    """The role the caller holds and, per action, whether it is allowed.

    The actions are the ones the server checks (``auth.action_for``); ``required_role`` says which role each needs, so
    the UI can explain a disabled button without keeping a table of its own. With authentication off everything is
    allowed."""

    auth_enabled: bool
    project_id: str
    platform_role: Role
    project_role: Role | None = Field(None, description="None when the project is unknown or the caller is no member")
    allowed: dict[Action, bool]
    platform_allowed: dict[Action, bool] = Field(
        description="The same per action for the platform role: users, tokens and the workspace-wide screens (/auth, /compute) check it, not the project role"
    )
    required_role: dict[Action, Role]
    role_labels: dict[Role, str]


EXAMPLE = Capabilities(
    auth_enabled=True,
    project_id="default",
    platform_role="viewer",
    project_role="viewer",
    allowed={"read": True, "write": False, "run": False, "deploy": False, "admin": False},
    platform_allowed={"read": True, "write": False, "run": False, "deploy": False, "admin": False},
    required_role={
        "read": "viewer",
        "write": "developer",
        "run": "developer",
        "deploy": "maintainer",
        "admin": "admin",
    },
    role_labels={"viewer": "Viewer", "developer": "Editor", "maintainer": "Maintainer", "admin": "Owner"},
)
