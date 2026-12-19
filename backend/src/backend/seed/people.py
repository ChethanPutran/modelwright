"""Team and access area of the demo: local users who are members of the demo project, a pending invite, API tokens
and project secrets.

Everything is labelled as demo data. The users are local accounts with no token, so they cannot sign in; the invite
uses an ``example.com`` address (nothing is mailed: the platform has no mail sender); the token secrets are never kept
or shown, and one token is revoked; secret values are placeholders, not credentials.
"""

from __future__ import annotations

import logging

from backend.seed.client import SeedClient
from backend.seed.context import SeedContext

logger = logging.getLogger(__name__)

# (name, platform role, email, project role)
MEMBERS = (
    ("Asha Kumar (demo)", "developer", "asha.kumar@example.com", "maintainer"),
    ("Li Wei (demo)", "developer", "li.wei@example.com", "developer"),
    ("Sam Okafor (demo)", "viewer", "sam.okafor@example.com", "viewer"),
)
INVITES = (("new.member@example.com", "developer"),)
TOKENS = (("Demo CI pipeline", 30, False), ("Demo notebook (revoked)", 7, True))  # viewer tokens; secrets dropped
PLACEHOLDER = "demo-placeholder-not-a-credential"
SECRETS = (
    ("HF_TOKEN", ["data_collection", "finetuning"]),
    ("KAGGLE_KEY", ["data_collection"]),
    ("REGISTRY_PASSWORD", ["deployment"]),
)


async def seed_people(client: SeedClient, ctx: SeedContext) -> None:
    """Members, an invite and tokens (workspace-wide), and the project's secrets."""
    for name, role, email, project_role in MEMBERS:
        user = await client.post("/auth/users", {"name": name, "role": role, "email": email})
        await client.put(f"/projects/{ctx.project_id}/members/{user['id']}", {"role": project_role})
        ctx.count("members")
    for email, role in INVITES:
        await client.post("/auth/invites", {"email": email, "role": role})
        ctx.count("invites")
    for name, days, revoke in TOKENS:
        token = await client.post("/auth/tokens", {"name": name, "role": "viewer", "expires_days": days})
        if revoke:
            await client.delete(f"/auth/tokens/{token['id']}")
        ctx.count("tokens")  # the secret in the answer is dropped here
    for name, stages in SECRETS:
        await client.post("/secrets", {"name": name, "value": PLACEHOLDER, "scope": "project", "stages": stages})
        ctx.count("secrets")
