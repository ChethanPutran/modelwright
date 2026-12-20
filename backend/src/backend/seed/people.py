"""Team and access area of the demo: local users who are members of the demo project, a pending invite, API tokens
and project secrets.

Everything is labelled as demo data. The users are local accounts with no token, so they cannot sign in; the invite
uses an ``example.com`` address (nothing is mailed: the platform has no mail sender); the token secrets are never kept
or shown, and one token is revoked; secret values are placeholders, not credentials.
"""

from __future__ import annotations

import logging

from backend.core.tenancy.identity.store import IdentityError, IdentityStore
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
    """Members, an invite and tokens (workspace-wide), and the project's secrets. Each part skips what is there, so a
    run after a failed one (whose users were left behind by an older version) or a second project's seed is safe."""
    users = {u["name"]: u for u in await client.get("/auth/users")}
    for name, role, email, project_role in MEMBERS:
        user = users.get(name)
        if user is None:
            user = await client.post("/auth/users", {"name": name, "role": role, "email": email})
            ctx.user_ids.append(str(user["id"]))
        await client.put(f"/projects/{ctx.project_id}/members/{user['id']}", {"role": project_role})
        ctx.count("members")
    open_invites = {i["email"].lower() for i in await client.get("/auth/invites")}
    known_emails = {str(u.get("email") or "").lower() for u in users.values()}
    for email, role in INVITES:
        if email in open_invites or email in known_emails:
            continue
        invite = await client.post("/auth/invites", {"email": email, "role": role})
        ctx.invite_ids.append(str(invite["id"]))
        ctx.count("invites")
    # A token left revoked by a removal (not by the demo's own design) is made again.
    listed = await client.get("/auth/tokens")
    have_tokens = {t["name"] for t in listed if not t.get("revoked_at")} | {
        t["name"] for t in listed if t.get("revoked_at") and any(n == t["name"] and r for n, _, r in TOKENS)
    }
    for name, days, revoke in TOKENS:
        if name in have_tokens:
            continue
        token = await client.post("/auth/tokens", {"name": name, "role": "viewer", "expires_days": days})
        ctx.token_ids.append(str(token["id"]))
        if revoke:
            await client.delete(f"/auth/tokens/{token['id']}")
        ctx.count("tokens")  # the secret in the answer is dropped here
    have_secrets = {s["name"] for s in await client.get("/secrets")}
    for name, stages in SECRETS:
        if name in have_secrets:
            continue
        await client.post("/secrets", {"name": name, "value": PLACEHOLDER, "scope": "project", "stages": stages})
        ctx.count("secrets")


async def remove_people(identity: IdentityStore, ctx: SeedContext) -> None:
    """Remove the users, invites and tokens this run made (a failed run must not leave them: they are platform-wide,
    so the project's deletion does not take them). Each removal that fails is logged and the rest go on."""
    for invite_id in ctx.invite_ids:
        try:
            await identity.cancel_invite(invite_id)
        except IdentityError as exc:
            logger.warning("Could not cancel demo invite %s: %s", invite_id, exc)
    for token_id in ctx.token_ids:
        try:
            await identity.revoke_token(token_id)
        except IdentityError as exc:
            logger.warning("Could not revoke demo token %s: %s", token_id, exc)
    for user_id in ctx.user_ids:
        try:
            await identity.delete_user(user_id)  # also drops the memberships and tokens of the user
        except IdentityError as exc:
            logger.warning("Could not remove demo user %s: %s", user_id, exc)
