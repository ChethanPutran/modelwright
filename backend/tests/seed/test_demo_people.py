"""The demo's people are made once, reused by a later run and removed again by a failed one (ISS-0351)."""

from __future__ import annotations

import asyncio

import pytest

from backend.seed import people, project
from backend.seed.client import running_app, seed_client
from backend.seed.context import SeedContext


def _ctx(project_id: str, user_id: str) -> SeedContext:
    return SeedContext(project_id, user_id, "Demo data", {}, None, "pipeline")


async def _scenario() -> None:
    identity = project.identity_store()
    async with running_app(start=True) as api:
        user_id = await project.demo_user(identity)
        made = await identity.create_project("People test", "t", user_id)
        pid = str(made["id"])
        first = _ctx(pid, user_id)
        async with seed_client(api, pid) as client:
            await people.seed_people(client, first)
        assert len(first.user_ids) == len(people.MEMBERS) and first.invite_ids and first.token_ids
        names = {u["name"] for u in await identity.list_users()}
        assert {m[0] for m in people.MEMBERS} <= names

        # A second run (another project, users left by a failed older run) reuses them instead of failing.
        other = await identity.create_project("People test 2", "t", user_id)
        second = _ctx(str(other["id"]), user_id)
        async with seed_client(api, second.project_id) as client:
            await people.seed_people(client, second)
        assert not second.user_ids and not second.invite_ids and not second.token_ids

        # What the first run made goes away again.
        await people.remove_people(identity, first)
        names = {u["name"] for u in await identity.list_users()}
        assert not {m[0] for m in people.MEMBERS} & names
        assert not [i for i in await identity.list_invites() if i["id"] in first.invite_ids]


def test_people_are_reused_and_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    # People of its own: a full seed in the same test process leaves the demo's (they are platform-wide).
    monkeypatch.setattr(people, "MEMBERS", tuple((f"{n} 2", r, f"2.{e}", p) for n, r, e, p in people.MEMBERS))
    monkeypatch.setattr(people, "INVITES", tuple((f"2.{e}", r) for e, r in people.INVITES))
    monkeypatch.setattr(people, "TOKENS", tuple((f"{n} 2", d, r) for n, d, r in people.TOKENS))
    asyncio.run(_scenario())
