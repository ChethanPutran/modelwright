"""Comments, notes and the notifications they cause: checks that a target exists in the project, reads the project's
members for mentions, and hands the rules to ``core/features/collaboration``."""

from __future__ import annotations

from typing import Any

from backend.controllers.workspace_controller import WorkspaceController
from backend.core.features.collaboration import mentions, service
from backend.core.features.collaboration.store import CollaborationStore, get_collaboration_store
from backend.core.features.registry.store import RegistryError, get_registry_store
from backend.core.features.workspace.runs import run_label
from backend.core.features.workspace.store import get_workspace_store
from backend.core.tenancy.identity.store import Principal, get_identity_store


class TargetNotFoundError(LookupError):
    """The object a comment or note is attached to does not exist in the project."""


class CollaborationController:
    def __init__(self, workspace: WorkspaceController | None = None) -> None:
        self.workspace = workspace or WorkspaceController()

    @property
    def store(self) -> CollaborationStore:
        return get_collaboration_store()

    async def target_label(self, project_id: str, kind: str, target_id: str) -> str:
        """The display name of a target; ``TargetNotFoundError`` when it is not in the project."""
        label: str | None = None
        if kind == "project":
            project = await get_identity_store().project(project_id) if target_id == project_id else None
            label = str(project["name"]) if project else (project_id if target_id == project_id else None)
        elif kind == "run":
            runs = await self.workspace.runs(project_id)
            run = next((r for r in runs if str(r.get("execution_id")) == target_id), None)
            number = run.get("run_number") if run else None
            label = (f"#{number}" if isinstance(number, int) else run_label(run)) if run else None
        elif kind == "pipeline":
            found = [d for d in await get_workspace_store().list_definitions(project_id) if d["id"] == target_id]
            label = str(found[0]["name"]) if found else None
        elif kind == "model_graph":
            found = [g for g in await self.workspace.graphs(project_id) if g.get("id") == target_id]
            label = str(found[0].get("name") or target_id) if found else None
        elif kind == "dataset":
            found = [d for d in await self.workspace.datasets(project_id) if str(d.get("id")) == target_id]
            label = str(found[0].get("name") or target_id) if found else None
        elif kind == "model_version":
            name, _, version = target_id.rpartition(":")
            try:
                await get_registry_store().get_version(project_id, name, int(version))
                label = f"{name} v{version}"
            except (RegistryError, ValueError):
                label = None
        else:  # deployment: the deployment stores are not project-indexed here; the comment is project scoped anyway
            label = target_id
        if label is None:
            raise TargetNotFoundError(f"No {kind.replace('_', ' ')} {target_id!r} in this project")
        return label

    async def list_comments(
        self, principal: Principal, project_id: str, kind: str | None, target_id: str | None, status: str
    ) -> list[dict[str, Any]]:
        comments = await self.store.list_comments(project_id, kind, target_id)
        views = service.thread_views(comments, principal, status)
        # Newest thread first, replies stay under their comment in time order.
        threads: list[list[dict[str, Any]]] = []
        for item in views:
            if item["parent_id"] is None:
                threads.append([item])
            else:
                threads[-1].append(item)
        threads.sort(key=lambda t: t[0]["created_at"], reverse=True)
        return [item for thread in threads for item in thread]

    async def mentionable(self, project_id: str) -> list[dict[str, Any]]:
        """Who ``@handle`` can name in this project, with the handle the autocomplete inserts."""
        members = await WorkspaceController.members(project_id)
        handles = mentions.handles(members)
        return [
            {
                "user_id": m["user_id"],
                "name": m["name"],
                "email": m.get("email"),
                "role": m["role"],
                "handle": handles[str(m["user_id"])],
            }
            for m in sorted(members, key=lambda m: str(m["name"]).lower())
        ]

    async def create_comment(
        self,
        principal: Principal,
        project_id: str,
        target: dict[str, str | None] | None,
        text: str,
        parent_id: str | None,
    ) -> dict[str, Any]:
        resolved_target: dict[str, str | None]
        if parent_id:
            resolved_target = {"kind": "", "id": "", "label": None}  # replaced by the parent's target in the service
        elif target is None:
            raise service.CommentInvalidError("A comment needs a target")
        else:
            label = await self.target_label(project_id, str(target["kind"]), str(target["id"]))
            resolved_target = {"kind": target["kind"], "id": target["id"], "label": label}
        members = await WorkspaceController.members(project_id)
        return await service.create(self.store, principal, project_id, members, resolved_target, text, parent_id)

    async def update_comment(
        self, principal: Principal, project_id: str, comment_id: str, text: str | None, resolved: bool | None
    ) -> dict[str, Any]:
        members = await WorkspaceController.members(project_id) if text is not None else []
        return await service.update(self.store, principal, project_id, members, comment_id, text, resolved)

    async def delete_comment(self, principal: Principal, project_id: str, comment_id: str) -> dict[str, Any]:
        return await service.delete(self.store, principal, project_id, comment_id)

    async def get_note(self, project_id: str, kind: str, target_id: str) -> dict[str, Any]:
        await self.target_label(project_id, kind, target_id)
        return await self.store.get_note(project_id, kind, target_id)

    async def put_note(
        self, principal: Principal, project_id: str, kind: str, target_id: str, markdown: str, base_revision: int | None
    ) -> dict[str, Any]:
        await self.target_label(project_id, kind, target_id)
        return await self.store.put_note(
            project_id, kind, target_id, markdown, base_revision, service.author_of(principal)
        )
