# Proposal: notifications, comments and notes (not implemented)

Contract first, in the `api/planned/` style (models with an `EXAMPLE`, routes answer 501). Tracks ISS-0277 and ISS-0283.

**Status 2026-12-20: built** (ISS-0277, ISS-0230 closed). Choices: the contracts live in `api/schemas/comments.py` (no `api/planned` stage, they were implemented in the same branch); comments stay on the model version; deletion is soft; no per-user settings, email or webhooks; alerts, rollouts and stopped runs are derived at read time instead of a `notify` call. Left open: ISS-0290 (bundles), ISS-0291 (settings), ISS-0292 (graph comments), ISS-0293 (more deployment events).

## What exists today

| Feature | State |
|---|---|
| Notification bell | `GET /notifications`, `/notifications/counts`, `PATCH /notifications/{id}`, `POST /notifications/read-all`. Items are derived from runs (finished, failed); only the read flag is stored (`notification_reads`). Filters All, Mentions, Alerts; Mentions is always empty. |
| Activity feed | `GET /activity`: run started/finished/failed and dataset uploaded. The contract also lists model_promoted, comment_added, project_created, member_added, sweep_finished, which are never produced. |
| Audit log | Admin only, immutable, covers access, secrets, settings, runs. Not a user-facing feed. |
| Comments | Only on model-graph nodes: `GET/POST /model-graphs/{id}/comments`, reply, resolve (`PATCH`). No edit, no delete, `@mention` text is stored but `mentions` stays empty and nobody is notified. Comments are not in bundles. |
| Notes | Model card `notes` (editable markdown through `PUT .../card`). Project `notes` is always null with no write route; the Overview Notes tab only shows the empty text. No notes on runs, models, pipelines, datasets. Run, recipe and pipeline names are the only free text. |
| Toasts | Client side only (action results); not stored. |

## Gaps

1. Notifications for deployment alerts (`deployment_alerts`), rollout steps, sweep and import finishing, automation runs that fail, being added to a project, mentions.
2. A generic comment thread attachable to a run, model version, pipeline, dataset and deployment, with edit, delete, resolve and mentions.
3. Notes: project notes (write), and a short markdown note on runs, model versions, pipelines and datasets.
4. Per-user notification settings (which kinds, email later).

## Proposed contract (all under `api/planned/workspace.py`)

Targets share one reference model so a screen can attach any of them:

```python
class ObjectRef(Contract):            # already in schemas/notifications.py
    kind: Literal["run", "model_version", "pipeline", "dataset", "deployment", "model_graph", "project"]
    id: str
    label: str | None
```

### Comments (new store `comments`, project scoped, `project_id` filtered)

| Route | Body, response |
|---|---|
| `GET /comments?target_kind=run&target_id=...&status=open` | `Page[Comment]` |
| `POST /comments` | `CommentCreate {target: ObjectRef, text (markdown, max 4000), parent_id?}` -> `Comment` (201) |
| `PATCH /comments/{id}` | `CommentUpdate {text?, resolved?}` author or project admin -> `Comment` |
| `DELETE /comments/{id}` | author or project admin; soft delete, keeps the thread shape (204) |

`Comment {id, target, author: ActorRef, text, mentions: list[UserRef], created_at, edited_at, resolved_by?, resolved_at?, reply_count}`. Mentions are resolved on the server from `@email-local-part` against project members (this fixes ISS-0283); unknown handles stay as text. Graph comments keep their routes and are listed through the same read route for the node anchor (`target.kind = model_graph`, anchor in `node_uid`).

### Notes

| Route | Body, response |
|---|---|
| `GET /notes/{target_kind}/{target_id}` | `Note {markdown, updated_by, updated_at, revision}` (empty note, not 404) |
| `PUT /notes/{target_kind}/{target_id}` | `NoteWrite {markdown (max 20000), base_revision}`; 409 on a stale revision like pipelines |
| `PATCH /projects/{id}` | accept `notes` so the existing Overview tab becomes editable |

Notes are stored once per target (`notes` table: project_id, target_kind, target_id, markdown, revision, updated_by, updated_at). They go into bundles (the export dialog already says comments and notes are not bundled yet).

### Notifications

Keep the derived model for runs and add a small stored table for events that cannot be derived: `notifications(id, project_id, user_id, kind, severity, title, text, target_kind, target_id, created_at)`, written by a `notify(user_ids, kind, target, ...)` helper called from the run finisher, the alert evaluator, rollout steps, the comment service (mentions and replies to your comment), member add and automation failure. The existing read routes return both sources merged. New `kind` values: `deployment_alert`, `deployment_unhealthy`, `rollout_step`, `sweep_finished`, `import_finished`, `automation_failed`, `mention`, `comment_reply`, `added_to_project`.

| Route | Body, response |
|---|---|
| `GET /notification-settings` | `NotificationSettings {kinds: {kind: bool}}` per user, default all on except `run_finished` for runs you did not start |
| `PUT /notification-settings` | same shape |

### Activity

Produce the verbs the contract already lists (`comment_added`, `model_promoted`, `member_added`, `project_created`, `sweep_finished`) from the same helper, so the Overview Activity card and the feed agree.

## Frontend on example data

1. Comment drawer component (reused by run detail, model page, pipeline canvas, dataset page), mocked from `Comment.EXAMPLE`.
2. Notes panel (markdown view and edit) replacing the Overview Notes tab text and added to run detail and model version pages.
3. Bell: new kinds with icons, Mentions tab filled, a link to settings.

## Build order and tests

1. Contracts in `api/planned/workspace.py`, shown in `/docs`.
2. UI on examples. 3. Stores and routes (Alembic revision, `project_id` filter, role: viewer reads, developer writes, author edits own). 4. `notify` helper wired to the producers.
Tests: mention creates a notification for a member and not for a non-member; viewer cannot write; stale note revision gives 409; deleting a comment keeps replies; a failed run, an alert and an automation failure each notify once; bundles round-trip notes.

## Open decisions for you

Email or webhook delivery (out of scope here); whether comments on a model version should follow the version when it is promoted or stay on the version; whether deletion is soft or hard; whether per-user settings are needed in the first slice.
