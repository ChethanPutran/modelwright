# UI CRUD audit: backend operations against the screens

Audit of 2026-12-20 (branch `feat/ui-crud-gaps`). For every resource with implemented routes (`api/routes`, not the
501 contracts in `api/planned`), the operations the backend offers and whether a screen exposes each one with a button,
form or dialog. Planned-only areas (plugins, classroom, federated, assistant) are left out: their screens show "coming
soon" until their backends exist.

Status: **yes** = exposed; **added** = added on this branch; **gap** = backend exists, no UI (ISS row); **no route** =
the UI would need a backend route that does not exist (ISS row); **n/a** = not meant for a screen (stage API, legacy).

Destructive and admin actions confirm through the shared `ConfirmDialog` / `useConfirm` (`frontend/src/components/ui`),
which also asks for a name on create and rename.

| Resource | Backend operations | UI status | Action |
|---|---|---|---|
| Projects (`/projects`) | list, templates, create, get, overview, rename/describe (PATCH), delete, members set/remove, candidates | create, members: yes; rename, delete: **added** visibly | Rename and Delete were hover-only on list rows and missing on grid tiles; now on every row (own column) and tile, delete confirms; the projects-home sidebar reloads after a change (`notifyProjectsChanged`) |
| Deployments (`/deployment/deployments`) | list, get, restart, predict, routing-token (upgrade in place), delete | list, get, restart, try: yes; delete, upgrade: **added** | Remove… now calls `DELETE /deployment/deployments/{id}` (deletes cloud endpoints too; it used the Docker-only containers route); Upgrade… (Docker targets) calls `routing-token` (ISS-0165) |
| Monitoring and rollouts | metrics, alerts, alert rules get/put; rollouts start/list/get/metrics/pause/resume/promote/rollback | yes | Roll back now confirms with the shared dialog |
| Compute machine registrations | create (join token), list, revoke | create: yes; list, revoke: **added** | "Machine registrations" panel with state and Revoke…; Machines shows "not registered" (`registered: false`) |
| Compute (machines, utilisation, costs, queue, backends) | read | yes | — |
| Hub import (`/data-sources/{id}/imports`) | import with `token_secret` | **added** | Access token select: project secrets allowed for `data_collection` (from `GET /secrets`) |
| Data sources (providers, connections, search, filters, details) | read | yes | — |
| Datasets | upload, list, get, details, stats, quality, versions, diff, samples, delete | delete: **added** | Delete… removes the selected version (one upload); the others stay |
| Data pipelines | create, list, get, update (PUT, incl. name), delete, yaml, previews, builds | create, edit, preview, build: yes; rename, delete: **added** | Rename… / Delete… per row; New uses the dialog instead of `window.prompt` |
| Automations | catalog, create, list, get, put, enable (PATCH), delete, run now, runs | delete, rename: **added** | Rename… / Delete… in the heading |
| Background and pipeline jobs (`/jobs/{id}/{action}`) | pause, resume, stop | **fixed** | A held background job reports status `paused` and lost its Resume/Stop; now kept (`isJobControllable`, `isJobPaused`) |
| Runs (executions) | list, get, logs, metrics, controls (run, step), step settings, cancel, record, compare, audit bundle, failure, checkpoints, promote, rerun | yes | — |
| Saved pipelines (`/pipelines/definitions`) | create, list, get, put, delete, code | create, open by link, save: yes; list, delete: **gap** | ISS-0207 |
| Pipeline templates | list, get, instantiate | yes | — |
| Recipes | create, list, get, put, form, run, estimate | edit, run, estimate: yes; create: **gap**; delete: **no route** | ISS-0208, ISS-0209 |
| Sweeps | create, list, get, trials, pause/resume/stop, train best | controls: yes; create: **gap**; delete: **no route** | ISS-0208, ISS-0209 |
| Labeling tasks | create, list, get, queue, items, annotate, delete annotation, skip, disagreements, export, save version | annotate…: yes; create task: **gap**; delete task: **no route** | ISS-0208, ISS-0209 |
| Models registry | create, get, list, add version, update version, card get/put/pdf, export formats, exports | versions, card, export, deploy: yes; register a model or version by hand: **gap**; delete: **no route** | ISS-0208, ISS-0209 |
| Model Studio graphs and custom components | full CRUD, revisions, diff, comments, inspections, code, export, templates, import | yes | — |
| Evaluation reports, batch inference | reports read; batch jobs create, list, summary, predictions, stop | yes | — |
| Secrets | create, list, usage, update, rotate, delete | yes | Delete now confirms with the shared dialog |
| Users, tokens, invites (`/auth`) | users create/update, tokens create/revoke, invites create/resend/revoke/accept | yes | — |
| Settings catalog (`/settings/catalog`, `PATCH /settings/runtime`) | read, change editable runtime settings | yes | All editable runtime settings are numbers and are editable |
| Legacy JSON settings (`/settings/`, reset, import, export, backups, modules, validate, env) | read and write `settings.json` | **gap** | ISS-0210 |
| Checkpoint retention, bundles, notifications, audit log, onboarding, sample projects, SDK | as implemented | yes | — |
| Stage job routes (`/<stage>/add`, `/execute`, `/status`, `/jobs`, `/statistics`, tokenizer encode/decode) | per-stage jobs | n/a | Driven by the pipeline and `/jobs`; no screen intended |
| Remaining `window.confirm` (Plugins approve, Templates replace canvas, Models deploy, Builder clear, Access delete project) | — | gap (look) | ISS-0211 |

Verification: the added actions were driven headlessly with Playwright against the worktree build and a worktree backend
on a scratch `RUNTIME_PATH` (projects rename and delete, registrations revoke, dataset delete, data pipeline rename and
delete, automation rename and delete, Hub import sending `token_secret`). Deployments and the Hub were answered from
their contract examples in the browser (no Docker daemon, no network); their backend routes have their own tests
(`tests/api/test_ship_routes.py`, `tests/api/test_data_sources.py`). Frontend unit tests cover the job-control helpers
(`tests/status.test.mjs`) and the projects-changed event (`tests/project.test.mjs`).
