# Group 5 (Admin) end-to-end test report

Date 2026-12-20. Branch `worktree-agent-a8d618133c4c8fd6a`, rebased on `origin/main` (fcd59a2).
Stack: own backend on :8034 (throwaway `RUNTIME_PATH`, demo project seeded, `API_TOKENS` on, Redis db 10), `vite preview` on :3134 built against it, headless Chrome through Playwright, plus direct API calls with bootstrap-admin, developer and viewer tokens. Compute registration was run with `ORCHESTRATION_BACKEND=shared_memory` (in `local` mode the API answers 409, which is correct and was checked).
Nothing here was run against Docker, a real worker or real cloud services. Roles in project `p_0ea3302e4804`: admin (bootstrap token), maintainer/developer (Asha), viewer (Sam).

Result key: pass, fail (ISS row), n/t (not tested).

## Team (`/team`)

| Case | Steps | Expected | Result |
|---|---|---|---|
| Invite by API | POST `/auth/invites` email+role | 201, link with one-time token | pass |
| Invite, bad email | email `bad` | 400 | pass |
| Invite, duplicate | same email again | 409 "resend it instead" | pass |
| Invite in UI | Invite..., enter email, Send | row under Pending invites | pass |
| Resend, cancel in UI | Resend, Cancel on the pending row | new link toast, row removed | pass |
| Accept invite | POST `/auth/invites/accept` with token | user created, personal token shown once | pass |
| Accept reused link | same token again | 400 invalid | pass |
| Role change, API | PATCH `/auth/users/{id}` role developer; role `superuser` | 200; 422 | pass |
| Role change, UI | QA One Editor to Viewer in the table | role saved | pass |
| Disable user | PATCH `disabled: true` | greyed row, no sign-in | pass (API and Team display); re-enable only from Access: ISS-0274 |
| Remove user | any route or button | n/a | fail: no delete route, ISS-0274 |
| Project member role, remove | PUT, DELETE `/projects/{id}/members/{user}`; remove twice | 200, 204, second call 404 | fail: second call is 400, ISS-0276 |
| Remove and re-add member in UI (Access) | trash icon, Add user | row gone, row back | pass; no confirmation, ISS-0279 |
| Maintainer opens project | Asha (maintainer) GET `/projects/{id}` | 200 | fail before fix: 500; fixed, ISS-0270 |
| Developer and viewer limits | developer on users, invites, secrets, audit, settings, compute registrations; viewer on writes | 403 | pass |

## Secrets (`/secrets`)

| Case | Steps | Expected | Result |
|---|---|---|---|
| Create, API and UI | `UI_SECRET` through the Add form; `QA_API_KEY` by API | row with dots, value never echoed | pass (value not in list, edit dialog, audit CSV or backend log) |
| Name rules | `qa_bad`, duplicate `HF_TOKEN`, empty value, run scope without run | 422, 409, 422, 404 | pass |
| Empty stage list message | stages `[]` | readable error | fail, wording `unknown: none`, ISS-0276 |
| Edit stages | PATCH, Edit dialog | saved | pass (API); dialog opens, Save n/t |
| Rotate | POST `/secrets/{name}/rotate` | new rotated_at | pass (API); no UI path for a normal secret, ISS-0275 |
| Delete | Edit, Delete, confirm; DELETE twice | gone; 204 then 404 | pass |
| Usage | GET `/secrets/usage` | empty list until a run reads one | pass (no run read a secret here; injection into a run n/t) |
| Role | developer on `/secrets` | 403 | pass |

## Access tokens (`/team`, `/access`)

| Case | Result |
|---|---|
| Create token (UI New Token and Access New token, API), token shown once, only prefix afterwards | pass |
| Role above owner's role refused (400 "cannot have a higher role") | pass |
| Revoke (UI and API), revoked token answers 401, list shows state `revoked` | pass |
| Admin creates a token for another user (`user_id`) | pass |
| Revoke with no confirmation on Access | fail (low), ISS-0279 |

## Audit log (`/audit`)

| Case | Result |
|---|---|
| Events recorded for invites, role changes, disable, member add/remove, secret create/update/rotate/delete, token create/revoke, settings change, bundle export, project create, run start/stop, failed secret creates (outcome `failed`) | pass |
| Filters: action, actor, resource type, since/until (API); Action filter and Details panel (UI) | pass |
| Cursor paging (`next_cursor`), CSV export of a filtered set, export carries no secret value | pass |
| Unknown `action` value | fail: 200 with no rows instead of 422, ISS-0276 |
| Non-admin | 403 | pass |

## Compute and machine registrations (`/compute`)

| Case | Result |
|---|---|
| Register in `local` mode | 409 with a clear message; UI shows it | pass |
| Register in `shared_memory` mode, command shown once, Redis password masked | pass |
| List registrations (state pending/revoked); Revoke through the UI confirm dialog and by API; revoke twice idempotent; unknown id 404; developer 403 | pass |
| A machine actually joining with the token, utilisation of a remote machine | n/t (no worker started) |

## Settings (`/settings`)

| Case | Result |
|---|---|
| Catalog shows editable fields only for runtime settings; secrets reported set/not set; Redis URL credentials masked | pass |
| Edit `PIPELINE_WORKERS` (UI) and `MAX_UPLOAD_MB` (API); value below minimum; non-editable key | pass (200; 422 naming the field; 422 extra forbidden) |
| Back Up Now, list, Export, Restore, Delete backup, restore or delete an unknown id (404), Reset dialog | pass for the settings file |
| Restore and Reset of edited runtime values | fail: runtime overrides are outside backup and reset, ISS-0273 |
| Import with wrong shape | 422 | pass |

## Bundles (Overview, Share...)

| Case | Result |
|---|---|
| Export preview groups (model graphs, dataset versions, run records), per-item options, "secrets never included" | pass |
| Export (202, job, status `ready`, download is a zip with manifest and signature) | pass |
| Import into the same project: items marked `identical`; into a new project: `new`, apply 202, graph appears | pass |
| Tampered file: preview says `hashes_valid: false`, apply answers 409 | pass |
| Not a zip | 422 | pass |
| Viewer cannot export or import | 403 | pass |
| Import of datasets with data, name-clash resolutions `replace` and `rename` | n/t |

## SDK page (`/sdk`)

pass: loads for every role, snippets use `$MW_TOKEN` and the project id, no real token appears. Only the REST client is shipped; the Python and CLI entries of the contract example are absent (package name pending), not recorded as a defect.

## Automations (`/automations`)

| Case | Result |
|---|---|
| Create (UI: New, name, Add action Run pipeline, Save; API) | pass |
| Invalid cron | 400 | pass |
| Reference to a missing pipeline | fail: accepted, ISS-0271 |
| Enable toggle (PATCH), edit (PUT needs `base_revision`; stale revision gives 409) | pass |
| Run Now (UI and API): execution created and linked in the run history | pass for the start; the run itself was queued (no worker in shared mode) so a finished result was not checked |
| Delete (UI confirm, API 204, then 404) | pass |
| Viewer: write controls | fail: enabled in the UI, 403 on click, ISS-0272 |
| Labels and history text | fail (low): raw user id, stale run history, ISS-0279 |

## Plugins, Classroom

pass: both routes render the ComingSoon page; `/api/v1/plugins` and `/api/v1/classroom` answer 501.

## Notifications (bell)

pass: bell lists run finished and failed items, counts per user (Asha's unread counts are independent of the admin's), mark one read, read all, read-all by filter, unknown id 404, Mentions tab empty. What is missing is in the proposal (ISS-0277, ISS-0283).

## Not covered here

Multi-session editing of one pipeline was checked at API level only: two writers with the same `base_revision` give 200 then 409 for pipelines, data pipelines and automations; the UI conflict dialog, presence and live co-editing were not driven. Failure of API restart mid-run, real deployments and real workers belong to other groups.

## Changes on the branch

Fixed ISS-0270 (schema role literal, test `tests/security/test_project_detail_roles.py`). Rows ISS-0271 to ISS-0279 are recorded, open.
