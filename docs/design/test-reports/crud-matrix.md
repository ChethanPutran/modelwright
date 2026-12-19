# CRUD matrix: tables of migrations 0001-0020 against the API and the UI

Method: the 47 tables declared in the stores (`__tablename__`) were matched with `/openapi.json` (334 paths) and with the calls in `frontend/src`. "API" and "UI" columns say which of Create, Read, Update, Delete exist. `-` means missing; `sys` means written by the platform on purpose; `by design` means immutable. "Tested" says what was exercised in the group 5 run (A = API probe, U = driven in the browser); everything else is read from code and routes only, so it is not tested here and is left to the group that owns the screen.

Files that are not tables but are resources: dataset files, model graph packages and revisions, custom components, model cards, graph comments, bundle exports, plugin and classroom records (the last two answer 501).

## Identity, access, admin

| Table | API C/R/U/D | UI C/R/U/D | Tested | Gap |
|---|---|---|---|---|
| users | C R U - | C R U - (Access form, Team table) | A, U (role) | no delete, no disable on Team: ISS-0274 |
| projects | C R U D (empty only; default protected) | C R U D (project dialog and Access) | A (create, rename, delete, non-empty refused 409, default refused 400) | none |
| project_members | C R U D (PUT/DELETE) | C R U D (Access) | A, U (remove, add) | 400 instead of 404 on delete: ISS-0276; no confirmation: ISS-0279 |
| invites | C R D (+ resend, accept) | C R D | A, U | none (update = resend) |
| api_tokens | C R D (revoke keeps the row) | C R D | A, U | none; revoke needs no confirmation on Access |
| secrets | C R U D (+ rotate) | C R U D | A, U | rotate not reachable: ISS-0275 |
| secret_uses | R (`/secrets/usage`) sys | R | A | none |
| audit_events | R, export; by design immutable | R, export | A, U | unknown filter value: ISS-0276 |
| user_preferences | R, dismiss (`/onboarding`) | R, dismiss | not tested | "Preferences..." entry in Settings sidebar is greyed: no preferences screen |
| notification_reads | U (read, read-all) over derived items | U | A, U | notifications are derived from runs only: ISS-0277 |
| machine_registrations | C R D (revoke keeps row) | C R D | A, U | none; update n/a |
| machine_samples, step_resource_samples | R through compute and step views, sys | R | not tested | none |

## Runs and pipelines

| Table | API | UI | Tested | Gap |
|---|---|---|---|---|
| pipeline_definitions (pipelines, data pipelines, recipes' parent) | C R U D with `base_revision` (409 on stale) | C R U D | A | none |
| pipeline_runs | C (execute, recipe, automation, sweep), R, U (pause, resume, stop, node settings), D only cancels | C R U, stop | A (automation start) | no delete or archive of a finished run: ISS-0278 |
| pipeline_steps, step_metrics, step_logs | R, sys | R | not tested | by design |
| lineage_edges, run_artifacts | R, sys | R | not tested | no artifact delete; checkpoints have retention only |
| jobs | C (stage `add`), R, cancel (DELETE) | C R, cancel | not tested | none (cancel is the delete) |
| data_previews | C (previews), R | C R | not tested | no delete (cache) |

## Data

| Table | API | UI | Tested | Gap |
|---|---|---|---|---|
| (dataset files) | C (upload), R, D; no update | C R D | not tested | no rename: ISS-0278 |
| dataset_imports | C (hub import), R through jobs | C R | not tested | no delete, by design a job |
| storage_connections | R only | R; Add shows "added through the API for now" | not tested | no create, update, delete: ISS-0148 |
| labeling_tasks | C R D | C R D | not tested | no update: ISS-0278 |
| labeling_items | R (queue, item), sys | R | not tested | none |
| annotations | C, D | C, D | not tested | no edit: ISS-0278 |
| labeling_skips | C (skip) sys | C | not tested | none |

## Build and train

| Table | API | UI | Tested | Gap |
|---|---|---|---|---|
| (model graphs, revisions) | C R U D, revisions R | C R U D | A | none |
| (custom components) | C R U D, register, test | C R U D | not tested | none |
| (graph comments) | C R, reply C, resolve U; no edit or delete | C R, resolve | A | no edit/delete: ISS-0277 |
| (recipes, in definitions) | C R U D | C R U D | not tested | none |
| sweeps | C R D, actions (stop etc.) | C R D | not tested | no update, fine (immutable after start) |
| sweep_trials | R sys | R | not tested | none |
| project_settings (checkpoint retention) | R, U (PUT) | R, U | not tested | none |
| model_import_analyses | C (analyse, import) | C | not tested | no list or delete: ISS-0278 |
| assistant_conversations, assistant_messages | C, R one, messages C, proposal PATCH | C R | not tested | no list, no delete of a conversation: ISS-0278 |
| automations | C R U D (+ catalog) | C R U D | A, U | reference validation: ISS-0271 |
| automation_runs | C (run now, schedule), R | C R | A, U | none |

## Ship

| Table | API | UI | Tested | Gap |
|---|---|---|---|---|
| registered_models | C R D; no update of description or task | C R D | A (create, duplicate 409, delete) | no update: ISS-0278 |
| model_versions | C R U (stage, description) D, card PUT, exports C | C R U D | not tested | none |
| (deployments, containers) | C (deploy), R, U (restart, routing token), D | C R D | not tested | none |
| rollouts, rollout_stages | C (from a deployment), R, U (actions) | C R U | not tested | no delete: ISS-0278 |
| alert_rules | R, U (PUT replace set) | R U | not tested | none |
| deployment_alerts | R sys | R | not tested | no acknowledge or comment: proposal |
| deployment_metric_buckets, drift_scores | R sys | R | not tested | none |
| (evaluation reports) | C (stage), R, PDF | C R | not tested | no delete: ISS-0278 |
| (batch inference jobs) | C, R, predictions | C R | not tested | no delete: ISS-0278 |
| bundle_imports | C (preview), apply | C | A, U (via API) | no list or cancel |
| (bundle exports) | C, R, download | C R | A | no delete or list: ISS-0278 |
| (plugins, classroom, federated) | routes answer 501 / federated-jobs R and actions | ComingSoon | A (501) | planned |

## Summary

Resources with every verb the product needs: pipelines and data pipelines, model graphs, custom components, recipes, secrets, automations, projects (empty), project members, invites, tokens, machine registrations. Most gaps are "no delete or archive of finished things" (runs, reports, inference jobs, exports, rollouts, conversations) and "no update" on small records (registered model, dataset, labeling task, annotation); each needs a decision on immutability before a route is added. The only defect found by exercising CRUD was ISS-0270 (maintainer 500) and the validation gap ISS-0271.
