# D21: Screen API contracts

> **Status:** contracts only. The planned endpoints below are registered in the API with their request and response
> models and examples, and answer **501 Not Implemented** until a backend change implements them.

## Why

Every proposed screen (the design canvas) has its API written down before either side builds it, so the frontend and
the backend can work at the same time:

- **Frontend:** build the screen against the contract and call the endpoint through `apiService`. Until the endpoint
  exists it answers 501 and the screen shows "coming soon" (`components/ui/ComingSoon`) with no data. The frontend
  no longer builds data from the contract examples (the old `contractPreview.js` fallback is removed, ISS-0192); the
  examples are API documentation only, and `tests/api/test_no_example_responses.py` checks that no implemented route
  returns one.
- **Backend:** implement the endpoint with the same path and models. Move the models (with their examples) from
  `api/planned/` to `api/schemas/<area>.py`, register the real route, and delete the `planned(...)` call. Routes,
  controllers and services import models from `api/schemas` only; `api/planned` may import from `api/schemas`, never the
  reverse. A real route always wins: the planned router is included last in `main.py`.

Rules for changing a contract: change the model and its example where it lives (`api/planned/` while the route is
planned, `api/schemas/` once it is real) in the same PR as the frontend or backend work that needs it; `tests/api/test_planned_contracts.py` checks that every example validates, that every
planned route is reached (no real route hides it) and that it answers 501.

**Status (2026-12-18):** every proposed screen has a frontend built on these contracts, showing their example data (PRs #79–#83). The gaps found while building them are ISS-0062 to ISS-0065. The next step is the backend, screen by screen; each implemented route removes its `planned(...)` call.

**Demo data (2026-12-20, ISS-0190):** the screens no longer render the examples; the examples stay as OpenAPI
documentation. `python -m backend.seed` (`backend/seed/`) fills a "Demo project" through the real stores and, for
runs, models, people, data pipelines, bundles and the audit log, through this API called in-process, with real CPU
runs of a tiny model. Deployments, monitoring and rollouts need `--deploy` (Docker). `SEED_DEMO_ON_FIRST_START`
(off by default) seeds an empty database when the API starts. What stays empty in the demo, and why, is ISS-0224.

## Conventions

- Paths are plural and kebab-case under `/api/v1`; requests act in the project named by `X-Project-Id`.
- Growing lists return `Page{items, next_cursor}` and take `limit` and `cursor`; short catalogs return plain lists.
- Times are ISO 8601 strings in UTC; ids are strings.
- Long actions answer `202` with `{job_id}` (or `{execution_id}` for pipeline runs) and report progress through the
  existing jobs and executions APIs.
- Models forbid unknown fields (`extra="forbid"`), except models that **extend an existing response**: those list
  only the new fields and allow the rest.
- A model that already exists in the codebase is referenced, not redefined (typed loosely as an object in the planned
  model, with the existing schema named in its description).

## Security

Planned routes do nothing (501), but with authentication on they already pass through `auth.action_for` like any
route: GET is `read`, other methods `write`, `/deployment` `deploy`, `/settings` `admin`. When implementing an
administrative screen (secrets, plugins, audit, compute, team, bundles), call `auth.require(principal, "admin")` in
the route, and record and filter `project_id` for every new store of user resources (CLAUDE.md, security notes).

## Size

- 51 screens in five groups.
- 69 existing endpoints are used as they are.
- 190 new endpoints were registered as planned; 89 remain planned after the data and training, Model Studio, Home and build, Evaluate and ship, and Workspace and admin backends (2026-12-19).
  - Workspace and admin: 27 routes are implemented (audit log, secrets, team invites, compute
    backends/machines/utilization/queue/costs and machine registration, `/sdk`, bundle export and import); 9 admin
    routes stay planned (plugins, classroom).
- 23 existing endpoints need an extension (new fields or parameters); these are described below and are not
  registered twice.

## Changes to existing endpoints worth knowing

- `POST /pipelines/executions/{id}/rerun` is caught by the existing `POST /pipelines/executions/{id}/{action}` route
  (`pause`, `resume`, `stop`). Implement re-run as a new action of that route, with `RerunRequest` as an optional body.
- `GET /pipelines/templates` (and its `{id}` and `instantiate` routes) return a placeholder today and are not used by
  the UI (ISS-0059); the Templates screen replaces their shapes.
- `GET /pipelines/executions/{id}/logs` ignored `node_id` (ISS-0061, fixed).
- LM checkpoints are deleted after a completed run (`core/engines/ml/modalities/text/trainer.py`), so the Checkpoints screen needs a
  retention setting first.
- Edits and connections (2026-12-20, ISS-0148, ISS-0245 to ISS-0247, ISS-0274): `POST/PATCH/DELETE
  /data-sources/connections` and `GET /data-sources/forms/connection` (credentials only by project secret name, never
  returned); `PATCH /labeling-tasks/{id}` (name, question, classes appended) with `/labeling-tasks/forms/edit`;
  `PATCH /sweeps/{id}` (name) with `/sweeps/forms/rename`; `DELETE /auth/users/{id}` (admin; not yourself, the bootstrap
  admin or the last admin); `DELETE /datasets/{id}` answers 409 naming the labeling tasks and data pipelines that read it.
- Create forms and deletes (2026-12-20, ISS-0208, ISS-0209): `GET /recipes/forms/create`, `/sweeps/forms/create`,
  `/labeling-tasks/forms/create`, `/models/forms/create` and `/models/forms/version` return a `CreateForm`
  (`api/schemas/forms.py`: fields with type, options, default, required, `source` for the project's datasets, recipes,
  model graphs and run models, `item_fields` for a list of rows); the screens' "New …" dialogs draw them. `DELETE
  /recipes/{id}`, `/sweeps/{id}` (409 until ended), `/labeling-tasks/{id}`, `/models/{name}` and
  `/models/{name}/versions/{v}` (409 while deployed) are project-scoped writes with a `resource_deleted` audit event.

## Home and build

Contract module: `api/planned/home_build.py`.

**Implemented (2026-12-19)**, from the stores (models still imported from the contract module):

- Workspace: `GET/POST /pipelines/definitions`, `GET/PUT/DELETE /pipelines/definitions/{id}`, `GET …/{id}/code`
  (`api/routes/pipeline.py`, `core/features/workspace/definitions.py`, table `pipeline_definitions`, Alembic 0009). YAML only:
  `format=python` answers 400 until the SDK can express pipelines (ISS-0101). The `POST /pipelines/execute` extension
  is done too: `pipeline_id` runs the stored document when `pipeline_json` is empty and is recorded on the run
  (`pipeline_id` in the run snapshot), which is how `latest_run` / `last_run` are found. The builder's "Save" also
  saves the pipeline to the project, and a saved pipeline copied into the builder runs with its `pipeline_id`.
- Sidebar `GET /workspace/sidebar`, EmptyStates `GET /workspace/empty-states`, Overview `GET /activity`,
  Notifications (`GET /notifications`, `/counts`, `PATCH /{id}`, `POST /read-all`), CommandPalette `GET /search`,
  Onboarding `GET /onboarding` (`api/routes/workspace.py`, `controllers/workspace_controller.py`, `core/features/workspace/`).
  Notifications are derived from finished and failed runs (`n_<execution id>`); only per-user read state is stored
  (table `notification_reads`). `/notifications` is a `read` action in `auth.action_for`.
- `GET /projects/candidates`, `GET /projects/{id}`, `GET /projects/{id}/overview` (`api/routes/projects.py`).
- TaskWizard `GET /model-studio/tasks` (`core/engines/model_studio/wizard.py`, from the starter templates).

What the stores do not record is returned as null or left out, never estimated: sidebar counts only for items with a
store behind them; overview `gpu_hours_month` (now nullable), `models`, `production_model`; activity and notification
actors (ISS-0102, ISS-0103).

**Implemented (2026-12-19, studio and home)**, models in `api/schemas/` (`model_studio.py`, `code_sync.py`,
`model_import.py`, `sample_projects.py`, `automations.py`, `workspace.py`), tables in Alembic 0017:

- TaskWizard `POST /model-studio/templates/{id}/instantiate` (`core/engines/model_studio/instantiate.py`: head width and
  table inputs read from the dataset, validated; no size options yet, ISS-0184).
- Onboarding `GET /sample-projects` and `POST /sample-projects/{id}/instantiate` (`core/features/samples/`: generated data, a
  sized graph and a saved pipeline; `job_id` is null because nothing is downloaded; since 2026-12-27 there is a sample for
  every kind of data (`library.py`), with a saved data pipeline where the data steps read that kind, and
  `tests/api/test_samples_run.py` runs each one to its end) and the new
  `POST /onboarding/dismiss` (`dismissed`, `dismissed_at` on `OnboardingChecklist`, table `user_preferences`,
  ISS-0179).
- Onboarding product tour (ISS-0605): `GET /onboarding/tour` serves its screens and steps (`core/features/workspace/tour.py`;
  a step's `target` names the sidebar element marked with `data-tour`, `page` is the page the UI opens for it, its `features`
  are steps of their own, and each how-to instruction names the `controls` the UI marks on the page) and
  `POST /onboarding/tour/complete` records that the caller finished or skipped it (`tour_completed`, `tour_completed_at`
  on `OnboardingChecklist`, key `tour` of `user_preferences.preferences`). `tour_url` stays for an external tour.
- Onboarding guided projects (ISS-0608, ISS-0610): `guided_projects` of `GET /onboarding/tour` holds the story and the
  steps of each (`core/features/samples/guides.py`; `guided_project` is the first, for older clients). In a step, `stage`
  is the form it fills in, `action` what its button does, `object` what it opens and `done_when` what the user has to do
  before the next one (`stage_added` waits for the step's own `stage`, such as a plugin's; ISS-0640). Plugins add guided
  projects through kind `content`. `POST /sample-projects/guided/start?guide_id=` creates the project with its model
  graph (`graph_id` null when it has none), and its data unless the user imports it (`GET /sample-projects/guided/{guide_id}/data` is that file), and returns the settings
  of the stages (`stages`) and the content of the buttons (`materials`). Names in braces there (`{recipe}`) stand for what
  the user makes; the UI looks it up in the project's lists and keeps it with the progress in the browser.
- ImportModel `GET /model-studio/import-sources`, `POST /model-studio/imports/analyses`, `POST /model-studio/imports`
  (`core/engines/model_import/`, table `model_import_analyses`; ISS-0175, gaps in ISS-0181).
- Automations: all ten routes (the plugin `plugins/modelwright-automations` over `core/features/automations/`, tables `automations` and `automation_runs`, scheduler in the
  lifespan; ISS-0176, disabled types in ISS-0180).
- CodeView `POST /model-studio/code-sync` (`core/engines/model_studio/code_sync.py`, ISS-0178; `report` is the validator
  report, ISS-0183).

Nothing in this section is still planned: the `/data-pipelines` routes are implemented too (see the DataPipeline section).

**Implemented (2026-12-19, wave 2):** all ten DataPipeline routes (`/data-pipelines` steps, list, create, get, update,
delete, yaml, previews, preview files, builds) over `core/features/data_pipelines/` (d11 §5.5); contracts in
`api/schemas/data_pipelines.py`. Remaining gaps: ISS-0155 to ISS-0162.

### Main

Projects home: sidebar of projects, start cards for a new project, and a recent-projects table with last run, run and artifact counts.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /projects` | Sidebar list and table rows: id, name, description, created_at, role (identity.projects_for). Search box filters this small list client-side. |
| `GET /projects/templates` | 'Start a project' cards: id, label, description, icon, path, pipeline_template_id (core/tenancy/project_templates.PROJECT_TEMPLATES). Rendered as served. |
| `GET /system/info` | Footer 'Local · 2 workers': workers (PIPELINE_WORKERS). Busy/idle count and backend name need the extension below. The built sidebar reads the line from `executor` in the planned `GET /workspace/sidebar` contract. |

**Extends**

| Endpoint | Change | Backend notes |
|---|---|---|
| `GET /projects` | optional include=stats adds last run, run count, artifact count and last-modified time to each project row | Per project: run_store count of runs and artifacts (run_store.list/artifacts with project_id), newest execution (orchestrator.list_executions_with_history(limit=1, project_id)) for last_run; modified_at = max(project.created_at, newest run started_at, newest graph updated_at, newest dataset created_at). Add a run_store count query rather than listing everything. Without include the response is unchanged. |
| `GET /system/status` | add orchestration backend and worker pool occupancy for the sidebar footer | general_controller.get_system_status: add orchestration_backend (settings.ORCHESTRATION_BACKEND), workers_total (PIPELINE_WORKERS, or live worker count from engine/orchestration in shared_memory mode) and workers_busy (running steps). Existing fields stay. |

**Open questions**

- Mockup start cards (Empty canvas, Image classifier, Tabular model, Language model) match /projects/templates; should ProjectTemplate gain a pipeline_template_id so a start card creates a saved pipeline from the Templates gallery instead of only opening a page?
- Run status values: confirm the run store's execution status vocabulary (orchestrator ctx.status) is the enum above.

### NewProject

Sheet to create a project with name, description, a starting point (template or copy of another project) and initial members.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /projects/templates` | 'Start from' tiles: id, label, icon; needs a short subtitle (extension below). |
| `GET /projects` | Choices for 'Copy a project' (id, name). |
| `POST /projects` | Create with name, description; response id, name, description, created_at, role. Extended below. |
| `PUT /projects/{project_id}/members/{user_id}` | Alternative to members in the create body: add each picked person after creation. |

**Extends**

| Endpoint | Change | Backend notes |
|---|---|---|
| `GET /projects/templates` | add subtitle, kind and pipeline_template_id; add 'time_series' and 'copy' entries from the backend | core/tenancy/project_templates.py: new fields on ProjectTemplate; 'copy' is kind='copy' (UI then shows a project picker). Time series entry only when a time-series pipeline template exists, else disabled with disabled_reason. |
| `POST /projects` | accept template_id, copy_from_project_id and member_ids; return where to open | routes/projects.create_project. template_id with a pipeline_template_id instantiates the template into a saved pipeline (see Workspace /pipelines/definitions). copy_from_project_id copies saved pipeline definitions only (not runs, datasets or graphs); caller needs read in the source project. member_ids: identity_store.set_member(role='developer') each, caller is admin of the new project. All in one request so a failure leaves no half-made project (delete on failure). |

**As implemented (2026-12-27, ISS-0495):** `POST /projects` takes `template_id` (a start card with a `pipeline_template_id`) or `pipeline_template_id` (any available template of the gallery) and returns `pipeline_id`, null for an empty project. Templates that train a Model Studio graph also get a small generated dataset and a graph sized for it (`core/features/samples/starters.py`); the text templates collect their own data. `member_ids` are added as developers (ISS-0607). `copy_from_project_id` is not built.

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /projects/candidates` | Enabled users the caller can add to a new project (Members field typeahead) | list[ProjectCandidate] | Same shape as GET /projects/{project_id}/candidates but not tied to an existing project; requires 'write' (may create projects). Must be declared before /{project_id} routes. Returns [] when auth is off. |

**Open questions**

- Copy a project: confirm 'pipelines, not data' means saved pipeline definitions only (Model Studio graphs not copied either?).
- Role given to members added at creation: developer by default, or a role picker?

### Overview

Project dashboard: KPI tiles, headline metric per run chart, production model card, recent runs and an activity feed.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /projects` | Header name, description, created_at for the current project (or the new GET /projects/{project_id} below). |
| `GET /projects/{project_id}/members` | '4 members' count; Share… opens member management (PUT/DELETE members). |
| `GET /pipelines/executions` | Recent runs table: execution_id, pipeline_name, status, started_at, ended_at (duration). Needs run_number and headline_metric (extension in Workspace/Overview below). Each run also carries `run_kinds`, the kinds of work its steps do (data, train, evaluate, optimize, release, deploy, inference, other; `run_store.STEP_KINDS`), behind the Runs screen's kind filter (`?kind=`, ISS-0539). |

**Extends**

| Endpoint | Change | Backend notes |
|---|---|---|
| `PATCH /projects/{project_id}` | accept notes (Notes tab, markdown) | New nullable notes column on projects (identity store migration); readable by project viewers, writable by developers (today PATCH needs admin; split the check for notes). |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /projects/{project_id}` | One project with member count (header) | ProjectDetail | identity_store.project + member count; 404 when the caller has no role (same rule as _require_project_role). |
| `GET /projects/{project_id}/overview` | KPI tiles, headline-metric series per run and production model card | ProjectOverview | Runs by status from run_store; metric series from each run's stored step metrics (orchestrator.get_execution_metrics / step stats, last value of the metric in an evaluation or training step); GPU hours from step start/end times of steps that reserved a GPU (scheduler), budget from a new optional project setting; storage from summing artifact sizes (artifact_files.describe) cached per run. Model tiles and production card come from the model registry and deployment monitoring owned by the Models/Monitoring screens; null until those exist. |
| `GET /activity` | Project activity feed (X-Project-Id), newest first | Page[ActivityEvent] | New append-only event table (project_id, actor_user_id, verb, object kind/id/label, created_at) written by run start/finish, dataset upload, model promotion, sweep finish and comments. Can share storage with the audit log if another group proposes one. |

**Open questions**

- Headline metric: per project setting, or inferred (first evaluation metric of the newest run)? Affects /overview and headline_metric on executions.
- GPU budget: is there a per-project budget anywhere? If not, gpu_hours_budget stays null and the tile shows hours only.
- Model registry, production model and deployment health/requests come from the Models/Monitoring screens' contracts; align ModelVersionSummary and DeploymentHealthSummary with them.

### CommandPalette

Global quick-open: actions, runs, models, datasets and pages matching a query, with prefixes > actions, # runs, @ people.

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /search` | Grouped quick-open results in the current project (X-Project-Id) | list[SearchGroup] | New core/search.py fanning out to: run_store (pipeline name, run number, step), model registry, datasets store, model graph store, saved pipelines (/pipelines/definitions), pipeline templates, evaluation reports (artifacts with category report), project members (people). Actions are generated from saved pipelines and stages (run pipeline X, new sweep on step Y) with an action id and params; the UI performs them through the normal endpoints. Simple case-insensitive substring ranking; no index needed at this size. |

**Open questions**

- 'Pages' group (e.g. 'Templates › Train a tabular model'): backend items are templates and reports; plain app pages (Settings, Datasets) are frontend routes. OK for the UI to add static page entries, or must page names come from the backend too?
  Decided (2026-12-19): app pages are routes, so the palette's "Go to" group comes from the frontend's one list of
  pages (`navigation/sections.js` `PAGES`: the sidebar rows plus `OTHER_PAGES`); `GET /search` returns only
  project objects and actions. `frontend/tests/routeReachability.test.mjs` fails when a route in `App.jsx` is neither
  in that list nor opened by a documented link (ISS-0131).
- Keyboard shortcuts (⌘R) are a UI concern and not part of the response; confirm.
- new_sweep depends on the Sweeps contract (other group).

### TaskWizard

Model Studio wizard: pick modality, task and dataset, choose a ranked starting architecture, set head and size, then open the graph.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /datasets` | Data step: id, name, kind, files, path (filter by kind matching the modality). |
| `GET /datasets/{dataset_id}/details` | Dataset preview; schema and row count need the extension below. |
| `POST /model-studio/validate` | Estimate line: summary.parameters, summary.training_bytes_estimate, summary.batch_example for the instantiated package. |
| `POST /model-graphs` | Continue: save the instantiated package as a new graph (response id, revision), then open it in Studio. |

**Extends**

| Endpoint | Change | Backend notes |
|---|---|---|
| `GET /datasets/{dataset_id}/details` | add record count and a typed schema (input/label tensors) for wizard step 3 | DatasetController.details: add num_records and schema from the trainer's data loaders (image folder: image uint8 [3,H,W] after the default resize + label int64 with class names; table: columns with dtypes). Existing fields unchanged. |
| `GET /model-studio/templates` | filter and rank templates for a modality, task and dataset, with size estimates | core/engines/model_studio/templates.py: add modality, task_id, description, rank_label, pretrained flag; when filters are given, return only matching templates ranked (rule-based on dataset size and modality), with parameters/training_bytes from analyze() at the dataset's shapes. Without query params the response keeps today's fields (package included) for the palette. Done (ISS-0067): `TemplateChoice` in core/engines/model_studio/templates.py; `dataset_id` is accepted but not used yet; `package` is left out of ranked lists. |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /model-studio/tasks` | Modalities and the tasks each supports (wizard steps 1-2) | list[ModalityTasks] | New list in core/engines/model_studio (next to templates.py), derived from templates' task and the trainer's supported tasks (core/engines/model_studio/trainer). Unsupported combinations listed with disabled=true. Not /tasks/* (HF task lists, not used by the pipeline). |
| `POST /model-studio/templates/{template_id}/instantiate` | Build a graph package from a template sized for a dataset (head, input shape, size option) | InstantiatedModel | Pure function, nothing saved: copy the template package, set input type from dataset schema and output head to num_classes, apply size option; run analyze() for the estimate. The UI saves it with POST /model-graphs. |

**Open questions**

- Pretrained architectures (ResNet-18, ViT-Tiny) do not exist as Model Studio templates; they depend on ImportModel. Should ranked results include importable library models, or only native templates?
- 'Head and size' step options are not shown in the mockup; confirm it is only num_classes plus a size option.

### Onboarding

First-run home: detected hardware, a 3-step getting-started checklist, a tour, and one-click sample projects.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /projects` | Empty list (besides default) switches the home to this screen; sidebar 'No projects yet'. |
| `GET /system/metrics` | '1 GPU found: RTX 4090 24 GB': gpu.count, gpu.devices[].name, memory_total_gb. |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /onboarding` | Getting-started checklist for the caller with done flags | OnboardingChecklist | Steps defined in a new core/onboarding.py; done computed: any non-default project the caller can open, any dataset in their projects, any run in their projects. cta.target is an ObjectRef-like page key, not a URL. |
| `GET /sample-projects` | Sample projects that ship with data and a ready pipeline | list[SampleProject] | New registry (core/sample_projects.py) pointing at bundled or downloadable data plus a pipeline template id; estimates are static metadata per sample, device-aware text chosen by GPU availability. |
| `POST /sample-projects/{sample_id}/instantiate` | Create a project from a sample: project, dataset and saved pipeline | SampleProjectCreated (202) | Creates the project (identity store), saves the pipeline definition, and starts a job to fetch/copy the sample data into the datasets store; progress via GET /api/v1/jobs/{job_id}. job_id is null when data is already local. |

**Open questions**

- Sample data licensing/hosting: bundle in the image or download (needs network and the polite HTTP client)?

### Notifications

Per-user notification popover with unread badge, All/Mentions/Alerts filters, mark read and links to the source.

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /notifications` | Caller's notifications, newest first | Page[Notification] | New notification store (run store DB, new Alembic revision): user_id, project_id, kind, severity, title, text, target, read_at, created_at. Written by orchestrator on run finished/failed, sweep finished, export ready, drift warnings (monitoring) and @mentions (comments). Without auth, all notifications belong to a local user. Filtered to projects the caller can open. |
| `GET /notifications/counts` | Unread counts for the badge and filter chips | NotificationCounts | COUNT queries on the store; cheap enough to poll, or pushed on the WebSocket as notification.created. |
| `PATCH /notifications/{notification_id}` | Mark one read or unread | Notification | Only the owner may change it (404 otherwise). |
| `POST /notifications/read-all` | Mark all (optionally one filter) as read | NotificationCounts | Add to auth READ_ONLY_POSTS? No: it writes the caller's own state; map to 'read' action explicitly in auth.action_for so viewers can use it. |

**Open questions**

- Scope: all projects of the user, or only the current project (the popover sits under a project header)? Proposed: all, with project_id on each item.
- Notification preferences (which events notify) are not in the mockup; left out.

### Workspace

Pipeline canvas: saved pipeline with stage palette, node statuses of the latest run, log/problems/metrics panel, and a step inspector (settings, inputs, outputs, reserved resources).

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /pipelines/stages` | Palette items and inspector forms: id, name, color, fields, advancedFields, produces. The response is `{stages, palette}`: `palette` is the left column's groups (Data, Model, Ship) with rows naming a catalog stage, or a planned row (stage null, note 'coming soon'); a stage may carry `inspector` {title, fields[{key, label, as?}]}, the compact settings grid the inspector draws, and `stepFields`, the keys the builder shows on the step (training: its data, model and recipe; its hyperparameters are the recipe's, D22 §4.3). Resources still need the extension below. |
| `POST /pipelines/validate` | Validate button and Problems tab, and the check Run makes before it calls execute (ISS-0538): valid, errors, and `problems` (step_id, step, field, message), every reason `/execute` would refuse the run (project, path and role checks, each step's settings, the graph). Body: the execute `pipeline_json`, a saved pipeline's `{name, document}` as edited on the canvas, or `{pipeline_id}`. |
| `POST /pipelines/execute` | Run: config.pipeline_json; response execution_id, status. Extended with pipeline_id below. |
| `GET /pipelines/executions/{execution_id}/status` | Node badges and header 'Running · step 4 of 8 · 06:12': status, steps[].status/progress/message/summary/started_at, completed_nodes. |
| `POST /pipelines/executions/{execution_id}/{action}` | Pause/stop buttons next to the run status. |
| `PATCH /pipelines/executions/{execution_id}/nodes/{node_id}/settings` | Inspector edits of a pending step of a live run. |
| `GET /pipelines/executions/{execution_id}/logs` | Log tab: node_id filter, tail; live lines via WebSocket /ws/{client_id}. |
| `GET /pipelines/executions/{execution_id}/metrics` | Metrics tab: {node_id: {metric: [[step, value]]}}. |
| `GET /model-graphs` | Model graph node subtitle 'retina-cnn · rev 7': name, revision. |
| `GET /datasets` | Dataset node picker. |

**Extends**

| Endpoint | Change | Backend notes |
|---|---|---|
| `POST /pipelines/execute` | accept pipeline_id (run a saved pipeline) and record it on the run | If pipeline_id is set and config.pipeline_json is empty, load the stored document. Store pipeline_id and a per-project run_number on the execution entry (_execution_entry and run store columns). |
| `GET /pipelines/executions` | filter by pipeline_id; rows gain pipeline_id, run_number and headline_metric | run_store.list filter; latest run for the canvas is ?pipeline_id=...&limit=1. Response key 'executions' unchanged for compatibility. |
| `GET /pipelines/stages` | each stage gains group, group_label, description and the scheduler's default resource reservation | stage_catalog.py builders: add group ('data','model','train','evaluate_ship') with group order in a top-level 'groups' list; resources from scheduler DEFAULT_MEMORY_GB per job type plus CPU/GPU needs from the stage config (device field). |
| `POST /pipelines/validate` | return per-node diagnostics and the resolved input wiring (Inputs tab before a run) | Dry-run artifact_resolver over the graph (INPUT_FIELDS vs upstream NODE_OUTPUTS) without executing; collect ArtifactResolutionError per node as diagnostics instead of a single error string. Existing valid/errors/warnings kept. Settings problems per node are done (`problems`, ISS-0538); the input-wiring dry run is still to do. |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /pipelines/definitions` | Saved pipelines of the current project (X-Project-Id) | list[PipelineDefinitionSummary] | New table in the run store DB (Alembic revision): id, project_id, name, document JSON (nodes with stage type, settings, position; edges), revision, updated_at, updated_by. Replaces the builder's localStorage copy. |
| `POST /pipelines/definitions` | Create a saved pipeline | PipelineDefinition (201) | Validate node types against the stage catalog; reuse _require_graphs_in_project/_require_paths_in_project checks. |
| `GET /pipelines/definitions/{pipeline_id}` | One saved pipeline with its document and latest run id | PipelineDefinition | 404 outside the current project. |
| `PUT /pipelines/definitions/{pipeline_id}` | Save the canvas (optimistic concurrency on revision) | PipelineDefinition | 409 when base_revision is not the stored revision. |
| `DELETE /pipelines/definitions/{pipeline_id}` | Delete a saved pipeline (runs are kept) |  (204) | Runs keep pipeline_id as a dangling reference; GET /projects/{id} delete check should also count definitions. |
| `GET /pipelines/definitions/{pipeline_id}/code` | Code view of the pipeline | PipelineCode | YAML is the definition document serialised; 'python' only once the SDK (modelwright-sdk) can express pipelines, else 400. |

**Open questions**

- Palette shows 'Dataset' (an uploaded dataset as a source node) and 'Augment', which are not stages today. Dataset source as a new stage type, and Augment as a coming-soon option (disabled in the catalog)?
- Code tab: YAML of the document is enough, or must it be runnable Python (SDK)?
- Saved-pipeline path: /pipelines/definitions (proposed) vs d18's /workflows; pick one before both teams start.

### DataPipeline

Node editor for a data pipeline that turns a source into a versioned dataset, with sampled preview (before/after), schema and stats, per-step row counts and a Build Dataset action.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /datasets` | Source picker (id, name, path, kind) and, after a build, the output dataset. |
| `GET /jobs/{job_id}` | Build progress for the 202 job. |

**New (implemented, 2026-12-19)**: served by `api/routes/data_pipelines.py` from `core/features/data_pipelines/` (d11 §5.5).
As built: documents are saved pipelines of kind `data` (`pipeline_definitions.kind`, migration 0015); a preview runs on a
fixed random sample with a 60 s limit and is cached in `data_previews` for 24 h per (revision, step, sample size); a new
revision drops all previews of the old one rather than only those downstream of changed steps (ISS-0156); a step error
comes back as an error diagnostic (200), a bad document as 400 `{message, node_id, field}`; a build is a
`data_pipeline` job (202 `JobAccepted`) and its dataset version records `produced_by`. Pipeline ids start with `dp_`.

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /data-pipelines/steps` | Catalog of data steps (source, transform, split, output) with their form fields | list[DataStepSpec] | New core/features/data_pipelines/ (d11). Same field schema as the stage catalog (_field/_opt helpers) so the inspector reuses the stage form renderer. Unimplemented steps listed disabled. `modalities`: the kinds of rows a step is for (empty = any); the editor refuses a connection of another kind at once and dims palette steps that do not fit the selected step. |
| `GET /data-pipelines` | Data pipelines of the current project | list[DataPipelineSummary] | Stored like saved pipelines (run store DB), project-scoped. |
| `POST /data-pipelines` | Create a data pipeline | DataPipeline (201) | Validate step types and graph (one output step). |
| `GET /data-pipelines/{data_pipeline_id}` | Document plus per-step stats of the last preview or build | DataPipeline | node_stats from the step cache (rows in/out, cached_at). |
| `PUT /data-pipelines/{data_pipeline_id}` | Save the graph (optimistic concurrency) | DataPipeline | 409 on stale base_revision; invalidates cached step outputs downstream of changed steps. |
| `DELETE /data-pipelines/{data_pipeline_id}` | Delete (built datasets are kept) |  (204) |  |
| `GET /data-pipelines/{data_pipeline_id}/yaml` | YAML tab: the document as YAML | PipelineCode | Read-only serialisation. |
| `POST /data-pipelines/code` | Code tab: the document as edited (`DataCodeRequest`: name, document) as a script for its framework | PipelineCode (`python`) | Read-only: computes and stores nothing (read role). Steps the framework does not run are comments. 400 for an unknown framework or one without a Code view. |
| `POST /data-pipelines/{data_pipeline_id}/previews` | Run the graph on a sample and return before/after rows at one step, schema, stats and diagnostics | DataPreview | Runs off the event loop (asyncio.to_thread) on sample_rows rows with a time limit; caches step outputs for node_stats. Image samples are written under var/temp and served by the next endpoint. |
| `GET /data-pipelines/{data_pipeline_id}/previews/{preview_id}/files/{file_name}` | A sample image/file of a preview | binary (image/*) | Serve only files the preview recorded; project check; no path from the request is opened directly. |
| `POST /data-pipelines/{data_pipeline_id}/builds` | Build Dataset: run the full graph and write a new dataset version | JobAccepted (202) | Job through the orchestrator (new job type, handler, progress, pause/stop). Result: dataset id in the datasets store. |

**Open questions**

- Path name: /data-pipelines (screen name) vs d18 '/data-graphs'. Pick one.
- Is the built dataset a new version of an existing dataset (versioning does not exist in the datasets store) or a new dataset each build?
- Steps tab (list view of the same graph) needs no extra API; confirm.

### Templates

Gallery of pipeline templates filtered by modality and search, with a detail panel (steps, inputs needed, cost estimate) and Use Template / Open Preview.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /pipelines/stages` | Step chips and flow rows: stage names and colors for each template step type. |

**Extends**

| Endpoint | Change | Backend notes |
|---|---|---|
| `GET /pipelines/templates` | REPLACE response: template gallery with modality filters (today's hardcoded rag/classification dict is unused by the UI) | Move templates out of PipelineController.get_pipeline_templates into core/pipeline/engine/templates.py as PipelineDocument-based definitions validated against the stage catalog at startup (test). Coming-soon templates listed with disabled=true. Breaking for API clients of the old shape; frontend does not call it today. |
| `GET /pipelines/templates/{template_id}` | REPLACE response: one template with its flow and pipeline document (Open Preview renders the document read-only) | 404 for unknown id. |
| `POST /pipelines/templates/{template_id}/instantiate` | REPLACE behaviour: create a saved pipeline in the current project from the template | Writes a /pipelines/definitions row (Workspace contract). Used by Use Template directly, and by POST /projects with template_id. |

**Open questions**

- Mockup flow uses short stage words (data, prep, train, eval, optimize, deploy); proposed to use real stage ids and let the UI show stage names. OK?
- Several templates (image classifier with ResNet fine-tune, time series, anomaly detector) need stages/models that do not exist yet; ship them disabled until runnable?
- Merge /projects/templates into this gallery (via pipeline_template_id) to avoid two template lists.

### ImportModel

Import a library model (torchvision, timm, Hugging Face, Python file) into Model Studio: analyse it without weights, show editable vs opaque nodes and weight binding, then import in a sandbox.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /model-graphs/{graph_id}` | Header 'retina-resnet18 · rev 7' and the target head (output classes) for 'replaced by a 5-class head'. |
| `GET /jobs/{job_id}` | Import progress (202 job); result.graph_id when done. |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /model-studio/import-sources` | Import sources (tabs) and their inputs | list[ImportSource] | New core/engines/model_studio/importers/ registry; a source is enabled only when its library is installed (timm, torchvision, transformers). |
| `POST /model-studio/imports/analyses` | Analyse a model: build it on the meta device (config only, no weights) and map it to MGIR | ImportAnalysis | Runs in the sandbox worker (no network after config download, d17); time-limited. Hugging Face config download goes through an allow-listed client, not PoliteHttpClient (hub API). trust_remote_code false unless explicitly set; with true it requires the sandbox. Python file source uses multipart (file + JSON fields). |
| `POST /model-studio/imports` | Import: download weights in the sandbox, build the graph, bind weights, replace the head | JobAccepted (202) | New job type through the orchestrator; produces a new model graph (graph store) or a new revision of target_graph_id, plus a weights artifact. Must keep weights_only=True loads (ISS-0003). |

**Open questions**

- Import target: new graph, or replace the open graph (header shows retina-resnet18 rev 7)?
- Python file upload: reuse /datasets upload style (multipart on analyses) or a generic uploads endpoint?
- The sandbox (d17) does not exist yet; with it missing, should trust_remote_code be refused outright?

### Automations

Rules that run pipelines on a trigger (schedule, dataset change, metric, webhook) with conditions and actions, plus run history.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /datasets` | Dataset picker of a dataset-change trigger. |
| `GET /pipelines/executions` | History rows link to runs (execution_id, run_number via the extension). |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /automations/catalog` | Trigger, condition and action types with their form fields | AutomationCatalog | New core/features/automations/ with typed config models per type; catalog built like stage_catalog (fields from the models). Unimplemented types disabled. |
| `GET /automations` | Automations of the current project (sidebar list) | list[AutomationSummary] | Stored in the run store DB, project-scoped. |
| `POST /automations` | Create (+ New and Duplicate) | Automation (201) | Validates each trigger/condition/action config; runs as the project service account (d17). |
| `GET /automations/{automation_id}` | One automation with next scheduled checks | Automation | next_checks computed from the cron (croniter or similar). |
| `PUT /automations/{automation_id}` | Save | Automation | 409 on stale base_revision. |
| `PATCH /automations/{automation_id}` | Enable or pause (toggle) | AutomationSummary | Records who paused it for the status line. |
| `DELETE /automations/{automation_id}` | Delete |  (204) |  |
| `POST /automations/{automation_id}/runs` | Run Now: evaluate conditions and run actions immediately | AutomationRun (202) | New scheduler loop in the coordinator/lifespan evaluates triggers; actions start executions through PipelineOrchestrator, notify through the notifications store, promote through the model registry (Models contract). |
| `GET /automations/{automation_id}/runs` | Run history | Page[AutomationRun] | Append-only table of firings with outcome. |

**Open questions**

- Notify '#ml-team' implies a chat integration (Slack?) that does not exist; in-app notifications only for now?
- Metric trigger and 'roll back if error rate >2%' depend on Monitoring and Rollout contracts; ship those types disabled?
- Dataset change detection needs dataset versions/row counts over time; the datasets store has neither.

### EmptyStates

What Runs, Datasets, Models and Deployments show when the project has nothing in them: a centred empty state (title,
help, a primary and a secondary button, an optional command-line hint) and, below it, a band "Other empty states in
this project" with a dashed card for each other area that is empty too. Built as `components/ProjectEmptyScreen.jsx`
on the shared `components/ui/EmptyState.jsx`.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /pipelines/executions` | Runs is empty when the list is (also counted for the band). |
| `GET /datasets` | Datasets is empty when the list is. |
| `GET /models`, `GET /deployment/deployments` | Models and Deployments are empty when their lists are (planned; their examples are not empty). |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /workspace/empty-states` | Title, help text, buttons and command-line hint per area, and the project's name and state for the toolbar subtitle ('Bird sounds · new project') | ProjectEmptyStates | Static copy per area plus the current project (X-Project-Id): `project_label` 'new project' while the project has no runs. `EmptyStateAction.target` names a screen (pipeline_canvas, templates, dataset_upload, data_sources, model_import, training_recipes, deployments, batch_inference); the frontend maps it to its route (`navigation/objectRoutes.js` `emptyStatePath`). |

**Open questions**

- 'Learn More' on the models card opens Training recipes; should it open a user-guide page once one exists?

## Model Studio

Contract module: `api/planned/studio.py`.

### Studio

Edit a saved model graph on a canvas with a component palette, an inspector per node, live shape labels, a problems panel, dry run, export and a hand-off to the pipeline builder.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /model-studio/components` | categories[{id,label}] for palette groups; components[{id,name,label,category,summary,inputs,outputs,params_schema,ui.color,ui.inline_params}] for palette items and the inspector form (Parameters section); limits; target (JSON Schema of GraphTarget) |
| `GET /model-studio/templates` | starter graphs when creating a new graph |
| `GET /model-graphs` | open-graph picker: id, name, updated_at, revision_count |
| `POST /model-graphs` | create a graph from a template or blank package (201, GraphSummary) |
| `GET /model-graphs/{graph_id}` | header 'retina-cnn · revision 7' (name, revision_count), package (canvas nodes/edges/layout; definitions feed the 'My blocks' palette group; instance count '4 instances' is counted client-side from nodes whose op is a package definition) |
| `PUT /model-graphs/{graph_id}` | save the working copy; new_revision, revision, revision_count drive the 'saved' label and revision number |
| `POST /model-studio/validate` | on every edit (dry_run=false): edges[{index,src,dst,type}] for edge shape labels; nodes[id].params, nodes[id].outputs for the inspector Shapes/Cost; summary.parameters and summary.weights_bytes for '1.84 M parameters · 7.0 MB'; diagnostics + counts for 'Problems 0 errors · 1 warning'; 'Dry run' button sends dry_run=true and reads dry_run.ok/device; target.training_bytes_estimate with summary.batch_example for 'peak training memory 3.1 GB at batch 64'. 'Set example batch…' edits package.symbols.B.example client-side and revalidates |
| `POST /model-studio/codegen` | 'PyTorch' and 'Split' views of the unsaved working copy: files['model.py'], code_map |
| `GET /model-graphs/{graph_id}/export` | 'Export…': zip download (query revision, task, target_column) |
| `GET /pipelines/stages` | 'Use in Pipeline' opens the builder with a model_graph stage; its fields (model_graph, graph_revision, allow_warnings) come from the stage catalog |

**Extends**

| Endpoint | Change | Backend notes |
|---|---|---|
| `POST /model-studio/validate` | EXTEND existing response: per-node input shapes and activation size for the inspector | validator.report(): node_info[node]['inputs'] = {port: describe(env, type)} from a.edges; 'activation_bytes' = sum of env.numel(output types) * 4 at the example symbol values (None when a dim has no example). Shown as 'in [B, 32, 112, 112]' and 'Activations 41 MB at batch 64'. Backward compatible. |

**Open questions**

- '1.84 M parameters · 7.0 MB' uses summary.weights_bytes (fp32). Should it show the size of the selected target precision instead?
- The palette groups in the mockup (Convolution, Dense & sequence, Normalise & activate) differ from the backend categories (mlp, cnn, rnn, attention, ...). The UI must use the backend categories as served; confirm no client-side regrouping.

### CodeView

Show the graph next to the generated model.py, highlight the code of the selected node, allow edits in generated regions and keep non-representable code as a custom-code node.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /model-graphs/{graph_id}` | name, revision_count ('rev 7'), package for the graph pane |
| `GET /model-graphs/{graph_id}/code` | saved revision code: files['model.py'], class_name, content_hash, generator_version, code_map{node:{init_line,forward_line}} to highlight 'Selected: layer3' (query revision) |
| `POST /model-studio/codegen` | same fields for the unsaved working copy |
| `POST /model-studio/validate` | edge shape labels in the graph pane (edges[].type) |
| `GET /model-graphs/{graph_id}/export` | 'Export Project…' |

**Extends**

| Endpoint | Change | Backend notes |
|---|---|---|
| `POST /model-studio/codegen` | EXTEND existing response (and GET /model-graphs/{graph_id}/code): code regions and the PyTorch version | codegen.generate(): emit regions per node (generated, editable) and per custom-code node (custom, verbatim); torch_version = torch.__version__ major.minor of the server that will build the model. |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `POST /model-studio/code-sync` | Parse an edited model.py back into graph changes; unrepresentable regions become custom-code nodes | CodeSyncResult | Implemented with `ast` (`core/engines/model_studio/code_sync.py`, ISS-0178); originally proposed: core/engines/model_studio/parse.py per d12 §6 (libcst, ISS-0035): supported statements become graph ops, the smallest unrepresentable region becomes a custom-code node (d12 §5.3, liveness for ports). Never executes the code; the result is validated with validator.analyze. 409 when base_content_hash is not the current working copy. Custom-code nodes need the sandboxed runner (d17) before dry-run/training. |

**Open questions**

- How does MGIR store custom-code nodes (a core.custom@1 op plus a package-level files map)? This changes the MGIR schema (d09) and the content hash.
- Custom code must not run in the API process (dryrun.py note, d17). Until the sandbox runner exists, should code-sync accept custom regions but mark the graph as not trainable?
- 'In sync' badge: computed client-side by comparing the editor buffer with the last generated files, or by calling code-sync? Proposed: client-side, code-sync only on Apply.

### PackageOverview

Show a multi-submodel package (e.g. GAN generator and discriminator) with each submodel's contract, the dataset it trains on, the contract checks between them and the read-only training program.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /model-graphs/{graph_id}` | name, package.submodels (generator, discriminator) and definitions; 'blocks' row is summarised client-side from the definition's node labels |
| `POST /model-studio/validate` | called with definition=<submodel definition>: inputs/outputs for the 'in'/'out' rows, summary.parameters for 'params' |
| `GET /datasets` | dataset picker for the 'real images' card |
| `GET /datasets/{dataset_id}/details` | dataset card name and files |
| `GET /pipelines/stages` | training stage fields shown read-only (graph_task=gan, learning_rate, batch_size, num_epochs); 'Edit in Training Studio' opens the training stage form |

**Extends**

| Endpoint | Change | Backend notes |
|---|---|---|
| `POST /model-studio/validate` | EXTEND existing request/response: check a training program's contracts across submodels and against a dataset | Generalise gan._check_generator/_check_discriminator into a program check that does not train: per-submodel analyze() + report() summary, and contracts (G output vs D input, data sample vs D input). With dataset_id, read one sample and the row/file count only (not gan._load_real, which loads everything). Training facts come from gan.py constants (BCE non-saturating, Adam betas (0.5, 0.999)) and GanTrainingParams defaults. |

**Open questions**

- The mockup shows 'EMA of generator 0.999'; gan.py has no EMA. Omit until implemented?
- 'faces-64 @ v2': datasets have no versions today (d16 manifests). Show the dataset name only?
- discriminator_steps exists in GanTrainingParams; is it exposed as a training stage field in the catalog, or only a gan.py default?

### ComponentLibrary

Browse components by category (built-in, plugin, custom), and write, test and register a custom component.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /model-studio/components` | categories (left list; counts computed client-side per category); components[{id,name,label,category,summary,inputs,outputs}] for the cards; search filters client-side on label/name/summary |

**Extends**

| Endpoint | Change | Backend notes |
|---|---|---|
| `GET /model-studio/components` | EXTEND existing manifest: source, package and a readable signature per component | Component.manifest(): source = 'built_in' for components.py, 'plugin' for packs registered from an installed plugin (register() records the package name/version), 'custom' for registered project components; signature from port ranks/dtypes (new Component field, written per component like summary). Custom components of the X-Project-Id project are merged into the catalog. **As built (2026-12-20, ISS-0123):** the project's registered custom components are merged into `components` (`source: custom`, `usable_in_graphs: true`; lowered by `custom_lowering.py`) and also returned with their source fields under `custom_components`. Validate, codegen and training resolve them in the request's (or graph's) project. |

**New (implemented, 2026-12-19)**: served by `api/routes/model_studio.py` from `core/engines/model_studio/custom_components.py`
(records in `MODEL_STORAGE_PATH/components/<id>.json` with `project_id`; another project's id is a 404). The source is
parsed, never run, in the API; `forward` must be one `def forward(self, <input ports in order>)`. Shape rule:
`<output> = <expr>` per line (`out` = the only output); the expression is an input port or a list of sizes over the
symbols of the input ports' declared shapes and the parameters. "Run Test" runs one forward pass in a separate,
limited process (d17 §4.4) and answers 403 unless `CUSTOM_CODE_EXECUTION` allows it; default input sizes are B = 2
and 8 for other symbols. Register needs a passing test of the current `source_hash` (409 otherwise) and gives
`custom.<Name>@<version>`; editing the source of a registered component makes it a draft of the next version. Delete
has no "used by a graph" check yet (ISS-0206).

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /model-studio/custom-components` | The project's custom components (drafts and registered) | list[CustomComponent] | New file store under MODEL_STORAGE_PATH/components/<id>/ with project_id (filter by auth.current_project). |
| `POST /model-studio/custom-components` | Create a draft custom component | CustomComponent (201) | Validate name as a class identifier, unique in the project and not colliding with catalog names; category must be a catalog category id; source parsed with ast only (never executed here). |
| `PUT /model-studio/custom-components/{component_id}` | Update a draft (a registered component becomes a new draft version) | CustomComponent | Clears last_test when the source hash changes. |
| `DELETE /model-studio/custom-components/{component_id}` | Delete a draft or unregister a component |  (204) | 409 if a saved graph of the project uses the registered component. |
| `POST /model-studio/custom-components/{component_id}/test` | 'Run Test': build the module in the sandbox, run one forward pass and compare with the declared shape rule | CustomComponentTestResult | User code: run only in the sandboxed runner (d17), with a timeout and no network; never in the API process. Compares output shape with the shape rule evaluated by core/engines/model_studio/expressions.py and counts parameters. |
| `POST /model-studio/custom-components/{component_id}/register` | 'Register': make the draft available in the palette, validator and codegen | CustomComponent | 409 unless last_test.ok for the current source_hash. Registers a Component with source='custom' (codegen copies the source like HELPERS in component_packs.py). Needs the settings-change/write role via auth.action_for under /model-studio. |

**Open questions**

- Plugins (source='plugin') do not exist yet (01-audit: plugin system not met). Ship the field now with only 'built_in' and 'custom'?
- The mockup's category list (SSM, Diffusion, GNN, Loss, Custom) must come from the backend CATEGORIES; should 'Custom' be a category or a source filter?
- Custom components need the d17 sandbox to test and to train; is registration blocked until the sandbox runner ships?
- Mockup shows no __init__ editor; the example needs self.conv. Confirm init_source as a field (or one full class source).

### TensorInspector

Run one batch from a dataset through a graph revision and inspect each node's output and parameter statistics, histogram and attention maps.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /model-graphs/{graph_id}` | name, revision_count ('rev 3'), package for the canvas |
| `GET /model-graphs/{graph_id}/revisions` | revision picker |
| `POST /model-studio/validate` | static edge shapes before a batch has run |
| `GET /datasets` | dataset picker ('fundus-2025-clean') |
| `GET /pipelines/artifacts` | optional checkpoint picker: model artifacts trained from this graph |

**New (implemented, 2026-12-19)**: served by `api/routes/model_studio.py` from `core/engines/model_studio/inspector.py`; the
four routes below, plus `GET /model-graphs/{graph_id}/inspections` (latest first). As built: the batch runs in a thread
started by the API (an asyncio task kept by the controller), not as a pipeline job, so there is no memory reservation
and no stop (ISS-0124); an inspection left unfinished by a restart reads as failed. Records are
`graphs/<id>/inspections/<id>/inspection.json` with the attention weights as `.npy` next to it; the dataset must be an
upload of the same project (table: numeric features standardised, last column dropped; image folder, `split` = a sub
folder); `checkpoint` is a trained graph model folder under the readable roots (its weights and standardisation are
used). Only nodes lowered to a module are recorded (inline ops such as add or reshape have none); edges join recorded
nodes through them. `position` is null (the screen lays the graph out); `note` on attention maps is null; `query=cls`
reads the first token's row, and the CLS token is dropped from the grid when the rest form a square.

| Endpoint | Purpose | Response | Backend notes |

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `POST /model-graphs/{graph_id}/inspections` | 'Run One Batch': run one batch through the graph and record per-node tensor statistics | {"job_id": str} (202) | core/engines/model_studio/inspector.py: build the module with trainer.build_module (generated code only), read one batch with the trainer's tabular/image-folder readers, forward hooks on the module of each node (codegen code_map gives member names), MultiheadAttention called with need_weights for attention maps. Runs off the event loop as a job with a memory reservation; honours stop. Result stored under var/models/graphs/<id>/inspections/<job_id>/. job_id doubles as inspection_id. |
| `GET /model-graphs/{graph_id}/inspections/{inspection_id}` | Status and per-node results of an inspection | Inspection | Reads the stored result; status from the job while running. |
| `GET /model-graphs/{graph_id}/inspections/{inspection_id}/attention` | Attention map of one head for one sample of an attention node | AttentionMap | Reads stored attention weights; pools the patch grid to at most 12x12 for display. 404 if the node has no attention weights. |

**Open questions**

- Datasets have no split concept; is 'val' a sub-folder of an image-folder dataset or a split produced by a pipeline run?
- Inspect with initial weights only, or also a trained checkpoint (checkpoint field)? The mockup does not say.
- The attention caption ('concentrates on the optic disc') is interpretive text; drop it or leave it to the Assistant?
- Should inspections appear in Runs/Active Jobs (as jobs) or stay private to Model Studio?

### CoEditing

Several people edit one graph live with presence, server-validated changes, comments pinned to nodes and a history tab.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /model-graphs/{graph_id}` | initial working copy, name, revision_count ('rev 42') |
| `GET /model-graphs/{graph_id}/revisions` | History tab (with the author extension from GraphDiff) |
| `GET /auth/me` | own user id/name (own cursor colour, 'undo only your own changes') |
| `GET /projects/{project_id}/members` | @mention autocomplete and avatar names |
| `GET /projects/{project_id}/candidates` | 'Share…' dialog: users who can be added |
| `PUT /projects/{project_id}/members/{user_id}` | 'Share…': add a member with a role |
| `POST /model-studio/validate` | inspector shapes/problems (the live channel also pushes validation summaries) |

**New (implemented, 2026-12-19)**: comments are served by `api/routes/model_studio.py` from
`core/engines/model_studio/comments.py` (`comments.json` next to the graph; each thread records its `project_id`; the graph's
project check answers 404 elsewhere). Author and resolver come from the principal (the local user without auth);
mentions match `@name` against the graph's commenters and, with auth on, the project's members; text is 1..4000
characters; a thread must be pinned to a node of the working copy (422 otherwise); `node_label` is the node's current
label. Presence colour slots are per graph, in order of first appearance (a co-editor without comments takes the first
free slot in the room).

**Live room (implemented, 2026-12-19, ISS-0121).** `WS /model-graphs/{graph_id}/live` (`live_router` in
`api/routes/model_studio.py`, rooms in `core/engines/model_studio/live.py`, operations in `live_ops.py`). The token is
the `modelwright.bearer` subprotocol and the project the `project` query parameter, as for `/ws/*`; the caller needs
the role of `action_for("PUT", "/model-graphs/{id}")` (developer) and the graph must be in that project, else the
handshake is closed with 1008. Frames (contracts `LiveOpsFrame`, `LiveServerFrame` in `api/schemas/graph_comments.py`):

- server: `room` first (`LiveRoom` with the new `version`, the working copy as `package`, the `connection_id`), then
  `ops` (an accepted batch with its `version`, author and `changes`, to everyone, the author's copy being the
  acknowledgement), `presence` (participants, each with its `connection_id`), `comment` (`event` added, replied,
  resolved or reopened, and the thread, after a REST write), `rejected` (`stale`, `invalid` or `structure`, to the
  author), `conflict` (to both authors), `pong`, `error`;
- client: `ops` (`base_version`, `client_op_id`, GraphOps), `cursor`, `select` (`node_uid`, `editing`), `ping`, `sync`.

GraphOps: `set_param`, `set_node`, `remove_node`, `add_edge`, `remove_edge`, `set_layout`, `replace_package` (nodes
found by uid, else id; `definition` defaults to the main one). The server applies a batch to its copy, validates the
MGIR schema and refuses a batch that adds a breaking structure error (cycle, missing endpoint, two edges into one
input, duplicate id, unknown component, recursion); unconnected ports only add diagnostics. A batch based on an older
version is rebased (last writer wins per node field, both authors get a `conflict` frame); a stale `replace_package`
or a base older than the room's log (`live_log_size`; the limits are in `ModelStudioConfig`) is refused and the
client resyncs. The working copy is written per batch and saved as a
revision after `live_save_seconds` of quiet and when the room empties. A PUT while the room is open reaches it as a
`replace_package` batch. In `shared_memory` mode the processes share rooms over the Redis channel
`model-studio:live`; a Lua script increments the graph's version and publishes in one step, so every process
applies batches in the same order. `GET /live` returns this process's room as seen by the caller (participants,
cursors, others' `recent_changes`), or the caller alone when nobody has the graph open. Known limits: ISS-0203.

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /model-graphs/{graph_id}/live` | WebSocket: live editing room (ops, presence, server validation, conflicts, saves) | LiveServerFrame (frames) (101) | Implemented (see above). Planned as: core/engines/model_studio/live.py room per graph: the server is the authority, applies GraphOps to the working copy in order, runs validator.analyze, rejects ops that break structure (not ones that only add diagnostics), last write wins per (node uid, param) and both authors get a conflict frame. Saves via ModelGraphStore.save (debounced) so revisions keep working. local mode: in-process hub; shared_memory: Redis pub/sub channel per graph. Auth: token in the first frame or query (WebSockets carry no headers from browsers) plus project check like _graph_in_project. |
| `GET /model-graphs/{graph_id}/comments` | Comment threads on a graph | list[GraphComment] | New comments.json per graph in ModelGraphStore (Postgres later, ISS-0004). Small list per graph. |
| `POST /model-graphs/{graph_id}/comments` | Start a thread pinned to a node uid | GraphComment (201) | Author from the principal; mentions parsed from @name against project members; broadcast a comment frame to the live room. |
| `POST /model-graphs/{graph_id}/comments/{comment_id}/replies` | Reply to a thread | GraphCommentReply (201) | Same as above. |
| `PATCH /model-graphs/{graph_id}/comments/{comment_id}` | Resolve or reopen a thread | GraphComment | Records resolved_by/resolved_at. |

**Open questions**

- d10 plans Yjs (CRDT) for co-editing. This contract uses server-ordered JSON GraphOps (simpler, server validates each batch). Built with JSON ops (ISS-0121); Yjs stays open if offline editing is wanted.
- Node uids: MGIR Node.uid exists but templates set uid = id. Must every node get a stable uid on creation for comments to follow moves/renames?
- Mentions: should a mention create a notification (Notifications screen, other group)?
- Without auth (local mode) there is no user identity; show a single anonymous user and hide presence?

### Validation

Show graph problems grouped by severity with the reason, one-click fixes and 'Fix All Safe', and mark failing nodes and edges on the canvas.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `POST /model-studio/validate` | valid and counts.errors ('2 errors block training'); diagnostics[{code,message,severity,node,port,param,edge,fixes[{label,op}]}] for the grouped list, node badges and 'Show node'; edges[].type and diagnostic.edge for the red edge label; target (GraphTarget request) drives memory warnings like W-MEM-101; fixes are applied client-side by mgirOps.js then revalidated |

**Extends**

| Endpoint | Change | Backend notes |
|---|---|---|
| `POST /model-studio/validate` | EXTEND existing response: explanation, expected type, info count, safe flag and new fix op types | Diagnostic gains 'detail' (the 'why' line) and 'expected'/'actual' type text for edge labels; Fix gains 'safe' (true when applying it cannot change other nodes' semantics, e.g. set_param matching an incoming dim; false for insert_before, set_target). New fix op types: connect {src, dst} (missing input, e.g. 'Connect Dropout output' when exactly one unconnected candidate output exists), set_target {field, value} ('Use bf16'), set_symbol_example {symbol, value} ('Use batch 32'). mgirOps.js must implement the new op types; the backend never applies fixes. |

**Open questions**

- 'Fix All Safe' applies fixes client-side one at a time with revalidation between them (fixes can interact). Acceptable, or should the server return a combined patch?
- Info diagnostics like 'Dynamic dim T checked at runtime' need a new I- code in the validator; confirm the wording source is the backend.
- 'Use bf16' changes the run target, which is not part of the MGIR package; where is the target stored per graph (layout, package extra field, or the training stage)?

### GraphDiff

Compare two revisions of a graph (merged or side by side), list changed settings and size deltas, show runs trained on each revision, and restore an older revision.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /model-graphs/{graph_id}/revisions` | revision pickers: hash, created_at, parent (author and number added below) |
| `GET /model-graphs/{graph_id}/revisions/{revision}` | packages of both revisions for the side-by-side canvases (layout included) |
| `PUT /model-graphs/{graph_id}` | 'Restore rev 38…': PUT the old revision's package as the working copy (the store creates a new revision entry) |
| `GET /pipelines/lineage` | uri=graph:<id> for 'Compare Runs Trained on These' fallback (lineage nodes, no metrics) |

**Extends**

| Endpoint | Change | Backend notes |
|---|---|---|
| `GET /model-graphs/{graph_id}/revisions` | EXTEND existing response: revision number and author (implemented) | ModelGraphStore.save records author (principal user id/name; the local user without auth) in meta.revisions; number = 1-based position in history (existing entries numbered on read). Revisions saved before this have no author. |

**New (implemented)**: served by `api/routes/model_studio.py`; diff in `core/engines/model_studio/diff.py`, runs in
`core/engines/model_studio/graph_runs.py` over `RunStore.runs_with_step`. As built: `head` defaults to `working`, which is the
latest revision (the store's working copy always equals it; only the layout may differ and the layout is not diffed);
`DiffNode.position` is null (the screen lays the merged graph out itself); size estimates are null when the two
revisions use different example batches. Runs come from training steps whose settings name the graph (`graph_artifact`,
or `model_graph` + `graph_revision`, which the training handler now records); metrics are the last value of each metric
the training step reported; `name` is `Run #<run number>`; `recipe_hash` leaves out the graph and output fields.

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /model-graphs/{graph_id}/diff` | Structural diff between two revisions (nodes by uid, settings, edges, size deltas) | GraphDiff | New core/engines/model_studio/diff.py: match nodes by uid per definition (d09 §5.3), compare params and incoming edges; analyze()+report() both sides for parameters, training_bytes_estimate (scaled to the same batch example) and node counts. Pure function, run with asyncio.to_thread. |
| `GET /model-graphs/{graph_id}/diff?other_graph=<id>` | From this graph (`base`, its latest revision by default) to another graph of the project (`head`, a revision of that graph, its latest by default) | GraphDiff | Same function on two packages. `base.graph` and `head.graph` name the graphs. Nodes match by uid, so a graph created from a copy of the other's package lines up; graphs built apart show as added and removed nodes. 404 for a graph of another project. The screen opens it with `?view=diff&other=<id>`. |
| `GET /model-graphs/{graph_id}/runs` | Pipeline runs that trained a revision of this graph, with headline metrics | list[GraphRun] | From run_store: steps of type model_graph whose settings.model_graph = graph_id (results.revision gives the pinned hash) and the training/evaluation steps downstream of them; metrics from the evaluation step; dataset and recipe hash from resolved inputs and training settings. Project filtered. |

**Open questions**

- The mockup labels the metric 'val acc'; the graph evaluate step reports accuracy on its eval input. Which metric key is the headline (from the evaluation stage catalog)?
- 'Same dataset version and recipe' is computed client-side by comparing dataset and recipe_hash of the two runs. OK?
- Run numbers ('Run #9') do not exist; executions have UUIDs and names. Use the execution name?
- 'Compare Runs Trained on These' navigates to the CompareRuns screen (other group) with the two execution ids.

### Experiments

Train several model graphs with the same data, settings and seeds, and say whether one is really better. Doc Explainer
calls these routes over HTTP to compare a paper's model with a reader's variant of it, so their paths and fields only
grow.

**Status (2026-12-26): implemented** (branch `feat/experiments`): `api/routes/experiments.py`, contracts in
`api/schemas/experiments.py` and `api/schemas/studio_capabilities.py`; `core/features/experiments/` (`plan` checks a
request, pins the graph revisions and counts parameters and operations; `runner` starts and watches the runs through the
sweeps' launcher; `stats`; `views`; `store`: tables `experiments` and `experiment_runs`, Alembic 0036).

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /model-studio/capabilities` | What this server can train | StudioCapabilities | Programs and tasks from their registries, a hash of the component catalog, `check_graph_execution` for custom code, devices from torch (`controllers/studio_capabilities.py`). Not `GET /auth/capabilities`, which is what the caller may do. |
| `POST /experiments` | Start one run per arm and seed | ExperimentAccepted (201) | An arm is a graph revision with optional setting overrides; it may not change the split, the target or the task. `max_steps` is 0 unless given. Runs start seed by seed, `parallel_runs` (1) at a time. |
| `POST /experiments/estimate` | How long the same request would take | ExperimentEstimate | Times a few training steps of each arm on this server (`model_studio/compute.py`); nothing is started. Not for custom components, scikit-learn graphs or very large models: null. |
| `GET /experiments/{experiment_id}` | Runs, each arm's mean, deviation and 95 % interval, and the paired difference to the baseline | Experiment | Paired t-test over the seeds; with fewer than 5 a percentile bootstrap interval and an exact sign-flip p-value. Parameters, estimated compute and time stand beside the metric, so a gain from a bigger model is visible. |
| `POST /experiments/{experiment_id}/{action}` | Pause, resume or stop the whole experiment (action: pause\|resume\|stop) | Experiment | Finished runs are kept. |
| `GET /experiments` | Experiments of the project, newest first | Page[ExperimentSummary] | `limit`, `cursor`. |

Choices the request leaves open, settled here:

- The baseline is the arm named in `baseline`, or the first arm.
- `significant` means that the 95 % interval of the difference leaves out 0 and p < 0.05 (for the t-test these are the same
  thing). It is null with one shared seed and never true with fewer than 5: two seeds agree in sign half the time by
  chance, and a bootstrap interval alone would call that a difference.
- `training_flops` counts matrix products, convolutions and attention of the forward pass, times 3 for training.
- An experiment holds at most 10 arms and 20 seeds; labels and seeds are distinct.

The Compare screen lists the project's experiments and opens one at `/compare?experiment=<id>`: each model's mean and
interval, its difference to the baseline ("Not significant" when the interval holds 0, "Needs more seeds" under 5 seeds),
size, compute and time, and pause, resume and stop. `POST /comparisons` saves an experiment with `experiment_id` in place
of `run_ids`.

### Assistant

On the Pipeline Canvas, a chat assistant drafts pipeline steps from a goal and explains and proposes fixes for problems; nothing changes until the user applies a proposal.

**Status (2026-12-20): implemented** (branch `feat/assistant`). The four routes below are real (`api/routes/assistant.py`,
contract moved to `api/schemas/assistant.py`; `api/planned/studio.py` is now an empty router). Backend: the plugin `plugins/modelwright-assistant` over
`core/features/assistant/` (`store`: tables `assistant_conversations` and `assistant_messages`, Alembic 0020, per
project; `platform`: the read-only view of runs, datasets, model graphs and validation, implemented in
`controllers/assistant_platform.py`; `tools`: the tool definitions and their execution; `llm`: the Anthropic Python SDK
client (imported lazily), system prompt and manual tool-use loop; `service`). Answers to the open questions:

- Provider: Claude through the Anthropic API (`ANTHROPIC_API_KEY`, `ASSISTANT_MODEL` default `claude-opus-5-5`,
  `ASSISTANT_TIMEOUT_SECONDS`; the key is a `SecretStr`, shown on the Settings screen only as set or not set, and never
  logged). Adaptive thinking, effort `medium`, server-side refusal fallbacks on (`fallbacks: "default"`). Without a key,
  `POST .../messages` answers **503** "The assistant is not configured" and stores nothing; a Claude API failure or a
  timeout answers **502** and stores nothing.
- Local model: `ASSISTANT_PROVIDER=openai` sends the same system prompt and tools to an OpenAI-compatible server
  (`ASSISTANT_BASE_URL`, e.g. vLLM; `ASSISTANT_MODEL` is the name it serves; `ASSISTANT_API_KEY` only if it needs one) over
  `POST {base}/chat/completions` (httpx, no extra package; `llm.OpenAICompatClient`, `llm.reply_openai`). No thinking,
  effort, cache or fallback options are sent; `<think>` blocks are removed from the answer. Not configured means no base
  URL (503 names `ASSISTANT_BASE_URL`); an unreachable server, a rejected key, an unknown model, a server without tool
  calling, a timeout answer **502** with a readable message and store nothing.
- Model Studio gets the assistant too (context kind `model_graph`): the Assistant view in Studio's More… menu is the real
  panel (no `ComingSoon`); its proposals are shown and can be discarded, applying stays on the Pipeline Canvas.
- Every screen (2026-12-29): a floating button in the app shell opens a chat with the context kind `page`
  (`page: {path, title}` of the open screen, plus the canvas or graph it shows). One conversation per project and browser
  tab, kept in `sessionStorage`. Sign-in answers and tokens in the address are not sent. Drafts open on the Pipeline Canvas
  with the same conversation. The canvas and Model Studio register their own pane (`usePageAssistant`), which the button
  opens instead. Code: `frontend/src/components/assistant/`.
- Replies are Markdown (`components/assistant/Markdown.jsx`, all three chats). They are not trusted: HTML is shown as
  text, images are only named, and only app paths, http(s) and mailto become links.
- No streaming: one 201 response per message, as the contract says (ISS-0216).
- Tools (all read-only, scoped to the caller's project): `list_stages`, `describe_stage`, `list_runs`, `explain_run`,
  `list_datasets`, `describe_dataset`, `validate_canvas`, `describe_model_graph`, `describe_screen` (how to use a screen, from the product tour's texts; the list of screens is in the system prompt); and two that only shape the reply:
  `propose_steps` (each step is checked against the stage catalog: out-of-range or unknown option values
  are `error` problems, unknown config keys are dropped with a `warning`; a draft with an unknown stage goes back to
  the model with the valid ids) and `suggest_followups`. Evidence
  (`based_on`) records stage catalog, dataset and validation lookups.
- Confirmation: the assistant never writes, runs or deploys. Proposals are data; the builder applies accepted steps
  client-side and records the decision with `PATCH .../proposals/{id}`; later replies see the decisions in their history.
- Auth: the routes are `write` (they store messages), so viewers can read conversations but not chat. Starting a
  conversation and deciding a proposal are audited (`assistant_conversation_started`, `assistant_proposal_decided`).
- Tested with a fake Anthropic client only (`tests/assistant/test_assistant.py`); no live call to the Claude API was made
  while building it.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /pipelines/stages` | render draft steps (stage labels, field labels) and check proposal configs against the catalog client-side |
| `POST /pipelines/validate` | 'Validate' button on the canvas after applying drafts |
| `POST /pipelines/execute` | 'Run' button |
| `GET /datasets` | datasets the user can attach as context |
| `GET /datasets/{dataset_id}/details` | 'Show Files' opens the dataset with the files listed in the evidence |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `POST /assistant/conversations` | Start a conversation bound to a pipeline draft or a model graph | AssistantConversation (201) | New core/assistant/: store conversations per project (file or run store DB). No LLM integration exists today; provider is an open question. |
| `GET /assistant/conversations/{conversation_id}` | A conversation with its messages and proposals | AssistantConversation | Project filtered (404 for another project's conversation). |
| `POST /assistant/conversations/{conversation_id}/messages` | Send a user message with the current canvas state; returns the assistant reply | AssistantMessage (201) | The model gets tools that wrap existing code: stage catalog, dataset details/statistics (class counts, channel/greyscale counts), pipelines validate. Every proposed step config is validated against the stage config models before returning; proposals are data only, the server never applies or runs them. Runs off the event loop with a timeout. |
| `PATCH /assistant/conversations/{conversation_id}/proposals/{proposal_id}` | Record that a proposal (or some of its steps) was applied or discarded | AssistantProposal | Status and `applied_step_ids` (the steps accepted one by one); the builder applies the steps client-side. Lets later replies know what is in the pipeline. Draft steps carry a one-line `summary` and a `role` (source, transform, split, output) for the canvas card. The conversation route's example is the design's conversation (`ASSISTANT_CONVERSATION_EXAMPLE`); the builder opens it at `/dashboard?tab=builder&assistant=<id>` (`new` starts one). |

**Open questions**

- Which LLM serves the assistant (an external API, or a model deployed by the platform)? No provider exists in the backend; this decides config, secrets and cost.
- The mockup belongs to the Pipeline Canvas (sidebar 'canvas'), not Model Studio; should the Model Studio graph also get the assistant (context kind model_graph)?
- Streaming replies (SSE or WebSocket) vs one 201 response: replies may take several seconds.
- The draft uses stages that do not exist for images ('Remove bad files', 'Resize + augment', ResNet-18 fine-tuning: preprocessing is text-only per 01-audit). The assistant can only propose stages and options the catalog serves.
- Per-step problems on the canvas: done for settings (ISS-0538): POST /pipelines/validate returns `problems` by step and field, and the canvas marks those steps.

## Data and training

Contract module: `api/planned/data_train.py`.

### Datasets

Overview of one dataset version: size, class balance, splits, quality checks, image sizes and how many runs used it.

**Implemented (2026-12-19):** `GET /datasets/{id}`, `/statistics`, `/quality`, `/quality/{check_id}/items` and `/versions` are real (`api/routes/datasets.py`, `core/engines/datasets/explorer.py`). Versions are the uploads of the same file name in a project; limits in ISS-0095.

**Implemented (2026-12-20):** `GET /datasets/{id}/profile?version=` and `PUT /datasets/{id}/target?version=` (`core/engines/datasets/profile.py`). The profile is `DatasetProfile` (`api/schemas/datasets.py`): `table` for tables and time series (columns with type, gaps, numeric and category summaries; duplicate and constant columns; correlations; for a time series its range, step, gaps and per-series trend, seasonality, ADF stationarity and anomalies; with a target its class balance or distribution, a baseline score, feature importance and leakage suspects) or `text` for text data (field, lengths, token estimate, exact and near-duplicates, scripts and language guess, vocabulary). The target is `{column, task: auto|classification|regression}`, kept in the version's `meta.json`; `/statistics` then returns the target's classes (or its histogram) and `/quality` adds the profile checks (missing values, constant columns, correlated columns, outliers, time gaps, duplicate and unsorted timestamps, target leakage; duplicate texts, near-duplicates and over-long text records). Images keep their own statistics and answer the profile route with 404. Setting a target needs the `write` action. Limits: ISS-0095, ISS-0357.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /datasets` | Dataset list for the picker: id, name, path, kind, size_bytes, files, created_at (epoch float today), project_id. Header line '8.2 GB · uploaded Dec 12' comes from size_bytes and created_at. |
| `GET /datasets/{dataset_id}/details` | Preview tab: files[] {path, size_bytes}, files_truncated, preview (first records of a text/table file) from artifact_files.describe. |
| `DELETE /datasets/{dataset_id}` | Delete action (unchanged). |
| `GET /pipelines/lineage` | ?uri=<Dataset.path>&direction=down: count distinct edges[].execution_id for 'used by N runs'; nodes empty upstream means 'produced by nothing (uploaded)'. |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /datasets/{dataset_id}` | One dataset with its version and item/class counts (extends the existing Dataset model; the list endpoint returns the same extended model) | DatasetSummary | Extend api/routes/datasets.py Dataset with the new optional fields; counts are computed once at upload (DatasetWriter.finish) and stored in the dataset meta.json; created_at stays for compatibility, add created_at_iso? see open question. |
| `GET /datasets/{dataset_id}/statistics` | Class balance, splits, image-size and brightness summaries of one version | DatasetStatistics | New core/engines/datasets/statistics.py run with asyncio.to_thread and cached per version under the dataset folder; returns state='computing' (and starts the computation) when not cached yet. Image folders: read labels from root/<class>/ as model_studio/trainer.py does; sizes via PIL header reads only. |
| `GET /datasets/{dataset_id}/quality` | Quality checks of one version (leakage, unknown labels, near-duplicates, unreadable files, label noise, missing labels) | list[DatasetQualityCheck] | New core/engines/datasets/quality.py; perceptual hash needs a new dependency (imagehash) or a small dHash in numpy; label-noise estimate (confident learning) only when a trained model exists, else check omitted. Computed in the background like statistics; each check carries its own state. |
| `GET /datasets/{dataset_id}/quality/{check_id}/items` | The samples behind a check ('Review' near-duplicates, 'Show' unreadable files) | Page[DatasetSampleRef] | Reads the item list stored by the quality computation. |
| `GET /datasets/{dataset_id}/versions` | Versions of a dataset, newest first (version picker 'v3 (current)') | list[DatasetVersion] | Dataset versioning is missing (01-audit Module G). New core/engines/datasets/versions.py: immutable version folders or a manifest of file hashes per version; uploads create v1. |

**Open questions**

- Dataset.created_at is an epoch float today; brief wants ISO 8601. Add created_at as ISO in a new field, or change it (breaking for the current Datasets page)?
- Splits: today splits are made inside training (validation_split). Should the dataset carry stored splits (from a Split step) or should the screen show the split a training step would make?
- 'Use in Pipeline' needs a stable reference to a version (e.g. 'dataset:ds_8f21@v3') that artifact_resolver accepts; today stages take a literal path.

### DatasetExplorer

Deep view of a dataset version: samples, statistics with histograms, quality checks, version history with diffs.

**Implemented (2026-12-19):** `GET /datasets/{id}/samples`, `/samples/{sample_id}/content` (with `thumb`) and `/versions/{version}/diff` are real (`core/engines/datasets/explorer.py`); limits in ISS-0095.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /datasets/{dataset_id}/details` | Fallback for non-image data in the Samples tab: preview records. |
| `GET /pipelines/lineage` | ?uri=<Dataset.path>&direction=up: the run that built it, when produced_by is not stored. |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /datasets/{dataset_id}/samples` | Samples tab: paged items of a version, filterable by label | Page[DatasetSampleRef] | Walks the version manifest; for tables returns rows with sample_id = row index and no content_url. |
| `GET /datasets/{dataset_id}/samples/{sample_id}/content` | Bytes of one sample (image), with an optional thumbnail size | bytes (image/*) | FileResponse after checking the resolved path lies inside the dataset folder (same rule as _local_artifact). Thumbnails cached under var/temp. |
| `GET /datasets/{dataset_id}/episodes` | Samples tab of a dataset of episodes or demonstrations: paged list with length, return, ending and instruction | DatasetEpisodes | `core/engines/datasets/episode_sets.py`; 404 for other kinds |
| `GET /datasets/{dataset_id}/episodes/{episode}` | One episode to replay: action, reward, observation and frame URL of each step (at most 2000) | DatasetEpisode | as above |
| `GET /datasets/{dataset_id}/episodes/{episode}/frames/{step}` | The picture of a step; several cameras side by side | bytes (image/png) | as above; read row by row from the `.npz` |
| `GET /datasets/{dataset_id}/versions/{version}/diff` | Rows added/removed and schema changes against another version ('+1,204 rows −36 rows schema: + camera') | DatasetVersionDiff | Compare the two manifests (file hashes or row keys) and column sets. |

**Open questions**

- Mockup names the dataset 'fundus-2025-clean' and says 'built by fundus-prep v3': saved data pipelines are owned by the DataPipeline screen's contract; DatasetProducer.pipeline_id assumes that resource exists.

### DataSources

Browse public hubs and connected storage, search Hugging Face datasets with license and fit notes, and import one as a new dataset version.

**Implemented (2026-12-19):** every route below is real (`api/routes/data_sources.py`, `core/features/data_sources/`, schemas in `api/schemas/data_sources.py`; d11 §4.3.1). The Hugging Face Hub is proxied through `PoliteHttpClient`; an import is a background job (follow it at `GET /jobs/{job_id}`) that stores the dataset viewer's Parquet files as a dataset version and is recorded in `dataset_imports`. Connections are read and checked live; there is no route to add one. Limits: ISS-0148 to ISS-0153.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /data-collection/sources` | Not enough: lists scrapers (name, kind, label, description) for text collection only. Kept for the pipeline builder; this screen uses /data-sources. |
| `GET /jobs/{job_id}` | Progress of an import job (status, progress, error). |
| `GET /datasets` | After import, the new or updated dataset appears here. |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /data-sources/providers` | Public hubs and storage kinds with their availability (Hugging Face on, Kaggle coming soon, Zenodo plugin, S3, local folder, GCS coming soon) | list[DataSourceProvider] | New core/features/data_sources/catalog.py; Hugging Face available (reuse HuggingFaceScraper.HUB and PoliteHttpClient); planned providers listed like PLANNED_TARGETS in deployment. |
| `GET /data-sources/connections` | Storage connections of the current project (s3://retina-raw read only, ~/data/fundus local) | list[StorageConnection] | Local folders come from INPUT_PATH_ROOTS; S3 from ARTIFACT_STORE/S3_* settings or a new per-project connection store. Never return credentials. |
| `GET /data-sources/connections/{id}/objects` | One page of the folders and files of a storage connection at `path` (relative to its root; `cursor`, `limit`). Needs the write role: it reads through the connection's stored credentials. | StorageListing | `core/features/data_sources/storage_browser.py`: `S3Source` (delimiter listing, pages by continuation token), `GcsSource` (delimited `list_blobs`, pages by `next_page_token`), `AzureSource` (`walk_blobs` by page, continuation token), `HfBucketSource` and `LocalSource` (kept inside its root, symlinks out are not followed); `clean_path` refuses `..`, empty parts and backslashes. Provider errors answer 502 with the provider's message; a server without the GCS or Azure SDK answers 501. Each `StorageConnection` says whether it is `browsable`. |
| `POST /data-sources/connections/{id}/imports` | Copy picked files and folders of a connection into a new dataset, or the next version of `dataset_id` | JobAccepted (202) | The `dataset_import` job with `connection_id` and `paths` on its config (`importer.import_from_storage`): lists the selection, refuses it over the file-count (20,000) or dataset size cap before any download, streams each file to staging with the cap re-checked per chunk, then `DatasetStore.create`; stop removes staging. A single file becomes a one-file dataset. |
| `GET /data-sources/{provider_id}/filters` | Suggested filter chips (task, domain, license) for a search, marked suggested from the project's task | list[HubFilter] | Hub tag lists (task_categories, licenses) via the Hub API; suggested from the project template's task. |
| `GET /data-sources/{provider_id}/search` | Search results with downloads, size, license and a fit assessment | HubSearchPage | Hugging Face /api/datasets?search=&sort=&filter= through PoliteHttpClient (timeouts, rate limits). assessment compares the dataset's label set with the project's classes and flags non-commercial / research-only licences and synthetic data tags; imported is matched against existing dataset sources. |
| `GET /data-sources/{provider_id}/details` | Configs, splits, columns and file size of one result, for the Import… dialog | HubItemDetails | Reuse HuggingFaceScraper._config_and_split logic (datasets-server /splits) plus /info for features. |
| `POST /data-sources/{provider_id}/imports` | Import a hub item as a new dataset, or as a new version of an existing one | JobAccepted (202) | New import job type run on the orchestrator worker pool with progress and stop; image datasets via huggingface_hub snapshot download (already a transformers dependency), trust_remote_code always False; size cap from DatasetConfig; result registered through the dataset store as a version. |

**Open questions**

- Should connections be configurable per project from this screen (new POST /data-sources/connections) or stay environment-configured (INPUT_PATH_ROOTS, S3_*)? The mockup shows no add button.
- The 'Models' result type is shown on the hub; importing models belongs to ImportModel's contract. Here search returns models but import is datasets only?

### Labeling

Label images of an unlabelled dataset in an uncertainty-ordered queue, with model suggestions, labeler agreement, export and saving as a dataset version.

**Implemented (2026-12-19):** every route below is real (`api/routes/labeling.py`, `plugins/modelwright-labeling` over the store in `core/features/labeling/`, schemas in `api/schemas/labeling.py`; d11 §8.1), plus `GET /labeling-tasks/{task_id}/items/{item_id}/content` (`?thumb=`), which serves the item's image or a table row as JSON (`LabelingItem.content_url`, `LabelingQueueItem.thumbnail_url`). Items come from an image folder or a CSV/Parquet table; `LabelingItem.width` and `height` are null for table rows. Agreement is Cohen's kappa (mean over labeler pairs). Suggestions are null unless the task names a loadable Model Studio classifier. Saving a version is a background job. Limits: ISS-0145 to ISS-0147, ISS-0151, ISS-0154.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /auth/users` | Names for labeler user ids when auth is on (display only). |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /labeling-tasks` | Labeling tasks of the current project | list[LabelingTask] | New core/features/labeling/ store (SQLAlchemy tables next to the run store, project_id on every row). |
| `POST /labeling-tasks` | Create a task on a dataset version with a label schema | LabelingTask (201) | Creation form is not in the mockup; minimal fields only. |
| `GET /labeling-tasks/{task_id}` | Header, class keys, progress, labelers, agreement and disagreement count | LabelingTask | Cohen's kappa computed over items labelled by two labelers (sklearn is available via other deps? else a small numpy implementation). |
| `GET /labeling-tasks/{task_id}/queue` | Next items in queue order around the current one (thumbnail strip, '1,241 of 2,000') | Page[LabelingQueueItem] | Order by model confidence ascending when queue_order='uncertainty'; scores from a batch inference run (core/features/inference) over the dataset, stored per item. |
| `GET /labeling-tasks/{task_id}/items/{item_id}` | One item with metadata, model suggestion and existing annotations | LabelingItem | Image bytes via DatasetSampleRef.content_url (datasets samples content endpoint). |
| `POST /labeling-tasks/{task_id}/items/{item_id}/annotations` | Submit the current user's label and boxes for an item | Annotation (201) | One annotation per user per item; a resubmit replaces it. Label must be one of the task classes (422 otherwise). |
| `DELETE /labeling-tasks/{task_id}/annotations/{annotation_id}` | Undo (⌘Z) the user's last annotation |  (204) | Only the author may delete. |
| `POST /labeling-tasks/{task_id}/items/{item_id}/skip` | Skip an item for the current user |  (204) | Skipped items move to the end of this user's queue. |
| `GET /labeling-tasks/{task_id}/disagreements` | Items where labelers disagree ('Disagreements to review 17') | Page[LabelingDisagreement] | Query over annotations grouped by item. |
| `GET /labeling-tasks/{task_id}/export` | Download annotations in an external format ('Export to Label Studio…') | file (application/json or text/csv) | Label Studio JSON task format; no network call to Label Studio. |
| `POST /labeling-tasks/{task_id}/dataset-versions` | Save the labelled items as a new version of the source dataset | JobAccepted (202) | Writes labels into the version (image folder by class, or labels.csv) through core/engines/datasets/versions.py. |

**Open questions**

- Disagreement policy when saving a version: exclude, majority, or require review first?
- Who can label: any project member with the editor role, or a separate labeler role in auth.action_for?

### TrainingRecipe

Edit a saved training recipe (form or YAML) bound to a model graph revision and dataset version, see a resource/time estimate and run it.

**Implemented (2026-12-19):** `GET/POST /recipes`, `GET/PUT /recipes/{id}`, `GET /recipes/{id}/form` and `POST /recipes/{id}/run` are real (`api/routes/recipes.py`, `controllers/recipe_controller.py`, `core/features/training/recipes.py`: a file-backed store with revisions; the form comes from the training stage catalog; Run starts a train (+ evaluate) pipeline through the orchestrator). `POST /recipes/{id}/estimate` is real since 2026-12-19 as a formula estimate (`core/features/training/estimate.py`, d13 §14.3): time, throughput and cost are null and a language model's steps are null (ISS-0138). It is a read under `auth.action_for`.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /pipelines/stages` | Training stage fields + advancedFields drive every form control, option label, default, min/max and 'coming soon' flag (optimizer, scheduler, warmup, batch_size, gradient_accumulation_steps, num_epochs, mixed_precision, grad_clip, early_stopping_patience, checkpoint_steps, save_total_limit, seed). New controls (label smoothing, keep-best metric, deterministic, loss, distributed strategy, resume on failure) are added there, not in the frontend. |
| `GET /model-graphs/{graph_id}` | Model name and revision in the header ('retina-resnet18 rev 7'). |
| `GET /datasets/{dataset_id}` | Dataset name/version in the header (new, see Datasets). |
| `GET /system/resources` | Not sufficient for 'Fits on' (local machine only); kept for the local GPU count. |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /recipes` | Saved recipes of the current project | list[RecipeSummary] | New core/recipes/store.py (rows with project_id, revision history like core/engines/model_studio graph store). |
| `POST /recipes` | Create a recipe | Recipe (201) | settings validated with TrainingConfig (core/engines/ml/training/config.py) — the single source of defaults and limits. |
| `GET /recipes/{recipe_id}` | Recipe with settings, YAML text, bindings and edits since last run; `?revision=N` returns it as it was at revision N (`current_revision` and `revisions` name the newest and the ones kept; `GET .../form?revision=N` likewise), which the editor shows read only with Restore (ISS-0509) | Recipe | yaml rendered by the backend (pyyaml) from settings so the YAML tab never re-implements serialisation. |
| `PUT /recipes/{recipe_id}` | Save (from the form: settings; from the YAML tab: yaml). Creates a new revision | Recipe | Exactly one of settings / yaml; 422 with field paths on validation errors (pydantic errors mapped to the catalog field keys). |
| `POST /recipes/{recipe_id}/estimate` | Estimate from a dry-run batch: peak memory breakdown, time, throughput, cost, parameters, LR schedule curve, which compute targets fit | RecipeEstimate | Graph models: model_studio validator P6 (training_bytes_estimate) + P7 meta-device dry run; LMs: core/pipeline/engine/resource_estimate.py. Time/throughput from a timed batch on the local device when available, else 'basis' says it is a rough figure. Targets come from the compute registry (Compute screen contract). Cost only when a rate is configured; otherwise null. Runs in a thread with a timeout (~30 s). |
| `POST /recipes/{recipe_id}/run` | Run ▸: start a training pipeline from the recipe's current revision | ExecutionAccepted (202) | Build a pipeline (dataset → training [→ evaluation]) and submit through the orchestrator as POST /pipelines/execute does; record recipe_id/revision on the run for lineage and 'edits since last run'. |

**Open questions**

- Several controls do not exist in TrainingConfig yet: label_smoothing, keep-best-by-metric, checkpoint every epoch vs N steps for LMs, deterministic mode, resume on failure, custom loop, loss/class weights, distributed strategy (DDP/FSDP; tensor/pipeline parallel shown as coming soon). Add them to the config + catalog as real options, or as disabled 'coming soon' options until implemented?
- Is a recipe a separate resource, or just a saved training-step settings block inside a saved pipeline? This contract assumes a separate /recipes resource.
- Compute targets ('gpu-box-1', 'lab-a100') depend on the Compute screen's registry contract.

### Runs

Live view of one run: headline metrics vs the previous run, loss/accuracy/LR charts, memory, ETA, step timeline, pause/stop.

**Implemented (2026-12-19):** `GET /pipelines/executions/{id}` (RunDetail) is real (`api/routes/runs.py`, `core/pipeline/engine/run_insights.py`); `origin` is `recipe` for runs started from a recipe. Starter, commit, machine and step memory are not recorded (ISS-0090, ISS-0091).

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /pipelines/executions` | Run list and, today, the only source of a run's snapshot: execution_id, pipeline_name, status, started_at, ended_at, error, control, steps[] {node_id, name, type, status, started_at, ended_at, progress, message, metric_series, settings (seed), outputs, error}. |
| `GET /pipelines/executions/{execution_id}/metrics` | Chart series: metrics[node_id][train_loss\|val_loss\|val_accuracy\|learning_rate\|epoch] = [[step, value]]. Also fetched for previous_execution_id to show '+0.015 vs run #11'. |
| `POST /pipelines/executions/{execution_id}/{action}` | Pause / Resume / Stop buttons (action: pause\|resume\|stop). |
| `POST /pipelines/executions/{execution_id}/nodes/{node_id}/{action}` | Per-step stop/pause from the timeline. |
| `GET /model-graphs/{graph_id}` | 'Open in Canvas': graph id from the training step's settings.model_graph. |
| `WS /ws/{client_id}` | Subscribe to the execution for live step updates (existing websocket manager). |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /pipelines/executions/{execution_id}` | One run's snapshot (same shape as an /executions list entry) with run number, starter, previous run and per-step ETA and memory | RunDetail | orchestrator._execution_entry for live runs, run_store.get for stored ones; guard with _execution_in_project. Add to _node_summary: eta_seconds (from progress rate), memory_reserved_gb (scheduler reservation / resource_estimate), memory_used_gb (torch.cuda.max_memory_reserved or process RSS reported via _report metrics). number = per-project sequence stored on PipelineRun (Alembic revision). |

**Open questions**

- 'commit 5323ed9': which commit — the platform's git commit or a user code commit? Only meaningful once the reproducibility record (Lineage) exists.
- Should 'vs run #N' compare with the previous run of the same pipeline name, or a user-chosen baseline?

### Sweeps

Monitor a hyperparameter sweep: best result and config, pruned trials, compute used, LR-vs-accuracy scatter, best-so-far curve, trial table; pause/stop and train the best config.

**Implemented (2026-12-19):** all six sweep routes are real (`api/routes/sweeps.py`, `core/features/sweeps/`, d13 §14.1): trials are pipeline executions of the recipe; grid, random and a TPE `bayesian` strategy; median pruner; pause/resume/stop. `SweepTrial.status` gained `stopped`. `table_trials` is null (every trial by objective). Limits: ISS-0135.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /pipelines/stages` | Labels and limits of tunable parameters (learning_rate, batch_size, lora r) for the table headers and the create form. |
| `GET /pipelines/executions/{execution_id}` | Trial 'Open' goes to the trial's run (new RunDetail endpoint, see Runs). |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /sweeps` | Sweeps of the current project | list[Sweep] | New core/features/sweeps/ (store + driver). Hyperparameter comparison is missing per 01-audit. |
| `POST /sweeps` | Create and start a sweep over a recipe | Sweep (201) | Driver submits one pipeline execution per trial with the recipe settings + trial params (origin.kind='sweep_trial'), at most parallel_trials at once through the existing scheduler. Bayesian search and median pruning need a library (optuna, new dependency via uv add) or a small in-house TPE; pruning stops a trial step through orchestrator.control_node(stop). |
| `GET /sweeps/{sweep_id}` | Header and summary tiles | Sweep | compute_hours from trial step durations; eta from mean trial time × remaining / parallel. |
| `GET /sweeps/{sweep_id}/trials` | All trials (table, scatter plot and best-so-far curve) | list[SweepTrial] | Small list (max_trials ≤ 500); objective value read from the trial run's metrics. |
| `POST /sweeps/{sweep_id}/{action}` | Pause, resume or stop the sweep (action: pause\|resume\|stop) | Sweep | Pause = no new trials, running trials pause via control_execution; stop = stop driver and running trials. |
| `POST /sweeps/{sweep_id}/train-best` | 'Train Best Config': run the recipe with the best trial's params (full epochs, no pruning) | ExecutionAccepted (202) | Same path as POST /recipes/{id}/run with a settings patch. |

**Open questions**

- The create form is not in the mockup; strategy and pruner options should come from a backend catalog (e.g. GET /sweeps/options) — add it, or put them in the stage catalog?
- LoRA rank is a fine-tuning parameter, not training: can a sweep target either stage (recipe for training vs fine-tuning)?

### Checkpoints

Browse a run's checkpoints by epoch with kept/pruned state and retention, resume from one, promote one to a model version, download weights.

**Implemented (2026-12-19):** `GET /pipelines/executions/{id}/checkpoints` is real, including `latest` (the project's newest run with a training step); it lists checkpoint folders on disk. Since 2026-12-19 `GET`/`PUT /checkpoints/retention` (per project, applied to LM training steps that start afterwards; PUT needs the maintainer role) and `POST .../checkpoints/{id}/promote` (request `CheckpointPromoteRequest {model_name, note}`; copies the weights, adds a registry version and a `promoted` lineage edge) are real (`core/features/checkpoints/`, d13 §14.2); pruned checkpoints are listed from the step's retention ledger. Limits: ISS-0136, ISS-0137.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /pipelines/executions/{execution_id}/metrics` | Validation accuracy by epoch line (val_accuracy with epoch context). |
| `GET /pipelines/artifacts/download` | 'Download weights': ?uri=<Checkpoint.uri> (checkpoint kind is already a recorded artifact). |
| `GET /pipelines/artifacts` | ?kind=checkpoint lists checkpoints of stopped runs today (one per run); superseded by the new list below for this screen. |

**Extends**

| Endpoint | Change | Backend notes |
|---|---|---|
| `POST /pipelines/executions/{execution_id}/rerun` | 'Resume from here': re-run the pipeline resuming the training step from a chosen checkpoint (shared with FailedRun and Lineage) | Copies the stored pipeline definition (needs to be persisted in the run snapshot), applies overrides and sets resume_from on the training step (TrainingConfig.resume_from already exists), skips completed upstream steps whose outputs still exist. |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /pipelines/executions/{execution_id}/checkpoints` | All checkpoints of a run's training step with metrics, size, state and the retention summary | CheckpointList | Today LM checkpoints live in <out>/checkpoints/checkpoint-<step> and are deleted after a completed run (core/engines/ml/modalities/text/trainer.py:483); graph training keeps one checkpoint.pt. Needs: keep checkpoints per retention policy, record each one (epoch, step, metrics, size, state) in a new run-store table, mark pruned ones as deleted. Register each kept one as a RunArtifact(kind='checkpoint') so download and lineage work. |
| `GET /pipelines/executions/{execution_id}/pictures` | Pictures a generative model made while it trained, for the run page (d13 §16) | RunPictures | Each picture's `content_url` is a PNG |
| `PUT /checkpoints/retention` | 'Retention…': the project's default checkpoint retention policy | CheckpointRetentionPolicy | Project-scoped setting; applied to new runs (recipe keep_best overrides). Needs the settings role in auth.action_for. |
| `GET /checkpoints/retention` | Current project policy and quota | CheckpointRetentionPolicy | Quota from a new setting (per-project checkpoint quota). |
| `POST /pipelines/executions/{execution_id}/checkpoints/{checkpoint_id}/promote` | 'Promote to model': register a checkpoint as a new model version with this run as lineage | ModelVersionSummary (201) | Delegates to the model registry (Models screen contract); writes a lineage edge checkpoint → model version. |

**Open questions**

- ModelVersionSummary is owned by the Models screen's contract; align field names with it.
- Retention: project-level default, per-recipe override, or both? Is the quota a hard limit (prune oldest) or a warning?

### Lineage

Chain from deployment back to raw data for a model version, the producing run's reproducibility record and checks, and the comparison with an earlier re-run.

**Implemented (2026-12-19):** `GET /pipelines/executions/{id}/record`, `/compare` and `/audit-bundle` are real (`api/routes/runs.py`); the record's gaps are ISS-0093.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /pipelines/lineage` | ?uri=<model version uri>&direction=both: nodes[] {uri, kind} and edges[] {src, dst, relation, execution_id, node_id, step_name, pipeline_name, started_at} build the chain. Extended (backward compatible) with node label/subtitle/ref and edge run_number/duration_seconds, see backend_notes. |
| `GET /pipelines/executions/{execution_id}/metrics` | Not needed when /compare is used; kept for charts. |

**Extends**

| Endpoint | Change | Backend notes |
|---|---|---|
| `GET /pipelines/lineage` | (extension, not a new route) add display fields so the chain needs no client-side guessing | run_store.lineage: add label, subtitle and ref to nodes (dataset versions, model versions and deployments resolved from their stores), run_number and duration_seconds to edges. Existing fields unchanged. |
| `POST /pipelines/executions/{execution_id}/rerun` | 'Re-run with Determinism' (RerunRequest with deterministic=true; see Checkpoints) | Sets torch.use_deterministic_algorithms, cudnn.benchmark=False, CUBLAS_WORKSPACE_CONFIG; records origin.kind='rerun', rerun_of. |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /pipelines/executions/{execution_id}/record` | Reproducibility record of a run with checks and earlier re-runs | RunRecord | Implemented (ISS-0093): input sha256s from the step snapshots' `input_hashes`, `software`/`hardware`/`code_commit` from the run's `environment` (d16 §8); `deterministic`, `cudnn_benchmark` and `reruns` stay null/empty. Original plan: Capture at run start: graph revision hash, recipe sha256, dataset version hash, container image digest (env var set at build), uv.lock hash, git commit (env var or git rev-parse), seeds, deterministic flags, torch/CUDA/driver versions, hardware (core/pipeline/execution/gpus.py). Store in the PipelineRun snapshot. Checks computed on read (artifacts still present, hardware class available via compute registry). |
| `GET /pipelines/executions/{execution_id}/compare` | Final metrics of this run against another (re-run diff table and tolerance verdict) | RunComparison | Last value of each metric series of the training/evaluation steps; probably shared with the CompareRuns screen contract. |
| `GET /pipelines/executions/{execution_id}/audit-bundle` | 'Export Audit Bundle…': zip of run record, lineage graph, logs, metrics and hashes (no weights by default) | file (application/zip) | Reuse artifact_files.zip_artifact limits; temp file removed with BackgroundTask as in download_artifact. |

**Open questions**

- The page is entered from a model version ('retina-classifier v3'): the model version uri/id format comes from the Models screen's contract.
- Where do container image digest and code commit come from in local (non-Docker) mode: env vars set by the image build, git rev-parse, or left null?

### FailedRun

Explain why a run failed (error, likely cause, log excerpt, GPU memory curve, machine state) and offer one-click fixes such as retrying with a smaller batch.

**Implemented (2026-12-19):** `GET /pipelines/executions/{id}/failure` and `/nodes/{node_id}/failure` are real (ISS-0092 for what they cannot show); `/nodes/{node_id}/resources` is real since 2026-12-19 (`core/pipeline/step_resources/`, d13 §14.4): samples taken every 5 s while training and fine-tuning steps run; limits in ISS-0139.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /pipelines/executions/{execution_id}/logs` | Not used directly: returns list[str] of all lines and ignores node_id (orchestrator.get_execution_logs drops it). The excerpt comes from the failure endpoint; 'Open Full Logs' goes to the Logs screen. |

**Extends**

| Endpoint | Change | Backend notes |
|---|---|---|
| `POST /pipelines/executions/{execution_id}/rerun` | 'Retry with Batch 32' and fix buttons: rerun with the fix's settings patch (see Checkpoints) | Same as Checkpoints. |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /pipelines/executions/{execution_id}/nodes/{node_id}/failure` | Failure analysis of a failed step: error, likely cause, where it failed, log excerpt, machine snapshot, suggested fixes | FailureAnalysis | New core/pipeline/engine/failure_analysis.py: classify the exception (torch.OutOfMemoryError, data errors, ArtifactResolutionError, ...) with rule-based explanations; peak memory estimate for the suggested settings via resource_estimate / recipe estimate; machine snapshot captured by the handler on failure (core/pipeline/execution/gpus.py, psutil). 404 when the step did not fail. |
| `GET /pipelines/executions/{execution_id}/nodes/{node_id}/resources` | Resource samples of a step over time (GPU memory chart with the device limit) | StepResourceUsage | Handlers add gpu/cpu/ram samples to their _report metrics (every N steps); stored like metric series in the run store (new metric names or a new table). Per-run utilisation tracking is missing per 01-audit F. |

**Open questions**

- Bug to file: GET /pipelines/executions/{id}/logs accepts node_id but orchestrator.get_execution_logs ignores it (run_store.logs supports it). Fix there or only in the new log-entries endpoint?
- Fix explanations are rule-based; is an LLM-written explanation (Assistant screen) in scope? This contract assumes rules only.

### Logs

Per-step structured log viewer for a run with level filter, search with match navigation, live follow, timestamps and download.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /pipelines/executions/{execution_id}/logs` | Kept for the current Execution Logs tab; returns list[str] '<time> - [level] [node] message' with tail only — no levels, paging or search, so not used here. |
| `GET /pipelines/executions/{execution_id}` | Step list with status ('Running · epoch 14 of 20') — new RunDetail, see Runs. |
| `WS /ws/{client_id}` | Follow mode: subscribe to the execution; log events must carry a LogEntry (line, level, node_id) — see backend_notes of log-entries. |

**New (implemented)**: served by `api/routes/pipeline.py` from the run store (`step_logs`); models in `api/run_logs.py`.
Line numbers are the stored row ids (increasing, not contiguous); cursors are `a<line>` / `b<line>`.

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /pipelines/executions/{execution_id}/log-entries` | Structured log lines, filterable and paged by line number | LogEntryPage | run_store.StepLog already has id (use as line), level, node_id, created_at, message; add a query by node/levels/id range. Live runs: logs live in Redis/memory as strings (state_manager.append_log) — write structured entries (or parse) so live and stored logs match. Websocket execution updates should include the LogEntry for follow mode. |
| `GET /pipelines/executions/{execution_id}/log-search` | Line numbers matching a search ('3 of 12', ↑ ↓ navigation) | LogSearchResult | SQL LIKE on StepLog.message (escape wildcards); cap at 1000 matches with truncated=true. |
| `GET /pipelines/executions/{execution_id}/log-summary` | Per-step line, warning and error counts (sidebar badges, footer '4,318 lines · 1 warning · 0 errors') | list[StepLogSummary] | GROUP BY node_id, level on step_logs. |
| `GET /pipelines/executions/{execution_id}/logs/download` | Download logs as text | file (text/plain) | StreamingResponse over step_logs in id order, same line format as run_store.logs. |

**Open questions**

- Live logs: switch state_manager.append_log to structured entries (breaking the existing list[str] format) or keep both until the old Execution Logs tab is replaced?

### Federated

PREVIEW: monitor a federated training job across sites (status, per-round global accuracy, per-site contributions) and edit its federated settings.

**Implemented:** every route below is real (`api/routes/federated.py`, `plugins/modelwright-federated` over the store in `core/features/federated/`, schemas in `api/schemas/federated.py`), plus `POST /federated-jobs`. Sites are simulated (ISS-0485).

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /model-graphs/{graph_id}` | Model name in the header ('ResNet-18'). |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /federated/options` | Aggregation methods, limits, defaults and privacy options for the settings panel (backend-driven form) | FederatedOptions | From a new core/federated/config.py FederatedConfig (single source of defaults and limits), like stage_catalog. |
| `GET /federated-jobs` | Federated jobs of the current project | list[FederatedJob] | Federated learning is missing (01-audit E). Needs a coordinator service and a site agent; likely a library (Flower) as a new dependency. |
| `GET /federated-jobs/{job_id}` | Header, sites with status, settings and privacy budget spent | FederatedJob | Site status from agent heartbeats ('Slow link' when the last update is late). |
| `GET /federated-jobs/{job_id}/rounds` | Global model accuracy by round | list[FederatedRound] | ≤ rounds entries (small list). |
| `GET /federated-jobs/{job_id}/rounds/{round}/contributions` | Per-site contribution table for a round | list[FederatedContribution] | Recorded by the coordinator after aggregation. |
| `PATCH /federated-jobs/{job_id}/settings` | Change federated settings (aggregation, rounds, client fraction, local epochs, secure aggregation, differential privacy) | FederatedJob | Validated by FederatedConfig; changes apply from the next round; 409 for settings that cannot change mid-run (e.g. DP budget once spent). |
| `POST /federated-jobs/{job_id}/{action}` | Pause, resume or stop (action: pause\|resume\|stop) | FederatedJob | Pause takes effect between rounds. |

**Open questions**

- Creating a federated job and enrolling sites is not in the mockup (sites need an agent and credentials). Out of scope for this contract until designed?
- Is the whole screen gated as PREVIEW (feature flag from the backend), and should endpoints return 404 when it is off?

## Evaluate and ship

Contract module: `api/planned/ship.py`.

**Implemented (2026-12-19):** all 36 of this group's planned routes are real; their models live in `api/schemas/`
(`models.py`, `model_cards.py`, `model_exports.py`, `evaluation.py`, `deployment.py`, `batch_inference.py`,
`pipelines.py`, `monitoring.py`, `rollouts.py`) and `api/planned/ship.py` is an empty router.

- Models, Model card, Export: `api/routes/models.py` over `core/features/registry/` (tables `registered_models` and
  `model_versions` in the run-store database, Alembic revision 0010, filtered by project). Registration is explicit and
  `model_uri` must be a model output of the project's runs; promoting a version archives the previous production one.
  Version metrics, confusion matrix and the card's slice come from the newest evaluation report on the version's path;
  facts, input spec and size from the model folder. Exports run as optimization jobs (ONNX for graph models, int8 state
  dict); other formats are listed as coming soon or not applicable (ISS-0110, ISS-0111, ISS-0116).
- Evaluation: `GET /evaluation/reports`, `/{id}`, `/{id}/mistakes`, `/{id}/samples/{sample_id}/image` in
  `api/routes/evaluation.py` over `core/features/evaluation/reports.py`; the evaluation stage now stores every wrong prediction
  in `<job id>.mistakes.jsonl` beside its report. Slices and the leakage check: image-folder classifiers (ISS-0112), table classifiers and language models (leakage only) since 2026-12-23 (ISS-0412).
- Deployments: `GET /deployment/deployments`, `/{id}`, `POST /{id}/restart` (new `Deployer.restart`, also on the deploy
  runner) and `POST /{id}/predict` (proxy with the stored API key, model-server routes only) in
  `api/routes/deployment.py` over `core/features/deployment/deployments.py`. `traffic_24h` comes from the monitoring buckets
  (null before the first request is recorded); `active_rollout_id` from the rollout store. Status adds `unknown` (Docker unreachable, or an applied Kubernetes manifest; ISS-0118).
- Batch inference: `GET /batch-inference/jobs`, `/{id}/summary`, `/{id}/predictions` over `core/features/inference/jobs.py`
  (counts read from `predictions.jsonl`; `total` may be null while running; ISS-0115).
- Artifacts: `GET /pipelines/artifacts/summary`, `/entries`, `/overview`, `/preview` over
  `core/pipeline/engine/artifact_views.py`; `GET /pipelines/artifacts` rows gain `run_number` and `tag`.

- Monitoring (`api/routes/monitoring.py` over `core/features/monitoring/`; tables `deployment_metric_buckets`, `drift_scores`,
  `alert_rules`, `deployment_alerts`, Alembic revision 0016):
  - *Telemetry.* Every model server image (LM and graph) gets `server_metrics.py` (`core/engines/ml/serving/metrics.py`): a
    middleware counts prediction requests (`POST /predict`, `/generate`, `/fill-mask`), server errors (status >= 500), a
    latency histogram with fixed bounds, and predicted-class counts (graph classifiers), and `GET /metrics` returns them
    as cumulative totals with a per-process `instance` id. The container holds no platform address or credential.
  - *Collection (pull).* `MetricsCollector` (`core/features/monitoring/collector.py`) runs as a background task in the API
    process (`main.py` lifespan, every `MONITORING_INTERVAL_SECONDS`, default 60, 0 = off). Each tick it lists the
    model containers through the deployer (local Docker or the deploy runner), fetches each running container's
    `/metrics` in a worker thread (5 s timeout, the deployment's API key), takes the difference to the previous
    snapshot (`scrape.CounterTracker`; a new `instance` or smaller counts = restart, the totals are the increment) and
    adds it to the minute bucket of (deployment, model version). Replicas file under the deployment's registered
    version, rollout candidates under the version on their container label. Pull was chosen over push because a
    missed scrape loses nothing (counters are cumulative), the containers need no route back to the platform, and no
    queue is needed. Buckets older than 30 days are deleted hourly (ISS-0172); one collector per platform (ISS-0166).
  - *Views.* `GET .../metrics?window=1h|24h|7d|30d` merges the buckets into tiles (requests and peak minute, error rate
    and p95 against the enabled alert rule thresholds), p50/p95 series (1 min / 1 h / 6 h / 1 day points, null where no
    request), class shares against the reference, the newest drift score per input, and a banner from the worst open
    alert. `deployment_id` may be `latest`.
  - *Drift.* Every 10 minutes, with at least 50 predictions in the last hour, the PSI of the predicted-class shares
    against the per-class support of the model's newest evaluation report (the reference) is stored in `drift_scores`
    (< 0.1 good, < 0.25 warning, else critical). Without a report there is no reference: nothing is measured and the
    banner says to evaluate the model.
  - *Input drift (ISS-0167).* The Model Studio trainer writes `input_reference.json` into the model folder (and
    optimization copies it): per input feature, 10 bins with edges at the training split's quantiles and its counts,
    plus a sample of up to 200 input vectors (`core/engines/ml/runtime/input_stats.py`, copied into the graph server
    image). Features are the tabular columns as the model sees them (standardised) or, for images, brightness, contrast,
    width and height; vectors are the standardised rows or each image's per-channel mean and standard deviation. The
    server counts every input in those bins and keeps its 200 latest vectors (`/metrics` `input_hist`, `input_sample`).
    The collector keeps the last hour of the replicas' bin increments in memory (an API restart restarts that hour) and,
    with the prediction PSI, stores a PSI per feature (at least 50 inputs) and the squared MMD of the recent vectors
    against the reference sample (RBF kernel, median-distance bandwidth; at least 30 vectors on both sides; < 0.05 good,
    < 0.15 warning, else critical) as input `input vectors`, measure `mmd`. `drift_psi` rules may name a feature;
    `drift_mmd` rules work like them and are refused (400) for a model without an input reference. Language models
    and models trained before this have no input reference and get no input drift.
  - *Alerts.* A deployment starts with four default rules (error rate > 1 % for 5 min, p95 > 200 ms for 10 min, drift
    PSI > 0.2 for 30 min, a Docker restart), stored on first use so they have ids; `PUT alert-rules` replaces all rules
    in one transaction (an empty list restores the defaults). Each tick the evaluator opens one alert per breached
    rule and resolves it when the rule stops breaching, is disabled or removed; a restart is recorded as an event
    already resolved. `GET .../alerts` lists open first, then newest.
- Rollouts (`api/routes/rollouts.py` over `core/features/rollouts/`; tables `rollouts`, `rollout_stages`, revision 0016):
  - *Traffic split.* Clients keep calling the deployment's replicas. Each replica's `server_metrics.py` takes
    `PUT /_routing {"candidate_url", "percent"}` (header `X-Routing-Token`, a per-deployment token the deployment step
    now writes beside the API key) and forwards exactly that share of prediction requests (evenly spread, per replica)
    to the candidate container by name; if the candidate cannot be reached the request is served locally and booked
    as a candidate error. The candidate (`core/engines/ml/serving/candidates.py`, `Deployer.start_candidate`, also on the
    deploy runner) is built from the candidate version's model and labelled with the deployment id, role `candidate`
    and the version; it shares `DEPLOY_NETWORK` or a per-deployment Docker network with the replicas.
  - *Older deployments, Kubernetes and Compose (ISS-0165).* A Docker deployment made before rollouts has no routing
    token and an image without `/metrics` or `/_routing`; starting a rollout says so and names
    `POST /deployment/deployments/{id}/routing-token`, which writes a new token, rebuilds the image from the same model
    with the current server and recreates each replica with its name, host address and port, limits, networks and
    labels plus the token (`deploy.upgrade_replicas`; replicas restart one at a time; on a newer deployment it rotates
    the token). Kubernetes deployments get the token in their Secret; an older one is deployed again. On a cluster
    whose manifests were applied, the collector scrapes each pod (`kubectl get pods`, pod IP) and a rollout's
    candidate is a second Deployment and Service `<name>-v<version>` (labels `role=candidate`, `version`); the replica
    pods forward to that Service as on Docker. A Service split by replica counts was rejected (shares only in steps of
    one replica). This needs the platform (or the deploy runner) inside the cluster with `kubectl`; it is tested with
    a faked `kubectl` only. Every call to a model server (scrape, split, health, Try it) goes through
    `Deployer.call_model` (`core/features/deployment/model_http.py`): with `DEPLOY_RUNNER_URL` the runner makes it
    (`POST /deployments/{id}/call`), looking the container up among its own, so in Compose, where only the runner is on
    the `models` network, monitoring and rollouts work; tested with a real runner and a fake model server on loopback,
    not with Compose.
  - *Lifecycle.* `POST .../rollouts` validates the plan (stages rising to 100 %, default stages per strategy: canary
    10/25/50/100, ab 50/100, blue_green 100; guardrails `error_rate`, `latency_p95_ms`, `accuracy_on_feedback`),
    records the rollout and builds the candidate in the background (202). When the candidate is healthy the first
    stage becomes current and its share is sent. After every collector tick the controller re-sends the split (a
    restarted replica forgets it), rolls back automatically when a measured guardrail fails over the trailing
    `rollback_after_minutes` of the candidate's own buckets, and advances once the stage's soak time is over and every
    measured guardrail passes with enough requests (default 20). Completing makes the candidate version `production`
    in the registry (the previous one is archived). `promote` advances now, `pause` holds the split, `resume`
    restarts the stage's soak, `rollback` sends all traffic back and removes the candidate. An automatic rollback is
    recorded as a deployment alert (ISS-0171); a rollout whose candidate start was cut off by a platform restart
    fails (ISS-0173). After completion the replicas keep forwarding everything to the candidate (ISS-0170).
  - *Views.* Guardrails over the current stage's candidate buckets; error tiles per version since the start (no
    agreement tile, ISS-0168); `GET /rollouts/{id}/metrics` gives per-version series of p95, p50 or error rate with
    at most 60 points.
- Policy reports (2026-12-29): a plugin's stage that evaluates a policy writes its report with
  `core/engines/ml/evaluation/policy_report.py`. `GET /evaluation/reports` lists it with `task: "policy"`: `dataset_name` is
  the environment, `slices` are the conditions it was played in, and `compare_to=previous_version` takes the policy
  evaluated before it in the same environment.
- PDFs: `GET /evaluation/reports/{id}/pdf` and `GET /models/{name}/versions/{v}/card.pdf` render the screens' own
  views with `core/features/reports/` (a small flowing A4 layout on `matplotlib.backends.backend_pdf`, no pyplot, run in a
  worker thread); rendered on request, not stored (ISS-0174).

### Models

Model registry: list registered models, their versions with stage and headline metrics, a version's confusion matrix, lineage and reproducibility record; promote, download and deploy a version.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /pipelines/lineage` | query uri=<version.model_uri>, direction=up: nodes[].uri/kind and edges[].step_name/execution_id/pipeline_name render the lineage chain (dataset -> Preprocess -> graph -> Train -> Optimize -> model); direction=down adds the deployment endpoint |
| `GET /pipelines/artifacts/download` | query uri=<version.model_uri>: Download button (file, or folder as zip; 413 over the size cap) |
| `POST /deployment/add` | Deploy... button: config.model_path=<version.model_uri>, auto_execute=true; or navigate to Deployments with the version preselected |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /models` | Registered models of the current project with version count and the production/staging version | list[RegisteredModelSummary] | New core/features/registry module with a RegisteredModel/ModelVersion table in the run store (Alembic revision in core/platform/database/migrations/), project_id column, filtered by auth.current_project. Audit lists 'Model registry: Missing'. |
| `POST /models` | Register a model (name, task, description) or register a first version from an artifact | RegisteredModel (201) | Name unique per project (409 on clash). Auth: write action under /models. |
| `GET /models/{model_name}` | One model: task, class count, source graph and its versions (newest first) | RegisteredModel | versions[] from the registry table; metrics from the latest evaluation report of each version (evaluation step whose model input lineage resolves to model_uri); provisional metrics for a running training step from GET /pipelines/executions/{id}/metrics last point. |
| `POST /models/{model_name}/versions` | Register a new version from a run output (model_uri must be an artifact of the project's runs) | ModelVersionSummary (201) | Validate model_uri via orchestrator.artifact_uri(uri, project). Also callable automatically: a pipeline option 'register_as' on training/optimization steps is a follow-up, not required by this screen. |
| `GET /models/{model_name}/versions/{version}` | One version: summary, confusion matrix of its latest evaluation, reproducibility record | ModelVersionDetail | confusion_matrix copied from the evaluation report JSON (core/engines/ml/evaluation/graph_model.py already returns confusion_matrix{labels,matrix}). Reproducibility record implemented (ISS-0111) from the producing run's `environment` and the training step's `input_hashes` (d16 §8). Original plan: capture git commit, torch version + device, sha256 of the input dataset and seed when the training step starts, store on the step snapshot (audit: 'Reproducibility record: Missing, only the seed is stored'). |
| `PATCH /models/{model_name}/versions/{version}` | Promote or archive a version (Promote v4...) and edit its description | ModelVersionSummary | Setting stage='production' demotes the current production version to 'archived' unless keep_previous=true (open question). 409 when stage='training' (run still running). Auth: write. |

**Open questions**

- Is registration explicit (POST versions) or automatic for every model a run produces? The mockup shows v4 'Training · in progress', which implies auto-registration when a training step starts.
- Promoting to production: archive the previous production version automatically, or allow several production versions (one per deployment)?
- Model name vs. task taxonomy: should task values come from GET /tasks/categories instead of a fixed enum?

### Evaluation

Evaluation report of one model version on a split: headline tiles with deltas vs another version, per-class table, confusion matrix, slices, hardest mistakes and the leakage check; export as PDF.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `POST /evaluation/add` | (when no report exists) run an evaluation: config.model_path, config.dataset_path, auto_execute=true; progress via GET /evaluation/status/{job_id} |
| `GET /evaluation/status/{job_id}` | progress, status, result.report_path while an evaluation runs |
| `GET /models/{model_name}/versions/{version}` | (new, Models screen) evaluation_report_id and the previous version number for 'This model vs v2' |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /evaluation/reports` | Evaluation reports of the current project, newest first | Page[EvaluationReportSummary] | Index the report JSONs the evaluation handler already writes (handlers/evaluation_handler.py -> report_dir/{job_id}.json); report_id = evaluation job id. Project filter via the job record's project_id. |
| `GET /evaluation/reports/{report_id}` | Full report, optionally with deltas against a baseline report | EvaluationReport | metrics, per_class, confusion_matrix and samples exist in core/engines/ml/evaluation/graph_model.py output. New in core/engines/ml/evaluation/graph_model.py: quadratic kappa and expected calibration error for ordinal/classifier tasks; latency_ms (graph_runtime.latency_ms already used by optimize.py); slices (needs per-sample metadata columns, see open question); hardest mistakes (keep per-sample index, true, predicted, confidence); leakage check (near-duplicate hash of test vs train images, new). Deltas computed server-side when compare_to is given. |
| `GET /evaluation/reports/{report_id}/mistakes` | Hardest mistakes (wrong predictions, most confident first) for the 'All 80' view | Page[EvaluationMistake] | Requires evaluate_graph_model to store all wrong predictions (sample id, file, true, predicted, confidence) in a side file next to the report, e.g. {job_id}.mistakes.jsonl. |
| `GET /evaluation/reports/{report_id}/samples/{sample_id}/image` | Thumbnail of an evaluated image (for mistakes tiles) | null (image/jpeg body) | Resolve sample_id to a file under the report's dataset_path; refuse paths outside it (artifact_resolver.check_input_path). Pillow thumbnail. |
| `GET /evaluation/reports/{report_id}/pdf` | Export PDF of the report | null (application/pdf body) | New: render report to PDF server-side (e.g. weasyprint or reportlab, a new dependency via uv add), or drop this endpoint and print from the browser (open question). |

**Open questions**

- Slices need per-sample metadata (camera, image quality, age). Where does it come from: a metadata CSV beside the image folder, or dataset columns declared at upload? Without it 'slices' is empty.
- 'Share...' has no backend action in the mockup: is it a copy-link of the frontend route, or a share with project members?
- PDF export server-side (new dependency) or browser print?
- Is the 'Counts / Row %' toggle client-side? (assumed yes: matrix is counts only).

### Deployments

List deployments with status and target, show one deployment's endpoint, health, 24 h traffic, latency and replicas, send a test request, show a code snippet, restart, remove, or start a rollout.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /deployment/containers` | containers[].deployment_id/status/endpoint/container per replica; superseded on this screen by the aggregated GET /deployment/deployments but still valid for raw container state |
| `DELETE /deployment/containers/{deployment_id}` | Remove button (query remove_image=true optional); response removed_containers |
| `GET /pipelines/stages` | deployment stage catalog: options with disabled=true (PLANNED_TARGETS: SageMaker, Azure ML, Vertex AI, HF endpoints, edge) render the 'Coming soon' line, no hardcoding |
| `GET /deployment/status/{job_id}` | result.usage (curl / python snippet from core/engines/ml/serving/deploy.usage), result.routes, result.model_info: 'Call it from code' and route list |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /deployment/deployments` | Deployments of the current project with model, target, status and replica readiness | list[DeploymentSummary] | Join deployment job records (job id = deployment_id, project filter as _deployment_project in routes/deployment.py) with deployer.list_deployments() container states (core/engines/ml/serving/deploy.list_deployments); Kubernetes ones from the job result (manifest written, not applied -> status 'stopped'). Model name/version from the registry by model_uri. Path kept under the existing /deployment prefix (singular) to extend the existing resource. |
| `GET /deployment/deployments/{deployment_id}` | One deployment: summary plus health, 24 h requests/errors, latency, route, auth and usage snippet | DeploymentDetail | health: probe /health of the first replica (as deploy_model does) and report latency; requests/latency need request metrics from the model server (new, see Monitoring: the server image records counters and a latency histogram and exposes GET /metrics, which the API scrapes). api_key_required from the job config (api_key set), never the key itself. |
| `POST /deployment/deployments/{deployment_id}/restart` | Restart all replicas | DeploymentSummary (202) | New Deployer.restart(deployment_id) in core/features/deployment/deployer.py (LocalDeployer: container.restart for labelled containers; RunnerDeployer: new runner route). Auth: deploy action. |
| `POST /deployment/deployments/{deployment_id}/predict` | 'Try it': proxy one request to the model server's predict route with the stored API key | DeploymentTryResponse | Proxy so the browser never holds the API key and the cross-origin call to the container port is avoided. Forward body to <endpoint>/predict (graph) or /generate (LM) with X-API-Key from the job config; cap body size (MAX_IMAGES / MAX_ROWS as in serving.py); return status, elapsed ms and JSON body. |

**Open questions**

- Mockup 'Try it' shows a multipart file upload with '-F image=@eye.jpg', but the server takes base64 JSON ({'images': [...]}). Keep JSON (frontend base64-encodes) or add multipart to the model server?
- 'rotate in Access': is API key rotation in scope (POST /deployment/deployments/{id}/api-key)? Not proposed here.
- Should the deployment_id shown be the full UUID or a short form (dep-7f3a)? Assumed the frontend shortens.

### Monitoring

Live monitoring of one deployment over a time window: request/error/latency tiles, latency series, predicted class distribution vs training, input drift table, alerts and alert rules.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /deployment/deployments/{deployment_id}` | (new, Deployments screen) header: model, version, target, replicas |
| `PATCH /deployment/deployments/{deployment_id}/policy` | Access dialog: change the limits, CORS and stored inputs of a running deployment (DeploymentPolicyUpdate → DeploymentPolicyResult; the detail's `policy` fills it; ISS-0552) |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /deployment/deployments/{deployment_id}/metrics` | Traffic tiles, latency series, prediction distribution and drift for a window | DeploymentMonitoring | New core/features/monitoring module. Model server (core/engines/ml/serving/deploy.py server templates) records per-request latency, status and predicted class, plus cheap input statistics (image brightness/contrast/size, an embedding sample; table feature values) and exposes them (GET /metrics on the container, scraped by the API into the run store, or pushed). Training reference distributions computed at training/evaluation time and stored with the model (e.g. reference_stats.json in the model folder). Drift: PSI per scalar feature, MMD on embeddings; thresholds from AlertRule. |
| `GET /deployment/deployments/{deployment_id}/alerts` | Alert events, open first then newest | Page[DeploymentAlert] | Alert evaluator runs periodically in the API lifespan over the monitoring store; also records container restarts (Docker RestartCount / OOMKilled) as alerts. Persist in the run store with project_id. |
| `GET /deployment/deployments/{deployment_id}/alert-rules` | Alert rules of a deployment (Alert Rules... dialog) | list[AlertRule] | Defaults (error rate 1 %, p95 200 ms, PSI 0.2) belong in a config model (core/features/monitoring/config.py) so the UI shows backend defaults. |
| `PUT /deployment/deployments/{deployment_id}/alert-rules` | Replace the alert rules | list[AlertRule] | Validate metric names against the monitoring catalog. Auth: deploy action. |

**Open questions**

- Where does request telemetry live: scraped from each container's /metrics into the run store, or a sidecar/Prometheus? Affects retention for the 30 d window.
- The banner's second sentence ('Images from the new Canon camera look darker...') and 'Check the Canon slice' imply root-cause hints linking drift to evaluation slices; is that in scope or hand-written mockup copy?
- Is the 'Deployment' selector in the toolbar a switch between deployments (uses GET /deployment/deployments)? Assumed yes.

### BatchInference

List batch inference jobs, create one, follow a running job's progress, throughput, failures, predicted-class histogram and first rows; pause, stop and download predictions.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /jobs` | job list: id, name, status, progress, summary, created_at; needs the new job_type filter (see new) to keep only batch_inference |
| `POST /batch-inference/add` | New batch job dialog: config (model_path, dataset_path, batch_size, max_rows, top_k, ...) with auto_execute=true; fields/defaults from GET /pipelines/stages (batch_inference stage), not hardcoded |
| `GET /batch-inference/status/{job_id}` | progress, status, error ('Failed · model not found'), result.rows, result.rows_available, result.rows_per_second, result.predictions_path, result.stopped |
| `POST /jobs/{job_id}/{action}` | Pause / Stop buttons (action pause\|resume\|stop) |
| `GET /pipelines/artifacts/download` | Download Predictions: uri=result.predictions_path |
| `GET /pipelines/stages` | batch_inference stage field schema for the New batch job dialog |

**Extends**

| Endpoint | Change | Backend notes |
|---|---|---|
| `GET /jobs` | EXTEND existing: add query param job_type to filter jobs by type | Pass through to orchestrator.list_jobs_with_history and run_store.list_jobs as a filter on job_type. |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /batch-inference/jobs/{job_id}/summary` | Live summary of a batch job: counts, throughput, ETA, failed inputs, class histogram, low-confidence count | BatchInferenceSummary | core/engines/ml/inference/batch.py: count failed/skipped inputs (currently an unreadable image aborts? verify; mockup expects 'skipped') and keep a running class histogram and low-confidence count in hooks.report metrics so status updates carry them; compute ETA from rows_per_second. Model name/version from registry by model_path; runtime label from the model's optimization.json. |
| `GET /batch-inference/jobs/{job_id}/predictions` | Rows of predictions.jsonl (works while the job runs) | Page[BatchPrediction] | Read predictions_path line by line (file appended per batch); project check via job record; normalise graph rows (file\|row, top-k predictions) and LM rows (prompt, completion). |

**Open questions**

- Low-confidence threshold (0.60 in the mockup): a batch_inference config field (so it comes from the stage catalog) or a fixed backend constant?
- Does a bad image currently fail the whole job or get skipped? Mockup assumes skipped with a count; may need a change in core/engines/ml/inference/batch.py.

### Export

Export a model version to a portable format: list formats with support status for this model, set format options, verify outputs, and save the result as an artifact.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /models/{model_name}/versions/{version}` | (new, Models screen) header model name/version |
| `GET /optimization/status/{job_id}` | export runs as an optimization job (onnx path in core/engines/ml/optimization/graph_model.py); progress, result.onnx_max_abs_diff, result.opset, output path |
| `GET /pipelines/stages` | optimization stage catalog: the SUPPORTED list and disabled 'coming soon' options are the source for format status; precision options |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /models/{model_name}/versions/{version}/export-formats` | Formats with status for this model version, their option schema, a support check and size estimate | ExportFormatCatalog | New core/export module: format list driven by implemented exporters (onnx exists in core/engines/ml/optimization/graph_model.export_onnx; torchscript, torch.export and int8 state dict are small additions; Hugging Face format applies to LMs only -> 'not_applicable' for graph models; TensorRT, Core ML, edge listed as planned like PLANNED_TARGETS). Options (opset, dynamic axes, verify samples, tolerance, precision) as stage-catalog style fields from a config model (core/export/config.py), so the frontend renders them. Support check: every MGIR component has an ONNX lowering (components.py) and parameter count/input spec from graph_runtime. |
| `POST /models/{model_name}/versions/{version}/exports` | Start an export; result saved as an artifact | JobAccepted (202) | Run as a job through the orchestrator (reuse the optimization handler for onnx, or a new 'export' job type) so pause/stop/progress work; verify step compares outputs on N test images with onnxruntime (export_onnx already checks max_abs_diff). Output recorded as a run artifact so it shows in Artifacts. |

**Open questions**

- Should export be a new pipeline stage/job type 'export', or stay inside the optimization stage (which today mixes quantization and ONNX)? The mockup puts int8 both as a precision and as a format.
- 'Compare' button in the header: compare what (versions)? Not covered here.

### Artifacts

Browse the project's artifacts by category, open one to see its files, preview a file, and see kind, producer, storage, consumers and lineage; download or copy the path.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /pipelines/artifacts` | artifacts[]: category (dataset, model, checkpoint, predictions, report, model_graph, endpoint) for the left-hand groups and counts, step_name/step_type/step_status/execution_id ('training/12 running'), location (local\|s3\|url), uri, started_at. Query kind, limit. |
| `GET /pipelines/artifacts/details` | uri -> exists, is_dir, size_bytes, file_count, files[{path,size_bytes}] (file tree), preview{file,lines,truncated} |
| `GET /pipelines/artifacts/download` | Download folder (zip) / file |
| `GET /pipelines/lineage` | direction=up -> 'Made from' chain; direction=down -> 'Used by' (deployment endpoint, batch inference run); Lineage button opens the full graph |
| `GET /projects` | project name for '31 items in Vision experiments' |

**Extends**

| Endpoint | Change | Backend notes |
|---|---|---|
| `GET /pipelines/artifacts/details` | EXTEND existing: optional file param to preview one file inside a folder artifact | artifact_files.describe(path, file=None): resolve root/file, reject anything outside root (realpath check), reuse _preview. Also add 'mirrored': bool (local artifact also in the object store, from core/platform/storage) for 'copy in object store'. |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /pipelines/artifacts/summary` | Counts per category for the group list (avoids listing every artifact to count) | ArtifactCategoryCounts | GROUP BY category over RunArtifact joined with PipelineStep/PipelineRun in run_store.artifacts; category via _output_kind. Optional: frontend can count client-side from GET /pipelines/artifacts if limit suffices. |

**Open questions**

- Kind label 'Model (optimized, int8)' needs the optimization format; add 'detail' to GET /pipelines/artifacts rows (from optimization.json) or derive from step_type + step config on the client?
- Artifacts are listed by output path today; is 'card.md' / 'evaluation.json' inside a model folder expected to be written by the platform (model card, evaluation copy)? Ties to ModelCard and Evaluation.

### ModelCard

Model card of a version: editable narrative sections, training data summary, metrics by slice, key facts, usage snippet; export as PDF and links to lineage and the evaluation report.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /models/{model_name}/versions/{version}` | (new, Models screen) stage badge, evaluation_report_id for 'Full evaluation report', model_uri for 'View lineage' (GET /pipelines/lineage) |
| `GET /evaluation/reports/{report_id}` | (new, Evaluation screen) slices[] for 'Metrics by slice' |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /models/{model_name}/versions/{version}/card` | Model card: editable sections plus generated facts and slice metrics | ModelCard | Stored per version in the registry (markdown per section, card.md also written into the model folder so it travels with the artifact and the server image). Generated parts: facts from registry + graph_runtime (parameters, input spec, classes), size from the artifact, training run and device from the run snapshot, serving from deployments; training_data from the dataset details (GET /datasets/{id}/details) and split from the training config; slices copied from the version's evaluation report. |
| `PUT /models/{model_name}/versions/{version}/card` | Save the editable sections (Edit) | ModelCard | Records updated_by (auth identity) and updated_at. Auth: write action. Sections limited to the known keys. |
| `GET /models/{model_name}/versions/{version}/card.pdf` | Export PDF | null (application/pdf body) | Same renderer as the evaluation report PDF (open question there). |

**Open questions**

- Usage snippet uses an SDK (modelwright-sdk, Model.load) that does not exist yet; show the HTTP snippet from the deployment instead until it does?
- Owner: the registered model's creator, or an editable field?
- Slice 'Status' needs targets per metric; where are targets set (model card, evaluation config)?

### Rollout

Staged rollout of a new model version onto an existing deployment: strategy, traffic split, stage plan, guardrails with automatic rollback, side-by-side latency and error comparison; pause, roll back or promote to the next stage.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /deployment/deployments/{deployment_id}` | (new, Deployments screen) deployment header and current model version; 'Roll out v4...' starts here |
| `GET /models/{model_name}` | (new, Models screen) candidate versions to roll out |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `POST /deployment/deployments/{deployment_id}/rollouts` | Start a rollout of a candidate version onto the deployment | Rollout (202) | New core/features/deployment/rollout.py. Needs a traffic router in front of the replicas (new: a small proxy container or nginx/Envoy config, or Kubernetes weights) that splits by percentage (canary), by sticky header/user (A/B) or switches all at once (blue-green), and logs per-version latency/status. Deploys the candidate image as extra containers via the existing deployer, then a background task advances stages after soak time when guardrails pass, and rolls back automatically on failure. Strategies listed from a config model so the UI renders them from the backend. Auth: deploy action. 409 if a rollout is already active. |
| `GET /deployment/deployments/{deployment_id}/rollouts` | Rollouts of a deployment, newest first (current one first) | Page[RolloutSummary] | Persist rollouts in the run store with project_id. |
| `GET /rollouts/{rollout_id}` | One rollout: split, stages, guardrails, comparison tiles | Rollout | Guardrail values from the router's per-version metrics; agreement from shadow/duplicated requests or comparing predictions on the same inputs (open question). |
| `GET /rollouts/{rollout_id}/metrics` | Per-version latency series since the rollout started | RolloutSeries | From the router's per-version request log, bucketed. |
| `POST /rollouts/{rollout_id}/{action}` | Control: pause \| resume \| promote (advance to next stage now) \| rollback | Rollout | rollback returns all traffic to the baseline and stops candidate containers; promote at the last stage completes the rollout and marks the candidate version production in the registry (PATCH semantics of the Models screen). 400 for an action invalid in the current state. |

**Open questions**

- Rollout needs a traffic router that does not exist (Docker replicas are independent ports today). Is the router in scope now, or should this screen ship disabled/'coming soon' until it is?
- 'Accuracy on labelled feedback' requires a feedback API for labelling live requests (not shown on any screen in this group). Defer that guardrail?
- 'the team is notified': which channel (Notifications screen in another group)?
- Rollout paths: top-level /rollouts/{id} (proposed) vs nested under the deployment; nested only for create/list.

## Workspace and admin

Contract module: `api/planned/admin.py`.

### Compute

Workspace view of the machines that run steps, their live and 24 h utilisation, this month's compute cost per project and the cross-project job queue with memory reservations.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /system/metrics` | Local mode only, as the data source behind GET /compute/machines for the API host: cpu_percent, memory.percent, gpu.devices[] (utilization_percent, memory_used_gb, memory_total_gb). The screen itself calls /compute/machines. |
| `GET /settings/catalog` | execution section, ORCHESTRATION_BACKEND value: which executor is active (also returned in ComputeBackend.state, so the screen does not need this call). |
| `GET /jobs/{job_id}` | Opening a queue row's job (status, progress, control). |

**New (implemented)**: `GET /compute/backends`, `/compute/machines`, `/compute/utilization` and `/compute/queue`
are served by `api/routes/compute.py` from `core/pipeline/compute/` (platform admins; `/compute/` is workspace-wide).
Machines: the API host in local mode (psutil and `execution/gpus`), else the shared-memory workers' heartbeats grouped
by machine (workers now send their hardware and usage; `lost` after 60 s without one). Utilisation: a lifespan task
samples every online machine every 5 minutes into `machine_samples` (migration 0012), kept 62 days. Queue: running,
paused and pending steps of the orchestrator's live runs in every project, with `node_requirements` memory; the
`waiting_for_memory` state is never reported because the executor fails a step that does not fit (ISS-0083).

**New (implemented, 2026-12-19)**: `GET /compute/costs` and `POST /compute/machines/registrations`.

- Costs (`core/pipeline/compute/costs.py`, no table): a step's GPU-hours are its wall-clock time inside the month when its type
  runs a model (training, fine-tuning, evaluation, optimization, batch inference, graph training) and some machine
  reported a GPU in the utilisation samples taken while it ran (window widened by one 5-minute sampling interval).
  One GPU per step. Amount = GPU-hours × `COMPUTE_GPU_HOUR_RATE` in `COMPUTE_CURRENCY`; `budget` is
  `COMPUTE_MONTHLY_BUDGET` (0 = none, returned as null). The three settings are in the Settings catalog (Compute,
  "Cost tracking"). `month` must be `YYYY-MM` (422 otherwise); runs of every project are read with
  `RunStore.runs_between`. Limits: ISS-0185.
- Registration (`core/pipeline/compute/registration.py`, `registration_store.py`, `join.py`; table `machine_registrations`,
  migration 0018): 409 in local mode. A `mwj_` token valid 60 minutes is stored as its SHA-256 and shown once in the
  command (`REDIS_URL` with the password masked, `MW_JOIN_TOKEN=…`, the `pipeline-worker` runner). A worker started
  with `MW_JOIN_TOKEN` puts the hash in its heartbeat and takes no task until the API's redeemer (a lifespan task in
  shared-memory mode, every 2 s) has redeemed it once (marking `used_at` and `machine_id`) and written the verdict to
  the shared namespace `compute-join`; refused or unanswered within 120 s, the worker stops. Audit event
  `machine_registered`. Limits: ISS-0186.

**New (implemented, 2026-12-21, D23 phase 2)**: compute nodes and their worker plans, all platform-admin only and
audited: `GET /compute/runtimes`, `GET/POST /compute/nodes`, `GET /compute/nodes/discovered`,
`GET/PATCH/DELETE /compute/nodes/{id}`, `PUT /compute/nodes/{id}/units` (422 with `{message, problems}` when the plan
breaks D23 §4.3), `POST /compute/nodes/{id}/units/{name}/actions` (`restart`, `stop_now`, `drain`, `start`) and
`POST /compute/machines/reachability` (Redis, its exposure, an artifact-store round trip, shared data). Nodes need
`ORCHESTRATION_BACKEND=shared_memory` (409 otherwise); `POST /compute/nodes` with `kind: local` and no id adds this
machine and starts its agent. `GET /compute/queue` entries gain `pool`, `unit_id` and `waiting_reason`; run steps gain
`ran_on`. Models in `api/schemas/compute.py`; logic in `core/pipeline/compute/node_admin.py`, `reachability.py`.
D23 phase 3 adds `project_ids` to each unit of a plan (reserved for those projects; empty = any) and makes the default
quotas and `COMPUTE_FAIR_SHARE_HOURS` editable through `PATCH /settings/runtime`.

**New (implemented, 2026-12-29, [D28](d28-machine-detail.md))**: one machine. `GET /compute/machines/{machine_id}`
(`MachineDetail`: its Machines row, node, workers with stale heartbeats marked, live steps, its agent's reachability
checks and the last 24 h's step counts; 404 when no heartbeat, node, agent or stored step names it) and
`GET /compute/machines/{machine_id}/steps?status=&since=&until=&limit=&cursor=` (`MachineStepPage`, keyset pages).
`GET /compute/utilization` takes `machine_id`; `GET /compute/queue` entries gain `placed_units` and `started_at`;
`GET /compute/nodes/{id}` and `GET /compute/nodes/discovered` gain `checks_at`, and discovered machines their `checks`.
These two machine routes are open to project members too (D28 §7): `MachineDetail.read_only` is then true, and the
page and history hold only their projects' steps (404 for a machine none of them ran on). The Machines panel of the
Compute screen is a compact list of links to these pages.
`GET /compute/machines/{machine_id}/workers/{unit}/log?lines=` (`WorkerLogTail`, admins, audited
`machine_log_viewed`) returns the end of a worker's log read by the machine's node agent (D28 §9); `MachineWorker.log`
says which workers offer it.

**Endpoints**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /compute/backends` | Executors the platform knows, which one is active and which are planned (header line and 'Ray cluster backend · coming soon'). | list[ComputeBackend] | New core/pipeline/compute module. 'local' and 'shared_memory' from Settings.ORCHESTRATION_BACKEND (Literal in core/platform/config.py); planned backends in a PLANNED_BACKENDS list, like deployment PLANNED_TARGETS. Admin only (auth.require(principal,'admin')). |
| `GET /compute/machines` | Machines that can run steps, with hardware, heartbeat state and current utilisation. `local` marks the server's own machine, which needs no registration (`registered` null) unless `COMPUTE_REQUIRE_REGISTRATION` is on. | list[Machine] | local: one Machine for the API host from psutil + core/pipeline/execution/gpus.gpu_devices(). shared_memory: group SharedMemoryStore.list_worker_heartbeats() by machine_id; status 'lost' from stale_worker_ids(heartbeat_timeout_seconds). Workers must add hardware and usage to WorkerHeartbeat.metadata (new; runner.py / worker.py). Admin only. |
| `POST /compute/machines/registrations` | 'Register Machine…': returns the command a new machine runs to join the shared worker queue. | MachineRegistration (201) | Builds the `python -m backend.core.pipeline.engine.orchestration.runner pipeline-worker` command with REDIS_URL (credentials masked; mask_url_credentials in core/platform/settings_catalog.py) and a new short-lived join token. 409 when ORCHESTRATION_BACKEND=local. Admin only; write an audit event. |
| `GET /compute/utilization` | Per-machine utilisation time series for the chart. | list[MachineUtilizationSeries] | New sampler (background task in the lifespan, plus the worker heartbeats) stores one sample per machine every 5 min in the run store (new table + Alembic revision in core/platform/database/migrations/), with 7-day retention. Machines with no GPU are left out for metric=gpu. |
| `GET /compute/costs` | This month's compute cost by project, against the workspace budget. | ComputeCostReport | Implemented (2026-12-19, `core/pipeline/compute/costs.py`): GPU-hours of model steps from run step times and GPU utilisation samples, × one rate (`COMPUTE_GPU_HOUR_RATE`, `COMPUTE_CURRENCY`, `COMPUTE_MONTHLY_BUDGET` settings). Per-machine and electricity rates need the machine of each step (ISS-0185). 'basis' text comes from the backend. |
| `GET /compute/queue` | Steps that are running or waiting, across all projects, with the memory each one reserves. | list[QueueEntry] | From the orchestrator's live executions in every project (not just X-Project-Id; admin only) and scheduler.node_requirements() for reserved_memory_gb. 'waiting_for_memory' needs the scheduler to hold a step whose reservation does not fit; executor._fail_blocked_node fails it today. |

**Open questions**

- Should waiting steps wait for memory (as the mockup's 'Waiting for memory' state and footnote say) instead of failing at once (executor._fail_blocked_node)? This is a scheduler change, not just an API.
- Where do machine rates, the electricity rate and the monthly budget live: new .env settings (read-only in the settings catalog) or an editable store? Nothing on this screen edits them.
- Machine registration: is a join token needed, or is REDIS_URL access enough (today any process with Redis access can become a worker)?
- Lost machines: should there be a 'forget machine' action? The mockup shows none.

### Team

Manage workspace members and their roles, pending invites and API tokens, and show each member's GPU-hours use against their quota.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /auth/config` | auth_enabled; roles[] (id, description) fills the role dropdown and the footnote that explains roles; oidc.enabled → 'Single sign-on via OIDC · connected'. |
| `GET /auth/users` | Members table: id, name, email, role, disabled, last_seen_at ('Last active'). Admin only. Extended below with kind and usage. |
| `PATCH /auth/users/{user_id}` | Role dropdown: body {role}. Admins cannot demote themselves (400). |
| `POST /auth/users` | Adding a service account (no email), e.g. ci-bot: {name, role, email: null}. |
| `GET /auth/tokens?all_users=true` | API tokens table: name, prefix (shown as 'lft_…8f2a'), role (the 'Scope' column), created_at, last_used_at, state (hide revoked/expired or show them greyed), user_id. |
| `POST /auth/tokens` | 'New Token…': {name, role, expires_days, user_id}; the response's token is shown once. |
| `DELETE /auth/tokens/{token_id}` | Revoke. |

**Extends**

| Endpoint | Change | Backend notes |
|---|---|---|
| `GET /auth/users` | EXTEND the existing response: each user also gets kind, gpu_hours_month and gpu_quota_hours (TeamMember). | identity.user_dict gains kind ('service_account' when created without email by an admin; new column or derived) and the usage fields from the same accounting as GET /compute/costs (core/pipeline/compute). Existing callers keep working (fields only added). |

**New (implemented)**: invites are served by `api/routes/auth.py` from the identity store (table `invites`,
migration 0012); admins only. The create and resend responses carry `accept_url` once, and email it when a mail server
is set (`SMTP_HOST`, `core/platform/mail.py`): `emailed` is true, false with `email_error`, or null when email is not
set up. The screen shows the link to copy in every case. It opens the UI's `/invite` page (`pages/AcceptInvite.jsx`) on the address the admin's
browser is on, with the one-time token in the fragment; the page sends it to the open `POST /auth/invites/accept` with a name,
which creates a local user with the invited role and email and returns their first API token. Resend issues a new
token (the old link stops working); invites last 14 days. Gaps: ISS-0082.

**Endpoints**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /auth/invites` | Pending invites. | list[Invite] | New invites table in the identity store (Alembic revision, core/platform/database/migrations/). Admin only (path is under /auth/, so auth.action_for already treats writes as admin). |
| `POST /auth/invites` | 'Invite…': invite an email address with a role. | Invite (201) | Stores the invite; on first OIDC sign-in with a matching verified email (identity.upsert path) the user gets the invited role and the invite is marked accepted. Without OIDC, accept_url carries a one-time token that creates a local user and returns an API token. 409 if a user with that email exists. Audit event. |
| `POST /auth/invites/{invite_id}/resend` | Resend an invite (new token, new sent_at). | Invite | Rotates the invite token. Emails it like the first. |
| `DELETE /auth/invites/{invite_id}` | Cancel an invite. |  (204) | Deletes or marks cancelled; the accept link stops working. |

**Open questions**

- The mockup's roles are Owner / Editor / Viewer; the backend has viewer / developer / maintainer / admin. The UI should show the backend roles from GET /auth/config; confirm the mockup labels are only illustrative.
- Is this screen about platform users (GET /auth/users) or members of the current project (GET /projects/{id}/members)? This contract assumes platform users, since the screen sits under 'Workspace settings'.
- Where are GPU quotas set? The mockup shows usage against a quota but no editor; PATCH /auth/users could accept gpu_quota_hours.

### Secrets

Store write-only, encrypted secrets for the current project, limit which stages may read them, rotate them and see recent reads and denials.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /projects` | Current project name in the header ('4 secrets in Vision experiments'): match id from X-Project-Id. |
| `GET /pipelines/stages` | Options for 'Stages that may use it' (stage id and label); no stage list is hardcoded in the frontend. |
| `GET /pipelines/executions` | Choosing the run when the scope is 'Single run'. |

**New (implemented)**: served by `api/routes/secrets.py` from `core/tenancy/secrets/` (tables `secrets` and `secret_uses`,
migration 0012). Values are sealed with AES-256-GCM envelope encryption (a data key per value, wrapped by
`SECRETS_KEY`, or a 0600 key file under `var/keys` when that is empty), bound to project and name, and never returned
or logged. Maintainers and above list and change secrets (`/secrets` writes map to the maintainer role in
`auth.action_for`). One rotation policy for all secrets: `SECRET_ROTATION_DAYS` (0 = none). Use log: a step whose
settings contain `secret://NAME` resolves it when it starts (`core/tenancy/secrets/runtime.with_secrets`, around every stage
handler, next to `with_artifacts`); the read, or the denial for another stage or run, is recorded, and a denial fails
the step. Stage code reads a value with `step_secret(name)`. The stages that read or publish Hub repositories, cloud deployments
and text generators take such a reference.

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /secrets` | Secrets of the project in X-Project-Id, metadata only (never values). | list[Secret] | New core/tenancy/secrets module: secrets table in the run store (Alembic revision), project_id column filtered by auth.current_project; values encrypted (envelope encryption, key from a new SECRETS_KEY env setting, d17 §8). Readable by maintainers and above. |
| `POST /secrets` | 'Add secret': name, value, scope, stages. | Secret (201) | Name is unique per project (409 if taken) and must match ^[A-Z][A-Z0-9_]*$. The value is never returned. Add /secrets to auth.action_for so writes need maintainer or above (d17 §9). Audit event 'secret_created'. |
| `PATCH /secrets/{name}` | 'Edit': change scope or allowed stages (not the value). | Secret | Audit event 'secret_updated'. |
| `POST /secrets/{name}/rotate` | 'Rotate…': replace the value and reset the rotation clock. | Secret | Sets rotated_at; audit event 'secret_rotated'. |
| `DELETE /secrets/{name}` | Delete a secret (from the Edit dialog). |  (204) | Audit event 'secret_deleted'. |
| `GET /secrets/usage` | 'Recent use': reads by runs and denied attempts, newest first. | Page[SecretUseEvent] | Written when a step resolves a secret at start (new hook next to resolve_job_inputs in the handler path; mounts values as files, d17 §8) and when a stage outside 'stages' asks (outcome denied). Log masking of known values goes in core/platform/logging_config.py. |

**Open questions**

- Who may manage secrets? The mockup says owners; d17 §9 says maintainers. The contract assumes maintainer and above write, developers see names only (or nothing).
- Where does the rotation policy come from: one platform setting (e.g. SECRET_ROTATION_DAYS in .env) or per secret? The mockup shows one policy ('every 180 days').
- Platform secrets in backend/.env (S3_SECRET_ACCESS_KEY, DEPLOY_RUNNER_TOKEN) stay in the settings catalog. Should this screen list only project secrets? The mockup's example mixes them.

### Plugins

Install plugin packages, see what each one provides and whether it is compatible, and enable or disable them so their components and stages appear in the palette and stage catalog.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /model-studio/components` | Not called by this screen; enabled 'component' plugins must appear in it (backend change). |
| `GET /pipelines/stages` | Not called by this screen; enabled 'stage', 'connector', 'metric' and 'deployment target' plugins must appear in it (backend change). |
| `GET /jobs/{job_id}` | Progress of an install started with POST /plugins. |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /plugins` | Installed plugins, the platform plugin API version and the plugin kinds (the filter tabs). | PluginCatalog | New core/plugins module (d18 §6). The control plane reads only stored manifests (JSON), never imports plugin code (d17 §10). Kinds come from a backend list, not the frontend. |
| `POST /plugins` | 'Install from Package…': a package name, wheel URL or git URL. | JobAccepted (202) | New job type plugin_install: installs in a sandbox container, reads entry points (group 'modelwright.plugins'), runs plugin self-tests, stores manifests, digests and requested permissions. Admin only; audit event 'plugin_installed'. The plugin starts disabled. |
| `DELETE /plugins/{plugin_id}` | Uninstall a plugin: unloaded, off the list, its approvals forgotten. | 204 | 404 unknown; 409 while a loaded plugin requires it. The folder of one installed from the screen is deleted; one in the server's image is marked `removed` in `state.json`, and `POST /plugins/available/{name}/install` or `POST /plugins` brings it back without a download. Changes of plugins are audited (`plugin_installed`, `plugin_changed`, `plugin_uninstalled`). |
| `POST /plugins/{plugin_id}/update` | Replace the copy of a plugin installed from the screen with the platform's own code. | Plugin (202) | 404 unknown; 409 when it is up to date, part of the server's image, or cannot be installed here. Runs in the background; `update` of `GET /plugins` is set while the copy differs from the platform's sources (compared file by file) and says how the update goes. Running workers load the new copy at their next step that needs a plugin. Admin only; audit event. |
| `PATCH /plugins/{plugin_id}` | Enable or disable a plugin, and approve the permissions its manifest asks for. | Plugin | 409 if incompatible, or if enabling while a requested permission is not approved. Enabling adds its items to the component catalog and stage catalog. Admin only; audit event. |

**Open questions**

- There is no plugin system today (01-audit: 'Plugin/component system: Not met'). Is this screen in scope before the sandbox (d17 §4) exists? Without it, installing code is remote code execution.
- Uninstall and upgrade are not in the mockup. Leave them out for now?
- Are the icon initials and colours derived in the frontend from the name (as in the mockup), or should the manifest supply an icon?

### Settings

View of the platform configuration that takes effect (set in backend/.env), grouped into sections, with detected hardware next to the execution settings. A small allow-list of settings is editable by admins (see "Editable runtime settings" below).

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /settings/catalog` | Already built (feat/settings-catalog): list[SettingSection{id,label,icon,description,groups[{title,description,fields[{key,label,type,value,help}]}]}]. The tabs (General, Execution, Storage, Data, Security, Deployment) are sections; 'Run steps on' = ORCHESTRATION_BACKEND, 'Parallel steps' = PIPELINE_WORKERS. Read-only; secrets come as set/not set. Admin only. |
| `GET /system/resources` | Hardware next to the Execution section: memory.total_gb and memory.available_gb ('Memory for runs'), gpu.available and gpu.count ('Accelerators'). |
| `GET /system/info` | cpu_count, cuda_available, cuda_version for the 'Accelerators' line ('No GPU found · CPU (8 cores)'). |

**Editable runtime settings (implemented, `feat/editable-runtime-settings`)**

| Endpoint | Purpose | Response | Notes |
|---|---|---|---|
| `PATCH /settings/runtime` | Save the fields the catalog marks `editable` | list[SettingSection] (the updated catalog) | Body `RuntimeSettingsPatch` (`api/schemas/settings.py`; fields and limits from `RuntimeSettingsUpdate` in `core/platform/runtime_settings.py`): `PIPELINE_WORKERS` (1–64), `MAX_UPLOAD_MB` (1–102400), `SCRAPER_MAX_REQUESTS_PER_SECOND` (0.1–20). Any other key, a value out of range or an empty body is 422 with the field in `loc`. Admin only (`/settings` prefix in `auth.action_for`, plus `auth.require`); audited as `settings_changed` on resource type `setting` with before/after. Values are saved in `USER_CONFIG_PATH/runtime_settings.json` (`var/config/`), override backend/.env, are applied at process start (`config.py`) and at once when saved: the job-worker pool is resized, the upload limit is read per upload, the scraper ceiling per HTTP client (shared workers read it when they start). Nothing writes .env or the process environment (ISS-0022). |

`SettingField` gains `editable`, `min`, `max`, `step`, `requires_restart` (false for all three today) and `overridden`
(the value comes from the saved file). The screen renders an input for editable numbers with the range, Save and
Discard, and the 422 messages under each field.

**Open questions**

- The mockup shows editable radios and selects. Most of the catalog is read-only by design (values come from backend/.env and take effect after a restart). Should the UI show them as read-only text with the variable name, as built? This contract assumes yes.
- 'When a worker disappears' (retry from checkpoint / notify) and 'Keep checkpoints: last N per run' are not real settings: worker-loss recovery and checkpoint retention do not exist (01-audit F, G). Following the 'only real settings' decision, they are left out until implemented.
- Apple Metal (MPS) is not detected by core/pipeline/execution/gpus.py, so 'Accelerators' can report only CUDA/NVML devices and the CPU.
- The mockup's 'Memory for runs: 24 GB of 32 GB' suggests a memory cap for runs. No such setting exists; the scheduler uses free memory. Show total and available memory instead?

### AuditLog

Append-only, filterable list of who changed what (projects, models, deployments, access, secrets), with details and CSV export.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /auth/users` | Options of the 'Person' filter (id, name). Admin only, like the audit log. |

**New (implemented)**: served by `api/routes/audit.py` from `core/tenancy/audit/` (table `audit_events`, migration 0012).
The auth middleware records every write listed in `core/tenancy/audit/events.RULES` with its outcome (`denied` for a 403,
`failed` for other errors), the caller, IP, client (User-Agent) and request id (`X-Request-Id` or generated); routes
add labels, summaries and before/after changes with `audit.events.annotate`. `/audit/` is workspace-wide (not
project-scoped) and platform admins only. Facets list only the actions recorded today; retention
(`AUDIT_RETENTION_DAYS`, default 365) removes older events when the store starts. Gaps: ISS-0080.

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /audit/facets` | What the filters offer and the retention period: action types, resource types and their labels. | AuditFacets | Static lists from a new core/tenancy/audit module (the AuditAction and AuditResourceType enums) plus retention_days from a new AUDIT_RETENTION_DAYS setting. Admin only. |
| `GET /audit/events` | Audit events, newest first, filtered. | AuditEventPage | New append-only audit_events table in the run store (Alembic revision; no UPDATE/DELETE path in code). Writes come from a core/tenancy/audit.record() helper called from the routes and handlers that perform the d17 §13 actions, with IP and client taken from the request (User-Agent → web / CLI x / SDK x). Workspace-wide; admin only (add /audit to auth.action_for or call auth.require). Secret values are never logged. |
| `GET /audit/events/{event_id}` | 'Details' of one event: request id and the before/after change. | AuditEventDetail | Same table; the details column is JSON. |
| `GET /audit/events/export` | 'Export CSV' of every event that matches the same filters (no paging). | text/csv file (Content-Disposition: attachment) | StreamingResponse; columns: at, actor, action, resource_type, resource_label, summary, project_id, ip, client, outcome. Admin only. |

**Open questions**

- 'Previous' with cursor paging: the frontend keeps the cursors of earlier pages. Is that acceptable, or should the API also return prev_cursor?
- Can admins of one project see that project's audit events, or is the log for platform admins only? The contract assumes platform admins only, with an optional project_id filter.
- Should an external sink (SIEM, WORM bucket, d17 §13) be part of the first version?

### ApiSdk

Show how to drive the current project from the Python SDK, the CLI and plain HTTP: project id, base URL, ready-to-copy snippets and a link to the OpenAPI docs.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /projects` | Project id and name for the 'Project id' row (the project in X-Project-Id). Also returned in SdkInfo, so optional. |
| `GET /openapi.json` | The 'OpenAPI Docs' link (FastAPI; /docs is served only when DEBUG is on, see main.py). The link itself comes from SdkInfo.docs_url. |

**New (implemented)**: `GET /sdk` is served by `api/routes/sdk.py`. Base and OpenAPI URLs come from the request
(honouring `X-Forwarded-Proto` / `X-Forwarded-Host`), `docs_url` only when the app serves `/docs` (DEBUG), the token
variable is `MW_TOKEN`. Only the REST client is listed, with curl snippets for the project (its latest run when there
is one): the Python SDK and the CLI do not exist yet (ISS-0084).

**Endpoints**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /sdk` | Connection details and code snippets for the project in X-Project-Id, per client (Python SDK, CLI, REST). | SdkInfo | New route. base_url from the request (honouring X-Forwarded-* from a proxy) + settings.API_V1_PREFIX; docs_url only when DEBUG; sdk and CLI names and versions from the SDK package metadata (importlib.metadata) or None if not installed. Snippets are templates in the backend, filled with the project's id and, where present, a real pipeline and model name (else a placeholder). Any authenticated user (read). |

**Open questions**

- The Python SDK (modelwright-sdk) and the mw CLI do not exist yet. Until they do, should the screen show only the REST tab (clients with version None hidden)?
- The mockup uses NF_TOKEN and 'nf_' token prefixes; stored tokens start with 'lft_'. Which env var name and prefix does the SDK use? token_env_var comes from the backend so the screen follows whatever is chosen.
- Should OpenAPI docs be reachable outside DEBUG for signed-in users, so the 'OpenAPI Docs' link works in production?

### Bundle

Export the current project (graphs, recipes, dataset versions, run records, models, notes) as one signed .mwbundle file, or import one after previewing new items, version differences and name clashes.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /model-graphs/{graph_id}/export` | Not called by the screen; the export job reuses it for each model graph. |
| `GET /jobs/{job_id}` | Progress of export and import jobs (status, progress, message). |
| `GET /projects` | Project name in the subtitle and the target project choice on import. |

**New (implemented)**: the four export routes are served by `api/routes/bundles.py` from `core/features/bundles/`. A bundle is
a zip with `manifest.json` (every item's files and SHA-256), `signature.json` (HMAC-SHA256 of the manifest, key
derived from `SECRETS_KEY` or its key file) and the items: model graphs (working copy and metadata), dataset uploads
(metadata only by default, or the files) and run records (stored snapshots). Builds run on a thread pool and are
kept under `var/bundles/<export_id>/`, visible only in their project; `job_id` is the export id (follow it with
`GET /bundles/exports/{id}`). Recipes, models and comments are not bundled (ISS-0085).

**New (implemented, 2026-12-19)**: import (`core/features/bundles/`: `archive.py` reads and checks, `compare.py` previews,
`importer.py` applies, `imports.py` runs it, `import_store.py` keeps `bundle_imports`, migration 0018).

- `POST /bundles/imports` (multipart `file`) streams the upload to `var/bundles/imports/<import_id>/` with a cap of
  4 × `MAX_UPLOAD_MB`. The archive is never extracted as a whole: entry count, unpacked size, links and paths are
  checked, the manifest is validated (every file inside its item's folder, a `record.json` per item), the signature is
  checked against this platform's key and every file's SHA-256 is recomputed. A file that is not a readable bundle is
  refused (422) and nothing is kept. Each item is compared with the project: `identical` (same graph revision, same
  dataset files, same run record), `exists_other_version` (a graph with that id or whose history holds the revision, a
  dataset of that name and kind, the run changed), `name_clash` (an unrelated graph of that name, a dataset of another
  kind, a run id used in another project; default resolution `rename`), else `new`. The upload is kept 24 hours;
  expired imports are removed at the next upload.
- `POST /bundles/imports/{id}/apply` is refused (409) unless the import is `previewed`, unexpired and both checks
  hold; unknown item keys are 422. The job (`job_type` `bundle_import`, in the Jobs list through the run store's job
  table, progress per item) runs on a thread with its own event loop. keep = keep what the project has and import only
  `new` items; replace = new revision of the existing graph, next version of the dataset name, or overwrite the run
  record (refused for a clash); rename = import under `rename_to` or `<name>-imported` (a run gets a new id and the
  next run number). A dataset carried as metadata only has no files and is skipped with that note. A failing item is
  counted and reported in the job summary; the others still apply. Audit event `bundle_imported`. Limits: ISS-0187,
  ISS-0188.

**Endpoints**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /bundles/export-preview` | What an export of the current project would contain: groups, items, sizes, per-item options and the default file name. | BundleExportPreview | New core/features/bundles module. Lists the project's model graphs (core/engines/model_studio graph store), recipes, dataset versions (core/engines/datasets), run records (run store), models (artifact store) and comments, with sizes from the artifact store. Secrets are always excluded and reported in excluded[]. |
| `POST /bundles/exports` | 'Export…': build the bundle with the chosen items and options. | BundleExportAccepted (202) | New job type bundle_export, runs off the event loop and reports progress. Writes a zip-style archive with manifest.json (SHA-256 for every item), signed with a platform key (new BUNDLE_SIGNING_KEY setting). Audit event 'bundle_exported'. |
| `GET /bundles/exports/{export_id}` | An export's state and, once ready, its file details. | BundleExport | Bundle files are stored under var/ (or the artifact store) and filtered by project_id. |
| `GET /bundles/exports/{export_id}/download` | Download the .mwbundle file. | application/octet-stream file | FileResponse / artifact-store presigned URL redirect. |
| `POST /bundles/imports` | 'Import': upload a bundle and get the preview (signature check plus new, other-version and clashing items). | BundleImportPreview (201) | Streams the upload with the size cap and safe unzip from core/engines/datasets; verifies the signature and every SHA-256; compares items with the current project's. Nothing is written into the project yet. |
| `POST /bundles/imports/{import_id}/apply` | Apply the import with a keep, replace or rename choice for each item. | JobAccepted (202) | New job type bundle_import; creates items in the X-Project-Id project. Audit event 'bundle_imported'. |

**Open questions**

- Model and dataset versioning and a model registry are missing (01-audit G, H). What do 'dataset version' and 'model' mean in a bundle until they exist: the dataset upload and the stored model folder?
- Training recipes are not a separate entity today (d03 E1 'Partial'). Should the group be left out until they are?
- Signing key: a single platform key (export and import on the same platform) or per-user keys so another machine can verify who signed?
- 'Share…' and 'Run Pipeline' in the header belong to other screens and are not covered here.

### Classroom

Instructor view of a course project: an assignment with its starter bundle, due date and per-student GPU quota, each student's status, quota use and result, and a ranking of final validation loss against the baseline.

**Uses today**

| Endpoint | What the screen uses |
|---|---|
| `GET /projects/{project_id}/members` | Students tab: the course roster (user_id, name, email, role). |
| `PUT /projects/{project_id}/members/{user_id}` | Adding a student to the course (role viewer or developer). |
| `GET /pipelines/executions` | 'Compare All Runs' opens the Runs/Compare screen with the execution ids from AssignmentResult. |
| `POST /bundles/exports` | 'Publish Bundle…' first builds the bundle (Bundle screen contract), then publishes it with POST /classroom/bundles. |

**New (planned)**

| Endpoint | Purpose | Response | Backend notes |
|---|---|---|---|
| `GET /classroom` | The course in X-Project-Id: title, code, student count, the caller's role and the assignments (tabs). | Classroom | New core/classroom module; course data stored per project (new table, Alembic revision). 404 if the project is not a course. Instructors are project admins, students are the other members. |
| `GET /classroom/assignments/{assignment_id}` | An assignment with its brief, due date, starter bundle, quota, metric, baseline and status counts. | Assignment | Stats come from students' submissions (a submission = a run the student marks as submitted, or the latest completed run before the due date). best_value is the minimum (or maximum) of the metric over submitted runs. |
| `GET /classroom/assignments/{assignment_id}/students` | Students' progress, sorted. | StudentProgressPage | Joins members, runs in the project per student (job user_id in the run store; make sure pipeline runs set it to the signed-in user), GPU-hours accounting (same as /compute/costs) and the Model Studio validator's error count for the student's graph. |
| `GET /classroom/assignments/{assignment_id}/results` | Final metric of every submitted run, best first, for the chart. | list[AssignmentResult] | Final metrics come from the run store (step metrics of the training step). |
| `GET /classroom/bundles` | Bundles published to the course (Bundles tab). | list[ClassroomBundle] | Rows that point at BundleExport ids. |
| `POST /classroom/bundles` | 'Publish Bundle…': make a finished export available to the students. | ClassroomBundle (201) | Instructor only. The export must be 'ready' (409 otherwise). Students download it with GET /bundles/exports/{export_id}/download (allowed for course members). |

**Open questions**

- Is a course a project with course data attached (as assumed here), or a group of projects, one per student? Per-student isolation of runs argues for one project per student, with the course on top.
- How does a student submit: an explicit 'Submit' on a run (new endpoint on the student's side, not in this mockup) or the latest completed run before the due date?
- Creating and editing assignments, and sending reminders ('▲ reminder sent'), are not in this mockup. Which screen owns them?
- Per-student GPU quotas need the scheduler to enforce GPU-hour limits (d03 F10, missing). Until then, should the screen show use only?
- Jobs have a user_id field (run_store.JOB_RECORD_KEYS), but it is not clear that pipeline runs fill it with the signed-in user. That is needed to attribute runs to students and GPU hours to members.
