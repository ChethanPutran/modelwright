# D18: API and plugin architecture

Purpose: define the public API (REST resources, events, SDK, CLI), how today's `/api/v1` migrates to it, and the plugin system through which components, transforms, connectors, stages and other extensions are added.

Status: draft

Related: [01-audit.md](01-audit.md), [d06-high-level-architecture.md](d06-high-level-architecture.md), [d07-module-architecture.md](d07-module-architecture.md), [d09-graph-ir.md](d09-graph-ir.md) (MGIR, component and port types), [d10-visual-editor.md](d10-visual-editor.md) (schema-driven rendering), [d11-data-pipeline-architecture.md](d11-data-pipeline-architecture.md) (data nodes, connectors), [d12-codegen-and-sync.md](d12-codegen-and-sync.md), [d13-training-execution.md](d13-training-execution.md) (training programs), [d16-storage-and-experiments.md](d16-storage-and-experiments.md), [d17-security-and-isolation.md](d17-security-and-isolation.md) (auth, plugin trust levels).

## 1. Current API surface (verified)

`main.py` mounts eleven routers under `settings.API_V1_PREFIX = "/api/v1"`, plus a WebSocket router. The shape is **verb- and stage-oriented**, one router per pipeline stage, each with the same job lifecycle:

| Router prefix | Typical routes |
|---|---|
| `/data-collection` | `POST /add`, `POST /execute/{job_id}`, `GET /status/{job_id}`, `GET /progress/{job_id}`, `GET /jobs`, `GET /sources`, `POST /jobs/{job_id}/scrapers/{scraper_id}/{action}` |
| `/preprocessing` | `/add`, `/execute/{job_id}`, `POST /upload`, `/status`, `/jobs`, `/metrics/{job_id}`, `/supported-formats` |
| `/tokenization` | job lifecycle plus `POST /encode`, `POST /decode`, `/types` |
| `/training`, `/finetuning` | job lifecycle plus `/metrics/{job_id}`, `/logs/{job_id}`, `/strategies`, `/tasks`, `/configs` |
| `/evaluation`, `/optimization` | job lifecycle, `/types` |
| `/deployment` | job lifecycle, `/active`, `/targets`, `/frameworks`, `GET /containers`, `DELETE /containers/{deployment_id}` |
| `/pipelines` | `POST /execute`, `/add`, `/validate`, `/templates...`, `/executions/{id}/status|logs`, `POST /executions/{id}/{action}`, `POST /executions/{id}/nodes/{node_id}/{action}`, `PATCH /executions/{id}/nodes/{node_id}/settings`, **`GET /stages`** |
| `/settings` | settings CRUD, backups, `/env` (to be removed, see d17), `/modules/{name}` |
| (no prefix) | `/health`, `/system/*`, `/tasks/*`, `/jobs`, `POST /jobs/{job_id}/{action}`, WebSocket `/ws/{client_id}` |

Observations that shape the new design:

- **No authentication**; `user_id` is sent by the client in request bodies (e.g. `ExecutePipelineRequest.user_id`). Identity must come from the token instead ([d17](d17-security-and-isolation.md)).
- Actions are encoded in paths (`/{action}`) rather than as sub-resources; status is fetched by polling `/status/{job_id}` and also pushed over the WebSocket. Two WebSocket routers exist (`api/websocket.py` with prefix `/ws`, and `general.py` `/ws/{client_id}`).
- `GET /pipelines/stages` (`core/pipeline/engine/stage_catalog.py`) is the best idea in the current API: the backend serves each stage's form schema (`fields`, `advancedFields`, `type` in `text | number | select | multiselect | boolean | slider | artifact`, `options` with `disabled` for roadmap items, `produces` artifact kinds) and the frontend (`frontend/src/constants/pipelineStages.js`) renders forms from it. The plugin manifest below generalises exactly this.
- Stage handlers are registered in code (`handlers/registry.py`, `build_node_handlers()` maps `NodeType` values to handler instances); artifact kinds and input fields are hard-coded tables in `artifact_resolver.py` (`NODE_OUTPUTS`, `INPUT_FIELDS`). Adding a stage means editing four files. The plugin system replaces those tables with manifest data.

## 2. API design principles

1. **Resource-oriented REST** with nouns and standard methods; non-CRUD actions as explicit sub-resource POSTs (`:cancel` style or `/actions/cancel`).
2. **Project-scoped**: every resource lives under an organisation and project; authorisation is evaluated per project (d17).
3. **Versioned documents**: graphs, recipes and dataset definitions are immutable versions with a mutable "head/draft"; runs reference versions, never drafts.
4. **Long-running work is a Run** (or an Operation for short control tasks); clients never block on HTTP for training, imports or builds.
5. **One event stream** for everything that changes.
6. **Schema-first**: OpenAPI 3.1 generated from FastAPI/pydantic is the contract; SDKs and the frontend client are generated from it.
7. **Same API for UI, SDK, CLI**: the frontend has no private endpoints.

## 3. Resource model (`/api/v2`)

```mermaid
erDiagram
  ORGANIZATION ||--o{ PROJECT : has
  PROJECT ||--o{ DATASET : has
  DATASET ||--o{ DATASET_VERSION : versions
  PROJECT ||--o{ DATA_GRAPH : has
  DATA_GRAPH ||--o{ DATA_GRAPH_VERSION : versions
  PROJECT ||--o{ MODEL_GRAPH : has
  MODEL_GRAPH ||--o{ MODEL_GRAPH_VERSION : versions
  PROJECT ||--o{ RECIPE : has
  PROJECT ||--o{ WORKFLOW : has
  PROJECT ||--o{ RUN : has
  RUN ||--o{ ARTIFACT : produces
  RUN }o--|| RUN_SPEC : executes
  PROJECT ||--o{ MODEL : registers
  MODEL ||--o{ MODEL_VERSION : versions
  MODEL_VERSION ||--o{ DEPLOYMENT : deployed_as
  ORGANIZATION ||--o{ COMPUTE_POOL : owns
  ORGANIZATION ||--o{ COMPONENT : installs
```

| Resource | Path | Notes |
|---|---|---|
| Organisations, members | `/api/v2/orgs/{org}` | Roles, quotas, plugin allowlist |
| Projects | `/api/v2/projects/{project}` | Project id is globally unique; org implied |
| Datasets, versions | `/projects/{p}/datasets/{d}`, `/datasets/{d}/versions/{v}` | Version = manifest digest ([d11](d11-data-pipeline-architecture.md)); `/versions/{v}/samples?filter=&cursor=`, `/stats`, `/validation-report` |
| Uploads | `POST /projects/{p}/uploads` | Returns presigned multipart URLs; `POST /uploads/{u}:complete` |
| Data graphs | `/projects/{p}/data-graphs/{g}`, `/versions/{v}` | `POST /data-graphs/{g}:preview` (sample run), `:validate` |
| Model graphs | `/projects/{p}/model-graphs/{g}`, `/versions/{v}` | MGIR documents ([d09](d09-graph-ir.md)); `:validate` (shape/type check, returns diagnostics), `:codegen` (returns generated code or a project archive, [d12](d12-codegen-and-sync.md)), `:import` (from code or a checkpoint) |
| Components | `/components`, `/components/{kind}/{name}/versions/{v}` | Catalog of installed plugin items with manifests; filtered by kind |
| Recipes | `/projects/{p}/recipes/{r}` | Training recipe (optimizer, schedule, loss, precision, program) separate from architecture |
| Workflows | `/projects/{p}/workflows/{w}` | The generalised stage pipeline (build dataset → train → evaluate → deploy) |
| Runs | `/projects/{p}/runs/{run}` | Created from a RunSpec (what to run + where + resources). `:pause`, `:resume`, `:cancel`, `:retry`; `/runs/{run}/steps/{step}` for workflow steps (today's per-node controls); `/logs`, `/metrics`, `/events`, `/system-metrics` |
| Artifacts | `/projects/{p}/artifacts/{a}` | Typed outputs (checkpoint, report, exported model, dataset version ref); `GET .../download` returns a presigned URL |
| Models (registry) | `/projects/{p}/models/{m}/versions/{v}` | Stage/alias (`staging`, `production`), lineage; backed by MLflow behind an interface ([d16](d16-storage-and-experiments.md)) |
| Deployments | `/projects/{p}/deployments/{dep}` | Target, scaling, endpoint URL, keys; `:rollout`, `:rollback` |
| Compute | `/orgs/{org}/compute-pools/{pool}`, `/compute-pools/{pool}/nodes` | Discovered resources, availability, cost rates ([d14](d14-distributed-orchestration.md)) |
| Secrets | `/projects/{p}/secrets/{name}` | Write-only values (d17) |
| Plugins | `/orgs/{org}/plugins` | Installed packages, versions, trust level, granted permissions |

### 3.1 Conventions

- **IDs**: opaque, prefixed (`ds_…`, `run_…`) so they are recognisable in logs; human names are unique per project and resolvable (`?name=`).
- **Pagination**: cursor-based (`?page_size=&page_token=` → `next_page_token`), stable ordering by `(created_at, id)`. Offset pagination is avoided because runs and samples tables grow fast.
- **Filtering and sorting**: a small, documented filter grammar (`filter=status:running AND tag:baseline`) rather than ad-hoc query parameters per route.
- **Errors**: RFC 9457 problem details (`type`, `title`, `status`, `detail`, plus `errors[]` with `pointer` into the request document). Graph validation returns diagnostics with node/port ids so the editor can highlight them.
- **Concurrency**: `ETag` on drafts; `If-Match` on `PATCH` to stop two editors overwriting each other (real-time co-editing is a later concern, d10).
- **Idempotency**: `Idempotency-Key` header on `POST` that create runs or deployments so retries from flaky networks do not launch duplicates.
- **Long-running operations**: anything that may exceed ~1 s returns `202` with a Run or Operation resource (`{id, status, progress, result_ref, error}`), following the pattern of Google's AIP-151. Training, imports, codegen of large projects, image builds and deployments are Runs; quick control actions (pause a run) are synchronous.

### 3.2 Events

| Option | Pros | Cons |
|---|---|---|
| Polling | Simple; works everywhere | Latency and load; today's UI polls `/status/{job_id}` |
| **Server-Sent Events** | HTTP, auto-reconnect with `Last-Event-ID`, proxy-friendly, one-way fits most needs | One-way only; per-connection limits on HTTP/1.1 |
| WebSocket | Bidirectional; already used | Custom reconnect/resume, harder through proxies and auth |
| gRPC streaming | Efficient for SDKs | Not browser-native |

Recommendation: **SSE as the primary event API** (`GET /api/v2/projects/{p}/events?topics=run:run_123,dataset:ds_9&since=<event_id>`), backed by Redis Streams so that clients can resume from an event id. Event envelope: `{id, time, topic, type, resource, data}` with types like `run.status_changed`, `run.metric`, `run.log`, `step.progress`, `dataset.version_created`, `validation.completed`. Keep **one WebSocket endpoint** only for genuinely bidirectional features (collaborative editing presence, interactive debugging sessions). Metrics at high frequency are downsampled server-side for the live chart and fully queryable via `/runs/{id}/metrics`. The existing `ConnectionManager` subscription model (`subscribe:{job_id}`) maps onto topic subscriptions.

## 4. Migration from `/api/v1`

Keep `/api/v1` running unchanged while `/api/v2` is built beside it; the frontend moves screen by screen; v1 is removed once the pipeline builder runs on v2. Mapping:

| v1 | v2 |
|---|---|
| `POST /{stage}/add` + `POST /{stage}/execute/{job_id}` | `POST /projects/{p}/runs` with a RunSpec whose target is a single-step workflow (`{"workflow": {"steps": [{"type": "training", ...}]}}`) |
| `GET /{stage}/status/{job_id}`, `/progress/{job_id}` | `GET /runs/{run}` + SSE `run.*` events |
| `GET /{stage}/jobs` | `GET /projects/{p}/runs?filter=step_type:training` |
| `GET /{stage}/metrics/{job_id}`, `/logs/{job_id}` | `GET /runs/{run}/metrics`, `/runs/{run}/logs` |
| `POST /pipelines/execute`, `/pipelines/add` | `POST /workflows` (save) + `POST /runs` (execute a workflow version) |
| `POST /pipelines/executions/{id}/{action}` | `POST /runs/{run}:pause|:resume|:cancel` |
| `POST /pipelines/executions/{id}/nodes/{node}/{action}`, `PATCH .../settings` | `POST /runs/{run}/steps/{step}:pause…`, `PATCH /runs/{run}/steps/{step}` (pending steps only, as today) |
| `POST /data-collection/jobs/{id}/scrapers/{sid}/{action}` | `POST /runs/{run}/steps/{step}/sub-tasks/{sid}:pause…` (connector sub-tasks) |
| `GET /pipelines/stages` | `GET /components?kind=workflow_step` (manifests) |
| `GET /data-collection/sources`, `/tokenization/types`, `/optimization/types`, `/deployment/targets` | Option lists inside the relevant manifests, or `GET /components?kind=connector|deployment_target|…` |
| `POST /preprocessing/upload` | `POST /uploads` (presigned) + a data graph run |
| `POST /tokenization/encode|decode` | `POST /artifacts/{tokenizer}:encode` (synchronous, small payloads) |
| `GET /deployment/containers`, `DELETE /containers/{id}` | `GET /deployments`, `DELETE /deployments/{dep}` |
| `/system/*`, `/health` | `/compute-pools/{pool}/nodes`, `/healthz`, `/readyz` |
| `/settings/*` | `/orgs/{org}/settings`, `/projects/{p}/settings`; `/settings/env` removed |
| WebSocket `/ws/{client_id}` | SSE events (+ one WebSocket for collaboration) |

Implementation approach: v1 route handlers become thin adapters over the same service layer used by v2, so behaviour cannot drift. **Straightforward** per route, **Substantial engineering** overall because it comes with the Postgres-backed resource model (Phase 0, [d19](d19-mvp-and-roadmap.md)).

## 5. Python SDK and CLI

Code-first users are first-class (spec constraint 4). The SDK has two layers:

1. **Generated client** from OpenAPI (e.g. `openapi-python-client` or similar) for complete coverage.
2. **Hand-written ergonomic layer** on top:

```python
import platform_sdk as ps

client = ps.Client()                                   # token from env/keyring, project from config
proj = client.project("vision-demo")

ds = proj.datasets.upload("./pets", name="pets")       # resumable upload + schema inference
g = proj.model_graphs.from_module(MyNet(), example_inputs=(torch.randn(1, 3, 224, 224),))  # torch.fx import (d12)
recipe = proj.recipes.create(optimizer={"type": "adamw", "lr": 3e-4}, epochs=10, precision="bf16")
run = proj.runs.create(model=g.latest, dataset=ds.latest, recipe=recipe, compute={"gpus": 1})
for ev in run.events():                                # SSE
    print(ev.type, ev.data)
model = run.register_model("pets-classifier")
```

The SDK also provides local-first helpers that do not need a server: `ps.mgir.load()`, `ps.codegen.generate()`, `ps.data.open_dataset()` (the same library jobs use), so a notebook user can work offline and push later.

**CLI** (`platform`, built with Typer on the SDK): `login` (OIDC device flow), `project`, `data push/pull/ls/diff`, `graph validate/codegen/import`, `run submit/logs/watch/cancel`, `model ls/promote`, `deploy`, `plugin init/build/validate/publish`. Every CLI command has `--output json` for scripting. **Straightforward**.

### 5.1 MCP server (built 2026-12-26, ISS-0601)

`mcp-server/` (`modelwright-mcp`) offers the platform to assistants outside it over the Model Context Protocol.

- **A client, not a layer.** Each tool calls `/api/v1` through the SDK and never imports `backend`, so roles, projects and
  audit apply as for any other client. A missing call is added to the SDK.
- **Small surface.** Ten read tools, `start_pipeline` (saved pipelines only) and `control_run`. No delete, deploy, user,
  token, secret, settings, file or code tools: logs an assistant reads may try to instruct it, and it can then do no more
  than these tools allow.
- **Two tokens.** Clients send `MW_MCP_TOKEN`; the server holds `MW_TOKEN` for Modelwright and never forwards the caller's.
- **Stateless** Streamable HTTP on `127.0.0.1` with the library's `Host` check on. Calls run in threads with deadlines
  below the client's 30 seconds. A start that is not confirmed in time says to check `list_runs` before trying again.
- **Bounded answers** under 50 KB, typed, without server paths or step settings.
- **The built-in assistant does not use it** (`plugins/modelwright-assistant`). It runs in the API process with the signed-in
  user's project and role and sees the open draft; MCP would add a hop and replace the user by a service token.

## 6. Plugin architecture

### 6.1 Plugin kinds

| Kind | Provides | Runs where | Examples |
|---|---|---|---|
| `model_component` | Node type for model graphs: params, typed ports, shape rule, PyTorch implementation, codegen template | Shape rule: validation service; implementation: jobs | Custom attention, SSM block, GNN layer |
| `data_transform` | Data graph node (transform/filter/augment/validate) with schema rule and batch implementation | Jobs, preview workers | Image resize, PII redaction |
| `connector` | Source/sink of datasets ([d11](d11-data-pipeline-architecture.md) `Connector` protocol) | Jobs | S3, HF Hub, today's scrapers |
| `workflow_step` | Workflow node type with handler (generalises today's stages) | Jobs | Tokenization, optimization, a custom distillation step |
| `training_program` | Training loop/strategy taking model + data + recipe ([d13](d13-training-execution.md)) | Jobs | Supervised, GAN, diffusion, RL fine-tuning |
| `metric` | Metric computation with declared inputs | Jobs | mAP, BLEU, custom KPI |
| `loss` | Loss component (also a model component) | Jobs | Focal loss |
| `exporter` | Model export target | Jobs | ONNX, TorchScript, ExecuTorch |
| `deployment_target` | Deploy/undeploy/status for a target | Deployer service | Docker and Kubernetes (built in), cloud endpoints (`plugins/modelwright-cloud`) |
| `compute_provider` | Rent and give back GPU machines that join as workers | API process | Lambda Cloud, RunPod (`plugins/modelwright-cloud`); SSH hosts are built in |
| `visualizer` | Frontend widget for an artifact/sample type (later; JS bundle) | Browser (sandboxed iframe) | 3D point-cloud viewer |

### 6.2 Packaging, discovery and registration

Decision: how plugins are packaged and found.

| Option | Pros | Cons |
|---|---|---|
| **Python entry points** (`[project.entry-points."platform.plugins"]` in `pyproject.toml`, discovered via `importlib.metadata.entry_points(group=...)`) | Standard packaging, versioned on PyPI or private indexes, dependency resolution via pip/uv, no extra framework; used by pytest, Jupyter, many tools | Discovery requires the package installed in the environment; import of the module runs code |
| pluggy | Hook specification and calling conventions (pytest's system), good for "many plugins respond to an event" | Solves calling, not packaging (it uses entry points for discovery anyway); hook model fits less well than typed registries |
| stevedore | Entry-point manager with drivers/extensions patterns | Another dependency over plain entry points |
| Dynamic import from git URLs / uploaded files | Zero packaging effort for users | No versioning, no dependency resolution, supply-chain risk, hard to reproduce |
| Container-image plugins (OCI) | Total dependency isolation, language agnostic | Heavy for a single layer; slow iteration |

Recommendation: **Python packages with entry points plus a declarative manifest**, with two convenience paths on top:

- **Project-local components**: a user writes a custom layer in the editor's code panel; it is stored as a code blob in the project and wrapped in an auto-generated manifest. No packaging needed until they want to share it. This covers the spec's "create custom components and register them in the library".
- **OCI image plugins** for heavyweight kinds (simulators, deployment targets with big SDKs) where the manifest points at an image instead of a Python entry point.

**Implemented (2026-12-21, `core/features/plugins`).** The entry-point group is `modelwright.plugins` (this supersedes the
`platform.plugins` name above). The entry point names a module with `register(context)`; its manifest (validated by
`PluginManifest`: name, semver version, kinds, `plugin_api`, permissions, `requires`) is a `plugin.json` beside the module, which
discovery finds with `importlib.machinery.PathFinder` and reads without importing anything, so a disabled plugin's code
never runs; the module is imported when the plugin is enabled (ISS-0460). An older package with a `MANIFEST` dict in the
module and no `plugin.json` is still imported to read it. Folder plugins (`RUNTIME_PATH/plugins/<name>/plugin.json`)
load only with `PLUGINS_ALLOW_DIRECTORY=true` and after an admin enables them. State (enabled, approved permissions) is
`plugins/state.json`. Registered components and cloud targets are tracked and removed on disable or on a failed
`register`; a plugin that fails to import, validate or register is recorded as `failed` and never stops startup. The
registry runs plugin code in the API process, so there is no sandbox, and packages from elsewhere are not installed
remotely: the build service and OCI paths below remain future work (ISS-0086). The first-party plugins are the
exception (2026-12-29, `installer.py`, ISS-0643): `POST /plugins/available/{name}/install` (admin, audited like other
writes) accepts only a name in `first_party.FIRST_PARTY`, takes the code from the platform's own `plugins/` folder and
its dependencies at the lock file's versions, and puts them in `RUNTIME_PATH/plugin_packages/<name>`. Those folders are
last on `sys.path`, so they cannot replace a package of the platform. `GET /plugins/available` reports the state while
it runs; the plugin is then discovered and, when it asks for no permission, enabled without a restart. Other processes
find it in `ensure_plugins_loaded`. `PLUGINS_INSTALL=false` turns it off. Plugin component ids must start with `plugin.`. Kind `data_framework`
(2026-12-23, ISS-0554) registers a `DataFramework` for data pipelines (`PluginContext.register_data_framework`); the
first-party plugins `plugins/modelwright-polars` and `plugins/modelwright-spark` use it, and their READMEs say how to install them: the backend's opt-in `plugin-<name>` extras locally, the image's `PLUGINS` build argument in Docker (ISS-0560).
A framework's optional `code` (`codegen.writer.CodeWriter`: a prelude and one code function per step) gives the data-pipeline
editor's Code view; without it the framework has no Code view. Optional `fusable` and `run_chain`
(`runners.ChainRunner`) let a build with the document's `fuse` run consecutive steps as one plan (Spark, ISS-0559);
`GET /data-pipelines/frameworks` then reports `fuses`.
Kind `data_step` registers a data-pipeline step (`PluginContext.register_data_step`, `data_pipelines.steps.register_step`):
a `StepDef` like the built-in ones, listed after them in `GET /data-pipelines/steps`; a taken id is refused. A saved
pipeline that names a step of a disabled plugin is refused with a message that says so. `plugins/modelwright-web-text`
adds a WARC source, Extract text (trafilatura), Detect language (fastText) and Tokenize this way.
Kind `processing_engine` (ISS-0556) registers a `ProcessingEngine` of the Preprocessing and Featurize stages
(`PluginContext.register_processing_engine`, `core/engines/ml/processing_engines.py`): its stage functions, its own
form fields and its compute environment (an `EnvironmentRule` per stage, undone with it); `modelwright-spark` adds
`pyspark` this way. Kind `data_verifier` registers a check over generated records (`PluginContext.register_data_verifier`,
`data_generation.verifiers.register_verifier`), listed after the built-in verifiers; a generator that names the verifier
of a disabled plugin is refused with a message that says so. `modelwright-web-text` adds the `language` verifier this
way. Other processes that run pipeline code (a data-pipeline preview's child process, a pipeline worker running the
data-pipeline stage) load the enabled plugins with `ensure_plugins_loaded()`, which reads the state file but never
writes it; only the API process writes plugin state.
Plugin API 2.0 ([d27](d27-core-and-plugins.md) §5) adds kinds one registry at a time; a kind without its registry yet
is valid in a manifest and marks the plugin incompatible. Kind `modality` registers a `Modality`
(`PluginContext.register_modality`) and kind `training_program` a `ProgramSpec` (`register_training_program`), in the
shared registries the training, featurize and optimization stages read; a name in use, a built-in one included, is
refused. Kind `training_backend` (plugin API 2.1) registers a `Backend` (`register_training_backend`, `ml/backends.py`),
whose `trainer` the training step imports when it trains one of its tasks on one of its data types. The manifest's `requires` (plugin API 2.2) names
plugins this one builds on: they load first, and it does not load without them (d27 §9). Kind `finetuning` (plugin API 2.3) registers a
`FinetuningMethod` (`register_finetuning_method`, `ml/training/finetuning_methods.py`) or a `Strategy`
(`register_finetuning_strategy`, `ml/modalities/text/adapters.py`) of the Fine-tuning step. Kind `scraper` (plugin API 2.4)
registers a `SourceScraper` class (`register_scraper`, `engines/data_collection/sources.py`): a source of the Data
collection step, with the shared limits, pause and stop. One that `writes_dataset` runs on its own and completes its
folder in `finish_dataset`. Kind `feature` (plugin API 2.5) registers a `Feature` (`register_feature`,
`core/platform/features.py`): the work behind a screen whose routes, tables and contracts are in the core (labeling, federated learning, the classroom, the assistant, automations). The routes
answer 501, and its jobs fail, naming the plugin while none provides it. Kind `generator` (plugin API 2.6) registers a `GeneratorKind`
(`register_generator`, `engines/data_generation/kinds`): a kind of data generator with its settings model and `generate`. Kind
`compute_provider` (plugin API 2.7) registers a `CloudComputeTarget` (`register_compute_provider`, `pipeline/compute/cloud`): a
provider the Compute screen can rent GPU machines from. Kind `compute_runtime` (plugin API 2.8) registers a `Launcher` class
(`register_compute_runtime`, `pipeline/compute/agent/launchers`): how a node's agent runs its workers; the agent's machine
needs the plugin too. Kind `tracker` (plugin API 2.9) registers a `Tracker` (`register_tracker`, `core/platform/trackers.py`):
each finished run is handed to its `log_run` in a thread, with the project's secrets masked; what it raises is only logged. Kind
`serving_runtime` (plugin API 2.10) registers a `ServingRuntime` (`register_serving_runtime`, `ml/serving/runtimes.py`): the
server and Dockerfile of a model image, which models it takes, its settings and what it needs (a GPU, memory, time to start).
The process that builds images, the deploy runner when there is one, needs the plugin too. Kind `optimization` registers an `OptimizationMethod` (`register_optimization`,
`ml/optimization/methods.py`): listed after the built-in methods, with an `accepts(model_path)` for the models it takes;
its result must carry the model path and the size and speed metrics the step records. Kind `evaluator` registers an
`Evaluator` (`register_evaluator`, `ml/evaluation/evaluators.py`): the Evaluation step runs the first one whose
`accepts(model_path)` takes the model, in place of the built-in evaluations, and keeps its metrics, summary and report.
Kind `content` adds pipeline templates, Model Studio graph templates, samples and guided projects
(`register_content`, `features/plugins/content.py`) to the lists the galleries read; all of it is checked first (new
ids, the built-in templates' checks, templates a sample names must exist) and none is added if anything fails.
`modality_labels` adds template gallery groups its templates use (the rl plugin's "Agents"); disabling the plugin
removes them.
Kind `stage` adds a pipeline stage (`register_stage`, `pipeline/engine/plugin_stages.py`): a config model, a
`run(settings, context)`, the catalog fields it shows, the settings fields that take upstream artifacts (`inputs`) and
the kinds it makes (`produces`). Every plugin stage runs as the node type `plugin_stage`, whose job
(`PluginStageConfig`) carries the stage id, the checked settings and the inputs, so the job reaches a pipeline worker
without the plugin's classes; one handler (`features/stages/plugin_stage.py`) loads the plugins if needed, checks the
settings again and runs it in a fresh output folder with the step's progress, pause and stop. The resolver fills its
inputs like any stage's. The `artifacts` (kind to path) the stage returns become result keys named by kind, listed
under `produced`: the resolver reads them, the artifact store uploads them, and the run snapshot keeps them, while
`artifacts` stays the store's record of its uploaded copies (ISS-0639). The builder lists plugin
stages in a "From plugins" palette group; a built-in stage id is refused.
Kind `environment` adds an environment for policies (`register_environment`, `ml/environments.py`): an
`EnvironmentSpec` with the observation shape, the action space, an options model and `make(options)`; environments
follow the reset/step protocol of Gymnasium without the core depending on it. `make_environment(id, options)`,
`environment_options()` (a stage field's select options) and `rollout(env, policy, max_steps)` are what the rl and
robotics plugins build on.
Kinds `execution_backend` and `storage_backend` add a way to run steps (`ExecutionBackend`: `make()` returns a
node dispatcher like the Ray one) and an artifact store (`StorageBackend`: `make(settings)` returns an
`ArtifactStore`), in registries of the platform layer (`core/platform/backends.py`). `ORCHESTRATION_BACKEND` and
`ARTIFACT_STORE` name one by id, the settings and Compute screens list them, and a built-in id is refused. Plugins
start before the orchestrator, so it can start on a plugin's backend; a process that meets an id it does not know
loads the enabled plugins by name (`PLUGIN_LOADER`) and otherwise fails naming the setting.
Kind `connector` adds a dataset hub to the Data sources screen (`DatasetHub`: id, name, badge, colour, whether it
needs a project secret, and `make(credentials)` returning a `DatasetConnector` with `search`, `details` and `fetch`);
search, details and import then go through it. Kaggle and OpenML are such hubs, in `plugins/modelwright-hubs`; while it is not installed they are
listed with the status `plugin` and a note naming it. Kind `metric` adds an evaluation metric
(`Metric`: id, label, the tasks it applies to, `compute(outputs, targets)`, its direction and decimals): graph
evaluations compute it after the built-in ones, reports label and rank it, and one that raises is logged and left
out rather than failing the run. Built-in hub and metric ids are refused.
A plugin stage shows its results with the core's viewers (D27 §6, `pipeline/engine/viewers.py`): it returns
`views`, which the handler checks and the Runs screen draws (`GET /pipelines/executions/{id}/views`); plugins ship
no JavaScript.
A model a plugin's program writes names the plugin in `made_by_plugin.json` (`ml/runtime/made_by.py`): a step that
reads it loads the plugins first, and without the plugin the Evaluation step names the missing plugin. A pipeline
worker that meets a modality, program or optimization it does not know, or a model a plugin made, loads the plugins
first (`ensure_known`).

Discovery flow:

```mermaid
sequenceDiagram
  participant Admin
  participant API as Control plane
  participant Reg as Plugin registry (Postgres)
  participant Build as Build service (sandbox)
  participant Img as Runtime images
  Admin->>API: install plugin "acme-layers==1.2.0"
  API->>Build: resolve, download, verify signature
  Build->>Build: install in sandbox, read entry points, load manifests, run plugin self-tests
  Build->>Reg: store manifests (JSON), digests, trust level, permissions
  Build->>Img: build derived runtime image with the package
  API-->>Admin: permissions prompt, enable per org/project
  Note over API: Control plane only ever reads manifests from Reg; it never imports plugin code
```

The control plane does not `import` plugin packages (d17): the build service extracts manifests in a sandbox and stores them as JSON. The frontend and validator read only those.

### 6.3 Manifest

One manifest per plugin item (a package may contain many). JSON Schema Draft 2020-12 for parameters, so the frontend can render forms with a JSON-Schema form renderer and the backend validates with the same schema. Illustrative manifest for a model component (field names for ports and shapes follow MGIR in [d09](d09-graph-ir.md); this is a sketch, not the final schema):

```json
{
  "manifest_version": "1",
  "kind": "model_component",
  "id": "acme.layers.GatedResidualMLP",
  "version": "1.2.0",
  "display": {
    "name": "Gated residual MLP",
    "category": "MLP",
    "icon": "mlp",
    "color": "#7c3aed",
    "docs_url": "https://example.org/acme-layers#grmlp"
  },
  "params": {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {
      "hidden": {"type": "integer", "minimum": 1, "default": 256, "title": "Hidden size"},
      "dropout": {"type": "number", "minimum": 0, "maximum": 0.9, "default": 0.1},
      "activation": {"type": "string", "enum": ["gelu", "relu", "silu"], "default": "gelu"}
    },
    "required": ["hidden"]
  },
  "ui": {
    "basic": ["hidden"],
    "advanced": ["dropout", "activation"],
    "widgets": {"dropout": "slider"}
  },
  "ports": {
    "inputs":  [{"name": "x", "tensor": {"dtype": ["float16", "bfloat16", "float32"], "shape": ["*B", "D"]}}],
    "outputs": [{"name": "y", "tensor": {"dtype": "same_as:x", "shape": ["*B", "D"]}}]
  },
  "shape_rule": {"type": "declarative"},
  "implementation": {
    "framework": "pytorch",
    "entry_point": "acme_layers.grmlp:GatedResidualMLP",
    "codegen": {"import": "from acme_layers.grmlp import GatedResidualMLP",
                "construct": "GatedResidualMLP(dim={x.shape.D}, hidden={hidden}, dropout={dropout}, activation={activation!r})"}
  },
  "estimates": {"params": "2*D*hidden + hidden*D + 2*hidden + D", "flops_per_item": "2*(2*D*hidden + hidden*D)"},
  "requires": {"platform": ">=2.0,<3", "torch": ">=2.4"},
  "permissions": {"network": [], "gpu": "optional", "secrets": []},
  "trust": {"publisher": "acme", "signature": "sigstore-bundle-ref"}
}
```

Key fields:

- **`params`**: JSON Schema; replaces the hand-built `_field(...)` dictionaries in `stage_catalog.py`. A thin mapping keeps today's widget vocabulary (`select`, `slider`, `multiselect`, `boolean`, `artifact`) via `ui.widgets`, so the current builder's renderer can be reused.
- **`ports`**: typed inputs and outputs. For model components the type is a tensor type with symbolic shape; for data transforms it is a dataset schema constraint; for workflow steps it is an artifact kind (`dataset_version`, `model_version`, `tokenizer`, `report`, `endpoint`), replacing the hard-coded `NODE_OUTPUTS`/`INPUT_FIELDS` tables and the `produces`/`accept` keys in today's catalog.
- **`shape_rule`**: `declarative` when the port shapes say it all; otherwise `{"type": "python", "entry_point": "acme_layers.grmlp:infer_shapes"}`, executed in the sandboxed validation service. A fallback is "probe": run the module on meta tensors (`torch.device("meta")`) in a sandbox to discover output shapes ([d09](d09-graph-ir.md)).
- **`implementation.codegen`**: how generated code instantiates the component ([d12](d12-codegen-and-sync.md)).
- **`estimates`**: optional parameter/FLOP formulas for memory estimation.
- **`permissions`**: shown at install time; enforced by network policy and secret injection (d17).
- **`disabled` / `status`**: as today's catalog marks "coming soon" options, items can be `experimental`, `deprecated` (with a replacement id) or `disabled`.

### 6.4 Example plugin: custom layer

```toml
# pyproject.toml
[project]
name = "acme-layers"
version = "1.2.0"
dependencies = ["torch>=2.4"]

[project.entry-points."platform.plugins"]
acme_layers = "acme_layers:plugin"
```

```python
# acme_layers/__init__.py
from platform_plugin import Plugin, manifest_from_file

plugin = Plugin(
    name="acme-layers",
    items=[manifest_from_file(__package__, "manifests/grmlp.json")],
)
```

```python
# acme_layers/grmlp.py
import torch
from torch import nn


class GatedResidualMLP(nn.Module):
    def __init__(self, dim: int, hidden: int = 256, dropout: float = 0.1, activation: str = "gelu"):
        super().__init__()
        act = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU}[activation]
        self.norm = nn.LayerNorm(dim)
        self.up = nn.Linear(dim, 2 * hidden)
        self.act = act()
        self.down = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, g = self.up(self.norm(x)).chunk(2, dim=-1)
        return x + self.drop(self.down(self.act(a) * torch.sigmoid(g)))
```

`platform plugin validate` checks the manifest against the meta-schema, imports the entry point in a sandbox, instantiates with defaults, runs a forward pass on random tensors matching the declared port shapes for a few symbolic bindings, and compares actual output shapes and dtypes to the declared rule. This self-test runs again in the build service at install time.

### 6.5 Example plugin: data connector

```json
{
  "manifest_version": "1",
  "kind": "connector",
  "id": "acme.connectors.zenodo",
  "version": "0.3.0",
  "display": {"name": "Zenodo record", "category": "Public repositories"},
  "params": {
    "type": "object",
    "properties": {
      "record_id": {"type": "string", "title": "Record id", "pattern": "^[0-9]+$"},
      "files": {"type": "array", "items": {"type": "string"}, "title": "Files (glob)", "default": ["*"]}
    },
    "required": ["record_id"]
  },
  "ports": {"outputs": [{"name": "dataset", "dataset": {"modality": "any"}}]},
  "implementation": {"framework": "python", "entry_point": "acme_zenodo:ZenodoConnector"},
  "permissions": {"network": ["zenodo.org"], "secrets": ["optional:zenodo_token"]}
}
```

```python
# acme_zenodo/__init__.py
from typing import Iterator
import fnmatch, requests
from platform_plugin.data import Connector, SourceInfo, SourceItem, BlobRef, ConnectorContext


class ZenodoConnector(Connector):
    kind = "acme.connectors.zenodo"

    def __init__(self, params: dict, ctx: ConnectorContext):
        self.params, self.ctx = params, ctx
        token = ctx.secret("zenodo_token", required=False)        # injected file, never env (d17)
        self.session = ctx.http_session(headers={"Authorization": f"Bearer {token}"} if token else {})

    def _record(self) -> dict:
        r = self.session.get(f"https://zenodo.org/api/records/{self.params['record_id']}", timeout=30)
        r.raise_for_status()
        return r.json()

    def describe(self) -> SourceInfo:
        rec = self._record()
        files = self._selected(rec)
        return SourceInfo(num_items=len(files), total_bytes=sum(f["size"] for f in files),
                          licence=(rec.get("metadata", {}).get("license") or {}).get("id"),
                          revision=str(rec.get("revision", "")))

    def list(self) -> Iterator[SourceItem]:
        for f in self._selected(self._record()):
            yield SourceItem(key=f["key"], size=f["size"], checksum=f.get("checksum"),
                             url=f["links"]["self"])

    def read(self, item: SourceItem) -> Iterator[BlobRef]:
        # ctx.download streams to the object store, verifies the checksum, and goes through the egress proxy
        yield self.ctx.download(item.url, expected_checksum=item.checksum, name=item.key)

    def _selected(self, rec: dict) -> list:
        pats = self.params.get("files") or ["*"]
        return [f for f in rec.get("files", []) if any(fnmatch.fnmatch(f["key"], p) for p in pats)]
```

The `platform_plugin` SDK (`Connector`, `ConnectorContext`, `SourceInfo`...) is the stable plugin API; it is versioned separately from the platform and kept small. The JSON response field names for the Zenodo API are illustrative; a real connector would be tested against the live API. Today's scrapers become core connectors written against the same interface ([d11](d11-data-pipeline-architecture.md) section 4.4).

### 6.6 Versioning and compatibility

- Plugin items are semantically versioned; graphs and recipes pin `id@version` for every node, so an upgrade never silently changes a saved graph. The editor offers "upgrade node" with a diff of params and ports; manifests may declare `migrations` (param renames, defaults) for minor upgrades.
- The plugin API is 2.0. A plugin written for any 1.x still loads, since 2.0 only added kinds; one written for a newer
  minor or major version is refused with the reason.
- `requires.platform` is checked against the plugin API version (`platform_plugin` semver), not the app version. The plugin API follows a deprecation policy (one minor release of warnings before removal).
- Runs record exact plugin package versions and wheel digests in the reproducibility record ([d16](d16-storage-and-experiments.md)); runtime images are derived per set of plugin versions and cached.
- Multiple versions of one plugin can coexist in the catalog; a single run uses one version of each package (Python cannot import two versions in one process).

### 6.7 Frontend rendering from schemas

The frontend already renders stage forms from `GET /pipelines/stages`. The generalisation:

- `GET /api/v2/components?kind=model_component&project=…` returns manifests (cached by ETag).
- Palette: grouped by `display.category`, searchable, with trust badges.
- Node rendering: ports from `ports`; parameter panel via a JSON Schema form renderer (e.g. react-jsonschema-form or JSON Forms) customised with today's widgets and the `ui` hints; shapes on edges from the validator.
- Unknown widget types fall back to a JSON editor, so a plugin never breaks the UI.
- Custom visual widgets (`visualizer` kind) are loaded as sandboxed iframes or module federation bundles later; not in the MVP.

### 6.8 Sandboxing of plugin code

Summarised from [d17](d17-security-and-isolation.md): manifests only in the control plane; plugin Python in jobs, preview workers and a sandboxed validation service; permissions declared and enforced; trust levels (core, verified, org-approved, community) determine whether installation is allowed and which isolation tier runs it.

### 6.9 Marketplace (later)

A hosted index (PyPI-compatible) plus a catalog UI with ratings, verified publishers, signatures, licence display and compatibility matrix. Not before the plugin API has been stable for at least one major version. **Substantial engineering**, mostly product and trust operations.

## 7. Migration of current stages to plugins

| Today | Becomes |
|---|---|
| `stage_catalog.py` builders (`_data_collection`, `_preprocessing`, …) | Core `workflow_step` and `connector` manifests, generated from the same pydantic configs (`DataCollectionConfig`, `PreprocessingConfig`, `TrainingConfig`…) via `model_json_schema()` plus `ui` hints |
| `handlers/registry.py` `build_node_handlers()` | Registry populated from core plugin entry points; `NodeType` enum stays only for v1 compatibility |
| `artifact_resolver.py` `NODE_OUTPUTS`, `INPUT_FIELDS`, `KIND_ALIASES` | Derived from manifest `ports`; the "nearest upstream producer of a kind" rule is kept as the editor's auto-wiring default |
| `SCRAPER_CLASSES` | A plugin kind of its own, `scraper` (built 2026-12-29) |
| `optimize.SUPPORTED`, deployment `PLANNED_TARGETS` | `exporter`/`workflow_step` and `deployment_target` items; "coming soon" entries carry `status: planned` |

## 8. Classification

| Capability | Class |
|---|---|
| `/api/v2` resource model, cursor pagination, problem details, idempotency | Straightforward |
| Runs/Operations for long-running work, SSE with resume | Straightforward |
| v1 → v2 adapters | Straightforward per route; Substantial overall |
| Generated SDK + ergonomic layer + CLI | Straightforward |
| Entry-point plugins with manifests, sandboxed manifest extraction and self-tests | Substantial engineering |
| JSON-Schema-driven node and form rendering | Straightforward (builds on today's catalog) |
| Python shape rules in a sandboxed validation service with low latency for interactive editing | Substantial engineering |
| Plugin version pinning, migrations, derived runtime images | Substantial engineering |
| Signed plugins, trust levels, marketplace | Substantial engineering |
| Automatic shape rules for arbitrary custom modules without declarations | Research (see [d20](d20-risks-and-research.md)) |

## 9. Decisions other documents should reflect

- Public API is `/api/v2`, project-scoped, resource-oriented; long work is a Run; events over SSE from Redis Streams; `/api/v1` kept as adapters until the builder migrates.
- Every node type in every graph (model, data, workflow) is a plugin item with the same manifest shape: `params` (JSON Schema), `ports`, `shape_rule`/schema rule, `implementation`, `permissions`.
- Plugins are Python packages discovered through the `platform.plugins` entry-point group; the control plane reads only extracted manifests.
- Graphs pin `component id@version`.
- The SDK ships the same `open_dataset`, MGIR and codegen libraries the jobs use, so code-first users work offline.
