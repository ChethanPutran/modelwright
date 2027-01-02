# CLAUDE.md: Modelwright (formerly the LLM Fine-Tuning Platform)

## Project overview

A web platform for building language models end to end:

data collection (parallel scrapers) → preprocessing → tokenizer training → training / fine-tuning (full or LoRA)
→ evaluation → optimization (int8 quantization, pruning, bf16; ONNX for graph models with the `modelwright-onnx` plugin) → deployment as a Docker model
server, or batch inference over a dataset.

The user composes stages into a pipeline in the React builder. The FastAPI backend runs it as a dependency graph, wires
each step's inputs from upstream outputs, and streams progress. Runs, steps and individual scrapers can be paused, resumed
or stopped.

The long-term goal is the Universal Visual ML Development Platform (`docs/design/00-spec.md`). What exists today and what
is missing is in `docs/design/01-audit.md`. Read it before assuming a feature exists.

---

## Commands

```bash
# Backend (FastAPI with reload, http://localhost:8000, docs at /docs)
scripts/start_backend.sh      # MW_PORT=8100 for another port (Doc Explainer uses 8000); same variable for the frontend script
#   or: cd backend && uv run uvicorn backend.main:app --reload --port 8000

# Frontend (Vite, http://localhost:3000)
scripts/start_frontend.sh
#   or: cd frontend && npm run dev

# Backend tests (always use the venv python)
cd backend && .venv/bin/python -m pytest tests -q
cd backend && .venv/bin/python -m pytest tests/pipeline_engine -q          # one area
cd backend && .venv/bin/python -m pytest tests -q -n 4 --dist loadfile      # in parallel (each process needs about 1 GB)
cd backend && .venv/bin/python -m pytest tests -q --store-durations         # refresh the timings CI splits by

# Frontend checks (lint ratchet: no new ESLint errors)
python3 scripts/eslint_ratchet.py && (cd frontend && npm test && npm run build)

# Python lint / types / format (ratchets: no new findings; baselines in scripts/lint_baseline/)
backend/.venv/bin/python scripts/lint_ratchet.py ruff
backend/.venv/bin/python scripts/lint_ratchet.py mypy
backend/.venv/bin/python scripts/lint_ratchet.py format-new --staged

# Module READMEs: regenerate the facts block of every core package README (CI runs --check)
python3 scripts/module_readmes.py

# MCP server (own environment; settings in mcp-server/README.md)
cd mcp-server && uv sync && uv run modelwright-mcp      # tests: uv run pytest -q && uv run mypy && uv run ruff check .

# Worker package: the mw-worker command (own environment; modelwright-worker/README.md)
cd modelwright-worker && uv sync && uv run pytest -q && uv run mypy && uv run ruff check .

# Documentation site (mkdocs.yml over docs/; a broken link fails the build)
uvx --from mkdocs --with-requirements docs/requirements.txt mkdocs build --strict      # or: mkdocs serve

# PR description check (same as CI)
python3 scripts/check_pr_body.py --file body.md

# Install / update backend dependencies (uv; the lock file is backend/uv.lock)
cd backend && uv sync --extra cpu      # or --extra cu for CUDA PyTorch (several GB); --extra common adds the plugins most people want
#   first-party plugins are opt-in extras: --extra plugin-polars / plugin-spark / plugin-web-text / plugin-rl / plugin-robotics / plugin-sciml / plugin-onnx / plugin-graph / plugin-3d / plugin-timeseries / plugin-audio / plugin-video / plugin-vision / plugin-generative / plugin-llm / plugin-scrapers / plugin-hubs / plugin-labeling / plugin-datagen / plugin-cloud / plugin-distributed / plugin-mlflow / plugin-serving-pro / plugin-boosting / plugin-federated / plugin-classroom / plugin-assistant / plugin-automations (keep them in every sync)
cd backend && uv add <package>          # never pip install into the venv

# Full stack in Docker: frontend (nginx) + API + coordinator + workers + Redis
docker compose up --build --scale worker=2     # root docker-compose.yml; UI :3000, API :8000
#   needs DEPLOY_RUNNER_TOKEN, S3_ACCESS_KEY_ID and S3_SECRET_ACCESS_KEY in the environment (see the file's header)

# Commit message check (also runs as the commit-msg hook)
python3 scripts/check_commit_msg.py --title "feat(training): add early stopping"
```

> `python` may not point at the project environment. Use `backend/.venv/bin/python`.

---

## Coding standards (read `AGENTS.md` first)

`AGENTS.md` (repo root) is the mandatory rule set for every coding agent, Claude Code included. Follow it as if it were
written here. In short, for new and changed code:

- Pydantic models for data crossing a boundary; stage configs (next to their implementation, e.g. `core/engines/ml/optimization/config.py`) are the single source of
  defaults and limits.
- Type annotations everywhere (`X | None`, `list[str]` in new code); stdlib `logging` via `logging.getLogger(__name__)`; no
  `print()` in `src/`; specific exceptions; no silent `except`.
- **Backend-driven UI:** stage fields, options and defaults come from `GET /api/v1/pipelines/stages`. Never hardcode them in
  the frontend.
- Long-running work runs off the event loop, reports progress and honours pause and stop.
- The smallest change that solves the task. Existing code is not cleaned up as a side effect.

---

## Architecture

```
React (frontend/src)                      FastAPI (backend/src/backend)
  Builder ──POST /pipelines/execute──▶  api/routes ─▶ controllers ─▶ PipelineOrchestrator
  Runs tab ◀─GET /pipelines/executions─                                   │
  Logs, monitors ◀─ WebSocket + polling                      PipelineExecutor (dependency order,
                                                              pause gate, step tasks)
                                                                         │ per step
                                                 resolve_job_inputs ─▶ handler (core/features/stages/*.py)
                                                                         │ thread
                                                             core/engines/ml/* or core/engines/data_collection/*
                                                                         │
                                                             files under var/ (data, models, deployments)
```

- **Execution:** the orchestrator is a singleton (`dependencies/controller.get_orchestrator()`), started in `main.py`'s
  lifespan.
  - With `ORCHESTRATION_BACKEND=local`, steps run in the API process on a worker pool.
  - With `shared_memory`, they run on Redis-backed workers: `backend.core.pipeline.engine.orchestration.runner pipeline-worker`.
- **Scheduler:** `core/pipeline/engine/scheduler.py` admits a step only when its memory reservation (`DEFAULT_MEMORY_GB`
  per job type) fits.
- **Run controls:** `core/pipeline/engine/control.py` holds the `controls` registry, mirrored to the Redis hash
  `pipeline:controls` in `shared_memory` mode.
  - Scopes: `execution:{id}`, `node:{id}:{node}`, `node:{id}:{node}:scraper:{scraper}`.
  - Stop is final; pause is inherited by child scopes.
- **Artifact wiring:** `core/pipeline/engine/artifact_resolver.py` maps each job type's input fields (`INPUT_FIELDS`) to
  the outputs of upstream steps (`NODE_OUTPUTS`, from `node.metadata["output"]`). It accepts explicit `@stage:<id>:<name>`
  references and raises `ArtifactResolutionError` with a readable message otherwise. A plugin's stage runs as the node
  type `plugin_stage`: its inputs come from its job config and its outputs from the `artifacts` it returns, kept in the result under each kind (D27 §5).
- **Progress:** handlers call `BaseHandler._report(job, progress, message, metrics=...)`. The orchestrator's
  `stage_reporter` turns that into execution updates for the UI. Heavy work goes through `_run_with_progress`.

---

## Project layout

```
backend/
  src/backend/
    main.py                     app + lifespan; routes mounted under /api/v1
    api/planned/                contracts of still-planned routes (d21): models + examples, routes answer 501
    api/schemas/                request/response models (+ examples) of implemented routes, one module per area
    api/routes/                 pipeline, data_collection, preprocessing, tokenization, training, finetuning,
                                evaluation, optimization, deployment, general (/jobs, /system/*), settings
    controllers/                request → job objects → orchestrator
    common/enums.py             NodeStatus, ExecutionEvent, JobType, ...
    core/                       one folder per layer, lowest first: platform/ < tenancy/ < engines/ < pipeline/ <
                                features/ (backend/.importlinter; legacy models/, tasks/, rag/ at the top)
    core/platform/config.py              Settings (pydantic-settings, backend/.env, RUNTIME_PATH)
    core/pipeline/engine/       orchestrator, executor, scheduler, control, artifact_resolver, stage_catalog,
                                handlers/ (BaseHandler, registry.py: loads core/features/stages by name)
    core/engines/runs/                  the pipeline/node/edge models shared by the engine and execution (no logic)
    core/features/stages/                one handler module per stage (features layer: may import the engine and the engines)
    core/engines/ml/                    docs/architecture/modality-generalization.md. runtime/ (RunHooks, record readers,
                                graph_runtime), serving/ (Docker deploy, candidates, metrics, server templates),
                                optimization/, modalities/text/ (corpus, preprocess, tokenizer, trainer, evaluate);
                                imports no model_studio, engine or api
    core/engines/data_collection/       sources.py (scrapers incl. Hugging Face Hub + polite HTTP client), collector.py, progress.py
    core/features/inference/             batch inference: a stored model over a dataset → predictions.jsonl
    core/engines/datasets/              uploaded datasets (streamed, size-capped, safe unzip); /datasets API and page
    core/platform/storage/               artifact store (local or S3) and the upload/download hook around every stage handler
    core/engines/model_studio/          MGIR models, component catalog, validator (shapes), codegen, dry-run, graph store,
                                trainer (supervised training of a graph: tabular / image folder)
                                evaluate, optimize
    core/pipeline/engine/orchestration/   Redis streams, leases, workers, coordinator
    stage config models         beside the code: ml/modalities/text/*_config.py, ml/optimization/config.py,
                                ml/training/{config,finetuning_config}.py, ml/serving/config.py, ml/evaluation/config.py, data_collection/config.py
    core/tasks, core/models/main.py   task and model lists behind GET /tasks/* (not used by the pipeline)
  config/                       shipped defaults (default_settings.json, pipeline_config.yaml)
  tests/                        data_collection, engine, shared_memory, execution
frontend/src/
  main.jsx                      StageCatalogGate (loads the stage catalog before the app renders)
  services/api.jsx              every backend call
  constants/pipelineStages.js   stage id → start/status API; STAGE_DEFINITIONS filled from the backend
  pages/Dashboard/              Builder, Pipeline Runs, History, Active Jobs, Execution Logs
  pages/ModelStudio/            /studio/models: canvas (@xyflow/react), palette, inspector, problems, code
  hooks/                        usePersistentState, useJobs, usePipelineRuns, usePipelineExecution
sdk/                            modelwright-sdk: Python client of /api/v1 and the `mw` command
mcp-server/                     modelwright-mcp: MCP tools for outside assistants, through the SDK (own environment, d18 §5.1)
modelwright-worker/             mw-worker: set up, start, stop and watch a machine as a worker (own environment; the wheel pins the backend)
docs/
  design/                       spec, audit, D01–D20 design documents, ISSUES.md
  system/                       the complete system in short pages (overview, one page per area, known limits); update the
                                matching page when behaviour changes
  architecture/server-and-workers.md   how runs travel across machines, failures, known limits (from the code)
  USER_GUIDE.md, DEPLOYMENT.md
var/                            runtime output (git-ignored), see Configuration
```

---

## Key abstractions

| Abstraction | Where | Notes |
|---|---|---|
| Stage catalog | `core/pipeline/engine/stage_catalog.py` | UI schema per stage: `fields`, `advancedFields`, options, defaults from the config models, disabled "coming soon" options |
| Handler | `core/features/stages/*.py` (base class in `core/pipeline/engine/handlers/base_handler.py`) | Turns a job into work; resolves defaults and output paths; reports progress |
| `RunHooks(report, control)` | `core/engines/ml/runtime/hooks.py` | How trainers report progress and see pause/stop without importing the engine |
| `SourceScraper.checkpoint()` | `core/engines/data_collection/sources.py` | Pause waits; stop raises `ScraperStopped`; documents collected so far are kept |
| `RunControls` | `core/pipeline/engine/control.py` | `apply(key, action)`, `node_state`, `scraper_state`, `clear_prefix` |
| Model graph (MGIR) | `core/engines/model_studio/` | Components in `components.py` (schema, shape rule, lowering) feed the palette, validator and codegen; `GET /model-studio/components` |
| Model server | `core/engines/ml/serving/deploy.py` (`images.py`; routes per format in `ml/runtime/served_*.py`) | FastAPI image (`/health`, `/info`, `/generate`, `/fill-mask`; `/predict` for graph models) pinned to the host's torch/transformers; containers labelled `modelwright.deployment` (`llm-platform.deployment` ones from before the rename are still managed) |

---

## Tech stack

- **Backend:** Python 3.12, FastAPI, pydantic v2 + pydantic-settings, asyncio, Redis, uv.
- **ML:** PyTorch, transformers, peft (LoRA), tokenizers, datasets, accelerate; docker SDK for deployment.
- **Frontend:** React 19, Vite, MUI v9, `@xyflow/react` (every canvas), ESLint with the React compiler rules.

---

## Configuration

- **Settings:** `core/platform/config.py` (`Settings`), read from `backend/.env`. That path is absolute, so the server can start
  from any directory. A worker installed as a package reads `~/.modelwright/.env` (`MW_HOME` names another folder).
- **Runtime output:** everything a run writes goes under `RUNTIME_PATH`, which defaults to `<repo>/var` (`/app/var` in
  Docker): `data/`, `models/`, `logs/app.log`, `mlruns/`, `temp/`, and `config/settings.json` (edited from the UI).
  Relative `DATA_STORAGE_PATH`, `MODEL_STORAGE_PATH`, `TEMP_PATH`, `LOG_PATH` and `MLFLOW_TRACKING_URI` values are resolved
  under it. `var/` is git-ignored; never commit anything from it.
- **Execution:** `ORCHESTRATION_BACKEND` (`local` | `shared_memory` | `ray` | a plugin's backend id), `PIPELINE_WORKERS`, `REDIS_URL`,
  `SHARED_MEMORY_LEASE_SECONDS`.
- **Run history:** `RUN_STORE_URL` (empty = SQLite at `var/runs.db`; `postgresql+asyncpg://…` for Postgres). Schema changes
  are Alembic revisions in `core/platform/database/migrations/`, applied when the orchestrator starts.
- **Auth and scraping:** `API_TOKENS` (bootstrap admin token hashes), `OIDC_ISSUER` / `OIDC_CLIENT_ID` / `OIDC_ROLE_CLAIM`
  (single sign-on; both empty = no auth), `SCRAPER_ALLOW_PRIVATE_NETWORKS`,
  `INPUT_PATH_ROOTS` / `INPUT_PATH_CHECK` (folders stage inputs may read besides `var/`).
- **Artifacts:** `ARTIFACT_STORE` (`local` | `s3` | `gcs` | `azure` | a plugin's store id), `S3_ENDPOINT_URL`, `S3_BUCKET`, `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY`
  (d16; Compose uses its `object-store` service).
- **Deployments:** `DEPLOY_RUNNER_URL` / `DEPLOY_RUNNER_TOKEN` send Docker work to the deploy runner
  (`python -m backend.core.features.deployment.runner`, ISS-0028); empty = the API uses the local Docker socket. `DEPLOY_NETWORK`
  puts model containers on a Docker network the deployer shares (Compose; ISS-0049).
- **Secrets:** `backend/.env` only. The tracked `backend/.env.example` holds placeholders. Never print, copy or commit
  `.env` values.

---

## Adding things

- **A stage option** (e.g. a new optimization type): add it to the implementation's `SUPPORTED` list or config model. The
  catalog picks it up and the frontend needs no change.
- **A Model Studio component:** add a `Component` to `core/engines/model_studio/components.py` (params, ports, shape rule,
  parameter count, lowering) and a test that compares its count and output shape with PyTorch. The palette, inspector,
  validator and codegen pick it up.
- **A scraper:** a `SourceScraper` (`core/engines/data_collection/sources.py`) in a plugin of kind `scraper` (see
  `plugins/modelwright-scrapers`); call `checkpoint()` in loops, fetch through `self.http`, and add a test with a fake HTTP
  client. Only the web crawler and the Hugging Face Hub are built in.
- **An endpoint for a new screen:** write the contract first in `api/planned/<group>.py` (models with an `EXAMPLE`, a
  `planned(...)` route; d21). The frontend mocks from the example; implementing the real route moves the models to
  `api/schemas/<area>.py` and removes the `planned` call.
- **A pipeline stage:** follow the order in `AGENTS.md` §7 (config model → core implementation → handler + registry →
  artifact resolver → stage catalog → frontend API map → tests).
- **A data type, task or training backend:** register it in `core/engines/ml/modalities/__init__.py`, `core/engines/ml/tasks/`
  or `core/engines/ml/backends.py` (docs/architecture/modality-generalization.md). The training and featurize stages read
  their options from these registries; an unbuilt one is registered with `available=False` and shows as "coming soon".
- **A package:** put it in the folder of the lowest layer it can live in (`core/README.md`), then run
  `python3 scripts/module_readmes.py` to create its README and refresh the generated facts of the others.
- **A setting on the Settings screen:** add the field to `core/platform/settings_catalog.py` (only settings the code reads); the
  screen renders the catalog and needs no change.
- **A data-pipeline framework:** a plugin of kind `data_framework` (see `plugins/modelwright-polars`): a `DataFramework`
  with a runner and a version of each table step it supports, on a frame from `native_bridge`, and a `CodeWriter`
  (`data_pipelines/codegen/writer.py`) for the Code view. pandas is the only built-in DataFrame framework.
- **A data-pipeline step that needs extra packages:** a plugin of kind `data_step` (see `plugins/modelwright-web-text`):
  a `StepDef` with its settings model, run function and `modalities`.
- **A Preprocessing or Featurize engine:** a plugin of kind `processing_engine` (see `plugins/modelwright-spark`): a
  `ProcessingEngine` in `core/engines/ml/processing_engines.py` with its stage functions, form fields and environment.
- **Moving a core feature to a plugin:** follow `plugins/modelwright-onnx` (D27 §8): keep the ids, and name them in the
  plugin's `provides` (`core/platform/first_party.py`) so the platform can say which plugin is missing.
- **A deployment target:** a managed cloud is a `CloudTarget` in a plugin of kind `deployment_target` (see
  `plugins/modelwright-cloud`; SDK imported lazily, provider client injectable, faked in a test). A provider that rents GPU
  machines is a `CloudComputeTarget` of kind `compute_provider`. Until implemented, list a target in `PLANNED_TARGETS` (it
  shows as "coming soon" and fails clearly if forced).

---

## Tests

- `backend/tests/pipeline_engine/test_lm_stages.py`: preprocessing, tokenizers, tiny scratch training with stop, eval,
  quantization, Docker build context, and input wiring. It uses tiny models built from config, with no downloads.
- `test_run_controls.py`: pause/resume/stop and the cancelled-step scheduling rules.
- `tests/data_collection/`: multi-scraper collection, quota redistribution, scraper pause/stop (no network).
- `tests/shared_memory/`: Redis orchestration against a fake or local Redis.
- **UI checks:** with the servers running, use a headless Playwright run
  (`uv run --with playwright python <script>`, `executable_path="/usr/bin/google-chrome"`). Playwright's page-level
  request hooks do not see the cross-origin calls to `:8000`; use `context.route` or `performance` entries instead.

---

## Security notes

- Auth is opt-in (`API_TOKENS` or `OIDC_ISSUER`; `core/tenancy/identity/{auth,store,oidc}.py`). With it on, every
  route needs a role: `auth.action_for` maps method and path to an action, and a new route that writes, deploys or
  changes settings must fall under the right prefix or call `auth.require`. Requests act in the project named by
  `X-Project-Id` (`auth.current_project`); a new store of user resources records `project_id` and filters by it. Without auth the platform is for local,
  trusted use. Do not expose port 8000.
- Scrapers go through `PoliteHttpClient`, which refuses non-public addresses (ISS-0023). Keep new HTTP fetching on it.
- Quantized models are int8 state dicts loaded with `weights_only=True`; never add a `weights_only=False` load (ISS-0003).
- Literal stage-input paths must lie under `RUNTIME_PATH` or `INPUT_PATH_ROOTS` (`artifact_resolver.check_input_path`, ISS-0027).
- The deployment stage drives the local Docker daemon. Clean up test containers (`DELETE /api/v1/deployment/containers/{id}`).
- Scrapers must keep their rate limits and timeouts.

---

## Design documentation, issues and TODO

- `docs/design/` is the design record. Before changing a module, read the matching D-document. After changing
  architecture or an interface, update it in the same branch, and update `01-audit.md` when a feature changes status.
- **`docs/design/ISSUES.md`:** every bug found or fixed, design/code mismatch, missing test or piece of debt gets an
  `ISS-NNNN` row (never reused, never deleted).
  - A bug fix closes its row with the cause, the change and the test that proves it.
- **`TODO.md`:** planned work that is not a defect. Tick an item when done, with the commit; remove done items at the
  next clean-up.
- A `TODO` comment in code must reference an `ISS-NNNN` or a `TODO.md` item.
- Before reporting work as done, make sure ISSUES.md and TODO.md reflect it.

---

## Commit messages

Conventional Commits, enforced by `scripts/check_commit_msg.py` (types, scopes and the length limit live in that file):

```
<type>(<scope>): <imperative description, lower case, no period, <=100 chars>

<optional body: what and why>
```

- Types: feat, fix, docs, refactor, perf, test, build, ci, chore, revert, style. The scope is optional but must be one of
  the listed ones (stages, backend areas, frontend areas, repo).
- Local check: `git config core.hooksPath .githooks && git config commit.template .gitmessage`. This also turns on the
  pre-commit hook (ruff ratchet and formatting of new files).
- **PR descriptions** follow the fixed structure in `AGENTS.md` §12: Summary, Why, Changes, Testing, Issues and
  follow-ups, Breaking changes and migration, Security impact, Checklist. Every section must be present and non-empty,
  and CI checks it (`scripts/check_pr_body.py`).
- **CI workflows** (`.github/workflows/`): `gate` (the one required check for code: it waits for the path-filtered workflows below that the changed files trigger, `scripts/ci_gate.py`), `backend` (pytest with Redis, split over four runners by `backend/.test_durations`; pytest-testmon data from `main` picks a pull request's tests once `TESTMON_SELECT` is `on`, ISS-0638), `frontend` (ESLint ratchet and build),
  `code-standards` (ruff and mypy ratchets, formatting of new files), `mcp-server` and `modelwright-worker` (lint, types and tests of those folders), `docs` (builds the documentation site; publishes it to GitHub Pages from `main`), `docker` (validates `docker-compose.yml`; images are not built on PRs), `commit-messages` (commits,
  PR title, PR body), `security` (pip-audit, npm audit, CodeQL; also weekly) and `publish` (images to GHCR on `main` and
  `v*` tags). Dependabot (`.github/dependabot.yml`) opens weekly grouped `build(deps)` PRs.
- Server-side: `.github/workflows/commit-messages.yml` (`commits`, `pr-title`). PRs are squash-merged with the PR title as
  the commit message.
- **No AI attribution:** no `Co-Authored-By: <AI>`, no "Generated with ..." in commits or PR descriptions. The checker
  rejects them.
- Commit or push only when asked. Stage files explicitly.
