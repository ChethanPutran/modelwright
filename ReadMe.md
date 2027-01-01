# Modelwright

Modelwright is a web platform for building machine-learning models end to end: collect and clean data, design a model
on a canvas, train and tune it, evaluate and compress it, then deploy it as an API. It started as an LLM fine-tuning
platform and now covers text, images, tables, time series, audio, video and graphs, plus reinforcement learning,
robotics and scientific machine learning through plugins.

<p align="center">
  <img src="docs/media/modelwright-tour.gif" alt="A short film about Modelwright: one project goes from a question to a deployed model, through data, Model Studio, the pipeline canvas, runs, sweeps, the registry and deployment, then plugins for physics, robots and agents" width="100%">
</p>

<p align="center">
  <a href="docs/media/modelwright-tour.mp4"><b>▶ Watch the four-minute film, with voice-over and music (MP4)</b></a>
</p>

---

## Overview

You compose stages into a pipeline in the React builder. The FastAPI backend runs it as a dependency graph, wires each
step's inputs from the outputs of the steps before it, and streams progress back to the UI. Runs, steps and individual
scrapers can be paused, resumed or stopped.

```
data collection → preprocessing → tokenizer / featurize → training or fine-tuning (full, LoRA, QLoRA)
  → evaluation → optimization (int8, pruning, bf16, ONNX) → deployment (Docker model server) or batch inference
```

Everything in the interface is also available from the Python SDK (`modelwright-sdk`), the `mw` command line, the REST
API and an MCP server for outside assistants.

---

## Features

The film above follows one project, teaching a computer to tell circles from squares, through these sections.

### Getting started
- **Welcome and sample projects**: a guided first run, a product tour and sample projects that each work end to end.
- **Project overview**: run counts, best metric per run, the production model, storage and an activity feed.
- **Templates**: ready pipelines for image classifiers, tabular models, language models, forecasters, keyword spotting,
  RLHF with PPO, GRPO, DPO, diffusion, captioning, video and more.
- **New model wizard**: pick a modality and a task, and the wizard builds the starting graph.

### Data
- **Datasets**: uploads (files, folders, ZIP), versions, samples, statistics, class balance and quality checks for
  duplicates, unreadable files, missing labels and train/test leakage.
- **Sources**: import from the Hugging Face Hub, Kaggle, OpenML and torchvision, or browse S3, GCS, Azure Blob,
  Hugging Face buckets and local folders.
- **Data pipelines**: a visual graph of image, table and text steps with before/after previews, built into a new dataset
  version with provenance; shown as YAML or as a pandas, Polars or Spark script.
- **Data generators**: seeded synthetic tables, time series, images and text, models fitted on a real table
  (Gaussian copula, TVAE, CTGAN), LLM-written text, diffusion images and speech, each checked by verifiers.
- **Labeling**: per-labeler queues, class and box annotations, agreement (Cohen's kappa), model suggestions and export.
- **Web collection**: parallel scrapers (Wikipedia, arXiv, a polite web crawler, Gutenberg, Open Library) with quotas
  and pause/stop per scraper.

### Build
- **Pipeline canvas**: drag stages onto a graph, validate it, run it and follow live logs, metrics and the step
  timeline; revisions, YAML view and a code view.
- **Model Studio**: draw a neural network layer by layer. Shapes, parameter counts and memory are checked as you edit,
  a dry run executes the graph, and it is generated as readable PyTorch code.
- **Component library**: MLP, convolution, recurrent, attention (including MoE, looped and latent attention), state
  space, graph, diffusion, flow and point-cloud components, scikit-learn estimators, and your own components tested
  against PyTorch.
- **Import a model**: TorchScript, ONNX or a Hugging Face model as a starting point.
- **Automations**: schedules and triggers (new data, finished runs, drift) that start pipelines.

### Train
- **Recipes**: reusable, versioned training settings; a training step is a recipe plus input data plus a model.
- **Runs**: live loss and accuracy curves, a step timeline, memory use, pause/resume/stop, logs and a failure page
  that explains what went wrong and suggests fixes.
- **Sweeps**: grid, random and Bayesian search with early pruning, then train the best configuration.
- **Checkpoints**: validation metric per epoch with retention rules that keep the best checkpoints.
- **Compare**: side-by-side comparisons of runs, saved for later.
- **Federated training**: learn across sites without moving their data, with secure aggregation and differential
  privacy.
- **Training methods**: training from scratch or fine-tuning (full, block by block, LoRA, QLoRA, prompt and prefix
  tuning), distillation, Muon, PPO, DPO and GRPO; RL agents (PPO, SAC, behaviour cloning, CQL), robot learning
  (imitation learning, ACT, Diffusion Policy, a small VLA) and physics-informed networks and neural operators in
  plugins.

### Ship
- **Model registry**: versions with stages (staging, production, archived), lineage back to data, code and environment,
  and promotion.
- **Model cards**: intended use, out-of-scope uses, limitations and risks, exportable as PDF.
- **Evaluation**: metrics per task, pass criteria, confusion matrices and leakage checks.
- **Optimization**: int8 quantization, pruning, bf16 and ONNX export, each measured before and after.
- **Deployments**: a Docker model server (`/health`, `/info`, `/predict`, `/generate`, `/fill-mask`) in one step, with
  monitoring and rollouts; or batch inference over a dataset.

### Workspace
- **Plugins**: data frameworks (Polars, Spark), data steps (web text), processing engines, deployment targets,
  artifact stores, and whole domains: reinforcement learning, robotics and scientific machine learning. The first-party
  plugins can be installed from the Plugins screen.
- **Project bundles**: export a project's graphs, datasets and runs, and import them elsewhere.
- **Team and access**: roles, invitations, API tokens and single sign-on (OIDC); projects keep their resources apart.
- **Secrets**: encrypted credentials scoped to projects and stages.
- **API and SDK**: the Python SDK, the `mw` CLI, REST (`/docs`) and the MCP server.
- **Compute, audit log, classroom and settings**: machines and workers, an audit trail of every change, course projects
  for teaching, and settings rendered from the backend's catalog.

What is complete and what is partial is tracked in [`docs/design/01-audit.md`](docs/design/01-audit.md).

---

## Tech Stack

| Layer      | Technology |
|------------|------------|
| Frontend   | React 19, Vite, Material UI 6, React Flow / `@xyflow/react`, Recharts |
| Backend    | Python 3.12, FastAPI, Uvicorn, Pydantic v2, pydantic-settings, asyncio, WebSockets |
| ML         | PyTorch, transformers, peft, tokenizers, datasets, accelerate, scikit-learn, ONNX |
| Data       | pandas (built in); Polars and Spark through plugins |
| Execution  | Local worker pool, or Redis-coordinated workers (`shared_memory`); Ray as an option |
| Storage    | SQLite or PostgreSQL (SQLAlchemy, Alembic) for run history; local disk, S3, GCS or Azure for artifacts |
| Serving    | Docker model servers built from FastAPI templates |
| Tooling    | uv, pytest, ruff, mypy, ESLint, GitHub Actions |

---

## Project Structure

```
backend/
  src/backend/
    main.py                 FastAPI app; routes mounted under /api/v1
    api/routes/             thin routes, one module per area (pipelines, datasets, models, sweeps, ...)
    api/schemas/            request and response models with examples
    controllers/            request → job objects → orchestrator
    core/                   layered packages, lowest first:
      platform/             settings, database, storage, logging
      tenancy/              projects, identity and auth
      engines/              ML (modalities, training, evaluation, optimization, serving), Model Studio,
                            datasets, data collection, run models
      pipeline/             engine: orchestrator, executor, scheduler, run controls, artifact resolver, stage catalog
      features/             stage handlers and product features (data pipelines, labeling, sweeps, registry, ...)
  tests/                    pytest suite
frontend/src/
  pages/                    one folder per screen (Dashboard, ModelStudio, Datasets, Models, Sweeps, ...)
  services/api.jsx          every backend call
  navigation/               sidebar sections and routes
plugins/                    first-party plugins: polars, spark, web-text, rl, robotics, sciml
sdk/                        modelwright-sdk: Python client and the `mw` command
mcp-server/                 modelwright-mcp: MCP tools over the SDK
modelwright-worker/         mw-worker: set up, start and stop a machine as a worker
docs/                       user guide, deployment guide, architecture and design documents
scripts/                    start scripts, lint ratchets, checks
var/                        runtime output (git-ignored)
```

---

## Quick Start

On a fresh clone, pick one of two routes. Both end with the same demo project.

| Route | You need | Start it |
|---|---|---|
| **Docker** (whole stack) | Docker with the compose plugin | [Full stack with Docker](#full-stack-with-docker) |
| **Local** (development) | Python 3.12 with uv, Node, Redis | [Backend](#backend-port-8000) and [Frontend](#frontend-port-3000) |

Then [load the demo project](#load-the-demo-project) and open http://localhost:3000.

### Prerequisites
- **Python 3.12+** with [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- **Node.js 24+** and npm
- A **Redis** server on `localhost:6379` for the local route (`docker run -d -p 6379:6379 redis:7-alpine`); the Docker route starts its own
- (Optional) Docker + Docker Compose for the full stack

### Backend (port 8000)

```bash
cp backend/.env.example backend/.env   # placeholders only; never commit real values
./scripts/start_backend.sh
```

For CUDA PyTorch use `TORCH_EXTRA=cu ./scripts/start_backend.sh`. The script installs the plugins most people want
(images, audio, video, graphs, language models, generative models, scrapers, dataset hubs, data generation, ONNX); add
others on the Plugins screen.

The port is `MW_PORT` (default 8000). Doc Explainer also uses 8000 and looks for Modelwright at
`http://127.0.0.1:8100/api/v1`, so to run the two together start both scripts with the same port:

```bash
MW_PORT=8100 ./scripts/start_backend.sh
MW_PORT=8100 ./scripts/start_frontend.sh     # same as VITE_API_URL=http://localhost:8100/api/v1
```

The script creates the uv virtualenv (`uv sync`), sets `PYTHONPATH`, creates
`data/` and `models/cache/` directories, and runs Uvicorn with reload:

- API: http://localhost:8000
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

Or manually:

```bash
cd backend
uv sync
export PYTHONPATH=$PWD
uv run uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

### Frontend (port 3000)

```bash
./scripts/start_frontend.sh
```

The script checks Node 24+, installs dependencies if needed, creates a `.env`
pointing at the backend (`VITE_API_URL=http://localhost:8000/api/v1`), and starts Vite:

- UI: http://localhost:3000

Or manually:

```bash
cd frontend
npm install
npm run dev
```

### Full stack with Docker

```bash
# Secrets the stack needs (keep them, e.g. in a root .env file that Compose reads; it is git-ignored)
export DEPLOY_RUNNER_TOKEN=$(openssl rand -hex 32) S3_ACCESS_KEY_ID=platform S3_SECRET_ACCESS_KEY=$(openssl rand -hex 24)
docker compose up --build                     # UI: http://localhost:3000, API: http://localhost:8000/docs
docker compose up --build --scale worker=3    # more pipeline workers
```

This starts the frontend (nginx, which proxies `/api` and `/ws` to the backend), the backend API, the shared-memory
coordinator and pipeline workers, Redis, the deploy runner (the only service with the Docker socket) and an S3 object
store for step outputs. Runtime output (data, models, logs) is written to `./var`.

The ports are bound to `127.0.0.1` because the API has no login unless you set `API_TOKENS` (see Configuration). To use
a stack on another machine, tunnel instead of opening the ports: `ssh -L 3000:127.0.0.1:3000 user@host`. To seed it, run
`docker compose exec backend python -m backend.seed` (see below).

### Load the demo project

An empty install has no data. The seed creates a **Demo project** with real (tiny, CPU) runs, a model registry with
versions and cards, evaluation reports, lineage, a data pipeline, labeling, automations, people and tokens.

```bash
cd backend && .venv/bin/python -m backend.seed                  # local route
docker compose exec backend python -m backend.seed              # Docker route
docker compose exec backend python -m backend.seed --deploy     # also trains and deploys a model container (needs Docker)
```

It takes about a minute, is safe to run twice (a second run only adds what is missing), and never touches your other
projects. Pick **Demo project** in the project switcher afterwards. See `docs/USER_GUIDE.md` and `docs/DEPLOYMENT.md`
for seeding the Compose stack and for the worker and object-store modes.

### Next steps

- Backend tests: `cd backend && .venv/bin/python -m pytest tests -q`. Frontend: `cd frontend && npm test`.
- Once per clone, enable the commit and lint hooks: `git config core.hooksPath .githooks`.
- Add packages with `uv add --no-sync <pkg>` then `uv sync --extra cpu`; never `pip install` into the venv.

---

## How a Pipeline Runs

1. **Build**: add stages on the canvas and connect them. The backend's stage catalog (`GET /api/v1/pipelines/stages`)
   supplies every field, option and default, so the UI holds no stage settings of its own.
2. **Resolve inputs**: the artifact resolver wires each step's inputs from the outputs of the steps before it, or from
   explicit `@stage:<id>:<name>` references, and refuses paths outside the allowed folders.
3. **Schedule**: the scheduler admits a step only when its memory reservation fits, in the API process or on
   Redis-backed workers.
4. **Run and stream**: handlers run the work off the event loop, report progress and metrics, and honour pause and stop.
   Progress, logs and metrics reach the UI over WebSockets.
5. **Ship**: the result is registered as a model version and can be deployed as a Docker model server or used for batch
   inference.

---

## API

All REST routes are mounted under `/api/v1`, one router per area: data collection, datasets, data sources, data
pipelines, data generators, labeling, preprocessing, tokenization, training, fine-tuning, Model Studio, recipes, runs,
sweeps, checkpoints, comparisons, federated, models, evaluation, optimization, deployment, monitoring, rollouts, batch
inference, automations, projects, team, secrets, plugins, bundles, audit, settings and more. The interactive reference
is at http://localhost:8000/docs. Live updates use the `/ws` WebSocket.

---

## Configuration

- Settings are read from `backend/.env` (`core/platform/config.py`); `backend/.env.example` lists them with
  placeholders. Settings edited from the UI are kept in `var/config/settings.json`.
- Runtime output goes under `RUNTIME_PATH` (default `<repo>/var`): data, models, logs, MLflow runs and `runs.db`.
- Execution: `ORCHESTRATION_BACKEND` (`local`, `shared_memory`, `ray`), `PIPELINE_WORKERS`, `REDIS_URL`.
- Run history: `RUN_STORE_URL` (empty means SQLite at `var/runs.db`; `postgresql+asyncpg://…` for Postgres).
- Artifacts: `ARTIFACT_STORE` (`local`, `s3`, `gcs`, `azure`) with the matching credentials.
- Auth is off by default. Turn it on with `API_TOKENS` or `OIDC_ISSUER` before exposing the API beyond your machine.

---

## Testing

```bash
cd backend && .venv/bin/python -m pytest tests -q                    # backend
cd backend && .venv/bin/python -m pytest tests -q -n 4 --dist loadfile  # in parallel
cd frontend && npm test && npm run build                             # frontend
```

---

## Documentation

- [`docs/system/`](docs/system/index.md): **start here.** The complete system in fourteen short pages: what it does, how its
  parts fit together, and what is not built yet. Read it online at
  <https://modelwright.chethan.dev/docs/>; a server started with Compose also shows it at `/docs/`.
- [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md): using the platform screen by screen.
- [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md): Compose, workers, object store and deployments.
- [`docs/architecture/server-and-workers.md`](docs/architecture/server-and-workers.md): how a run travels across
  machines, what happens when something fails, and the known limits.
- [`docs/architecture/`](docs/architecture/): layers, module boundaries and modality generalization.
- [`docs/design/`](docs/design/): the specification, the audit of what exists, design documents and `ISSUES.md`.
- [`AGENTS.md`](AGENTS.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md): coding standards and how to contribute.
- Planned work: [`TODO.md`](TODO.md).

---

## License

MIT License
