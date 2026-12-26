# Modelwright

Modelwright (formerly the LLM Fine-Tuning Platform) is a full-stack, web-based platform for building,
executing, and monitoring end-to-end model pipelines, from language models to image and tabular models. Define a pipeline as a visual DAG of stages — from data
collection through preprocessing, tokenization, training, fine-tuning, optimization,
and deployment — and run it with live progress over WebSockets.

---

## Overview

Fine-tuning a large language model involves many steps: gathering data, cleaning it,
tokenizing it, training, applying parameter-efficient fine-tuning (PEFT), compressing
the model, and serving it. This project wraps that entire lifecycle into a single
modular system with:

- A **React frontend** with a drag-and-drop pipeline builder (React Flow), live
  execution monitoring, job history, logs, and statistics.
- A **FastAPI backend** that orchestrates pipeline stages asynchronously with a
  DAG-based engine: validation, scheduling, retries, checkpointing, and state
  management.
- A plugin-style **strategy/handler architecture** so new models, tokenizers,
  fine-tuning methods, optimizers, and serving frameworks can be added without
  touching existing code.

---

## Key Features

### Pipeline Builder (Frontend)
- Seven composable stage types, wired as a visual DAG with React Flow:
  `Data Collection → Preprocessing → Tokenization → Training → Fine-tuning → Optimization → Deployment`
- Each stage declares the **artifacts it produces and consumes** (raw data, clean
  data, tokenizer, model, fine-tuned model, optimized model, endpoint), and the UI
  enforces valid connections between them.
- Per-stage configuration forms (basic + advanced fields), pipeline save/load,
  execution history, live logs, and statistics dashboards (Recharts).

### Backend Orchestration
- DAG validation, topological scheduling, and execution (`engine/`).
- Async job execution with a worker pool, job queue, and resource manager
  (`execution/`).
- Retry policies with backoff, pipeline state persistence, and artifact resolution
  between stages.
- An alternative **shared-memory orchestration** mode (Redis-coordinated workers, used by
  `docker-compose.yml`) for coordinated multi-process runs.
- Real-time progress, metrics, and logs streamed to the UI over WebSockets.

### Fine-Tuning & Models
- **PEFT strategies**: LoRA, Prefix Tuning, Adapter Tuning, and full fine-tuning
  (via Hugging Face `peft`).
- **Task types**: classification, summarization, question answering, text generation
  (plus image captioning in training tasks).
- **Model zoo**: BERT, BART, GPT-style, ViT, and VLM model wrappers with a factory.
- **Tokenizers**: BPE, WordPiece, and SentencePiece, each with a common base class
  and factory.

### Optimization & Deployment
- Model compression: **pruning**, **quantization**, and **knowledge distillation**.
- Serving: **TorchServe**, **TensorFlow Serving**, and **ONNX Runtime** backends.
- Evaluation module for quality metrics (e.g., ROUGE) on generation outputs.

### Data Layer
- Data collection via **web scraping** (generic web scraper + book scraper) or file
  upload, with a factory pattern for adding sources.
- **Preprocessing**: text cleaning/normalization, deduplication and filtering
  (`core/engines/ml/modalities/text/preprocess.py`).
- Retrieval-Augmented Generation (RAG) prototype using **FAISS** dense vector search
  with sentence-transformers embeddings.

---

## Tech Stack

| Layer      | Technology |
|------------|------------|
| Frontend   | React 19, Vite 8, Material UI 6, React Flow 11, Recharts, socket.io-client |
| Backend    | Python 3.12+, FastAPI, Uvicorn, Pydantic v2, WebSockets |
| ML/NLP     | peft, datasets, tokenizers, sentencepiece, sentence-transformers, faiss-cpu, rouge-score, scikit-learn |
| Processing | pandas, NumPy, BeautifulSoup4, aiohttp |
| Serving    | ONNX Runtime, TorchServe, TensorFlow Serving |
| Infra      | PostgreSQL (SQLAlchemy/asyncpg/Alembic), Redis, Celery, Docker, Docker Compose |
| Tracking   | MLflow (experiment tracking hooks) |
| Testing    | pytest, pytest-asyncio |

---

## Project Structure

```
├── backend/
│   ├── src/backend/
│   │   ├── main.py                 # FastAPI app entrypoint (lifespan, routers, middleware)
│   │   ├── api/
│   │   │   ├── routes/             # REST endpoints: data_collection, preprocessing,
│   │   │   │                       # tokenization, training, finetuning, optimization,
│   │   │   │                       # deployment, pipeline, settings, general
│   │   │   └── websocket.py        # WebSocket manager for live job/pipeline updates
│   │   ├── controllers/            # Request-handling layer per domain
│   │   ├── core/
│   │   │   ├── data_collection/    # Web/book scrapers + factory
│   │   │   ├── datasets/           # Dataset loading abstraction
│   │   │   ├── preprocessing/      # preprocessing config (work in core/engines/ml/modalities/text/preprocess.py)
│   │   │   ├── tokenization/       # BPE / WordPiece / SentencePiece + factory
│   │   │   ├── models/             # BERT / BART / GPT / ViT / VLM wrappers + factory
│   │   │   ├── finetuning/         # PEFT strategies (LoRA, prefix, adapter, full) + tasks
│   │   │   ├── training/           # Trainer loop, metrics, per-task trainers
│   │   │   ├── optimization/       # Pruning, quantization, distillation + factory
│   │   │   ├── evaluation/         # Quality metric computation
│   │   │   ├── rag/                # FAISS-based retrieval-augmented generation
│   │   │   ├── deployment/         # TorchServe / TF-Serving / ONNX pipelines + factory
│   │   │   ├── engine/    # DAG builder/validator, orchestrator, executor,
│   │   │   │                       # scheduler, retries, state, handlers per stage
│   │   │   ├── execution/          # Async executor, job queue, workers, resource manager
│   │   │   ├── engine/orchestration/  # Alternative multi-process orchestration
│   │   │   └── config.py, exceptions.py, logging_config.py
│   │   ├── config/                 # Settings provider + JSON settings/backups
│   │   ├── dependencies/           # FastAPI dependency injection wiring
│   │   └── utils/                  # Validators, helpers, artifact reference utils
│   ├── tests/                      # pytest suite (execution, engine)
│   ├── Dockerfile
│   ├── pyproject.toml              # uv-managed dependencies (Python 3.12+)
│   └── uv.lock
├── frontend/
│   ├── src/
│   │   ├── pages/
│   │   │   ├── Dashboard/          # Pipeline builder, execution monitor, history, logs
│   │   │   └── Settings/           # General/Data/Models/Processing/Deployment/
│   │   │                           # Integrations/Security/UI/Advanced tabs
│   │   ├── components/, hooks/, context/, services/, utils/, constants/
│   │   └── App.jsx, main.jsx
│   ├── Dockerfile                  # Nginx-served production build
│   └── package.json
├── scripts/
│   ├── start_backend.sh            # uv-based backend launcher
│   └── start_frontend.sh           # Node 24-based frontend launcher
├── docs/
└── data/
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

For CUDA PyTorch use `TORCH_EXTRA=cu ./scripts/start_backend.sh`.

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

1. **Build** — In the Dashboard, add stages and connect them into a DAG. The UI
   enforces artifact compatibility (e.g., *Training* requires `clean_data`; the
   *Fine-tuning* stage accepts a `model` or `finetuned_model` as its base).
2. **Validate & schedule** — The backend's `engine` validates the DAG,
   topologically sorts the stages, and hands jobs to the execution engine.
3. **Execute** — Workers run each stage via dedicated handlers
   (`handlers/data_collection_handler.py`, `finetuning_handler.py`, etc.).
   Failures are retried with configurable backoff; state is checkpointed so runs
   can be inspected and resumed.
4. **Stream** — Progress, logs, and metrics are pushed over WebSockets to the
   execution monitor in real time.
5. **Deploy** — The final artifact is packaged for TorchServe, TensorFlow
   Serving, or ONNX Runtime and exposed as a serving endpoint.

---

## API Surface

All REST routes are mounted under `/api/v1` (see `backend/src/backend/main.py`):

| Router | Purpose |
|--------|---------|
| `/data-collection` | Create/track scraping & upload jobs |
| `/preprocessing` | Cleaning/dedup jobs |
| `/tokenization` | Train/run BPE, WordPiece, SentencePiece tokenizers |
| `/training` | Base-model training jobs |
| `/finetuning` | PEFT fine-tuning jobs (LoRA, prefix, adapter, full) |
| `/optimization` | Pruning / quantization / distillation jobs |
| `/deployment` | Package & serve models (TorchServe / TF-Serving / ONNX) |
| `/pipeline` | Full-DAG pipeline runs |
| `/settings` | Platform configuration (with backup/restore) |
| `/general` | Stats, health, and misc endpoints |

WebSocket endpoint: `/ws` — live job/pipeline events.

Interactive API docs are available at `/docs` when `DEBUG=true`.

---

## Configuration

- Backend settings live in `backend/config/settings.json` (defaults in
  `default_settings.json`), managed through the Settings page and the
  `/settings` API, with automatic JSON backups under `config/backups/`.
- Key environment variables: `ENVIRONMENT`, `DEBUG`, `DATABASE_URL`, `REDIS_URL`,
  `CORS_ORIGINS`, `PIPELINE_WORKERS`.
- Frontend environment: `frontend/.env` (`REACT_APP_API_URL`, `REACT_APP_WS_URL`).

---

## Testing

```bash
cd backend
uv run pytest
```

Test suites live under `backend/tests/` (execution engine, pipeline engine).

---

## Design Notes

The codebase follows SOLID principles and common design patterns (see
`backend/info.txt`):

- **Strategy** — scheduling algorithms, retry strategies, storage backends, PEFT
  methods, tokenizers, optimizers, deployment targets.
- **Factory** — models, tokenizers, scrapers, tasks, optimizers, deployment
  backends.
- **Command / State** — jobs are executed as commands; pipeline and job states
  are managed through explicit state machines.
- **Observer** — event handling in the executor; WebSocket broadcasting of job
  events.
- **Facade / Singleton** — `AsyncExecutor` wraps the subsystem; queue, resource
  manager, and coordinator are singletons.

---

## Notes & Known Gaps

- Backend dependencies are managed with uv only: `backend/pyproject.toml` and
  `backend/uv.lock` are the source of truth.
- The legacy experiments that used to live in `backend/src/backend/old/` (classical
  NLP, from-scratch attention/transformer, word2vec, notebooks) were removed; they
  remain in the git history.
- All runtime output (collected data, generated pipeline scripts, models, logs,
  UI settings) is written to `var/` at the repo root, which is git-ignored.
- Known issues and planned work: `docs/design/ISSUES.md` and `TODO.md`.
- `docs/DEPLOYMENT.md` and `docs/USER_GUIDE.md` are placeholders (empty);
  `docs/INFO.md` contains additional platform notes.

---

## Roadmap Ideas

- Re-enable and pin `torch`/`transformers` in the dependency set; add GPU
  training tests in CI.
- Persist pipeline runs in PostgreSQL (schema hooks via SQLAlchemy/Alembic are
  already stubbed in `main.py`).
- vLLM-based serving backend with continuous batching.
- RLHF (DPO/PPO) fine-tuning stage.

---

## License

MIT License
