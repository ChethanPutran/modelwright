# D16: Data storage and experiment management

Purpose: define where the platform keeps metadata, datasets, models, checkpoints and metrics, how they are versioned and linked, and how experiments are tracked, compared and reproduced.

Status: draft. Migration step 1 started 2026-12-18 (`core/pipeline/engine/run_store.py`): a `pipeline_runs` table through SQLAlchemy's async engine holds a JSON snapshot per execution, written at creation, at most every 2 s while running and at the end. The default is SQLite at `RUNTIME_PATH/runs.db`; set `RUN_STORE_URL=postgresql+asyncpg://…` for Postgres. `/pipelines/executions` merges live runs with stored history, and runs left unfinished by a stopped process are marked `interrupted`. Added on 2026-12-18, managed by Alembic:

- Tables:
  - `pipeline_steps` (one row per step: type, status, progress, summary, error);
  - `step_metrics` (the chart points as `(step, name, value)` rows);
  - `step_logs` (every emitted log line);
  - `run_artifacts` (each step's outputs, by kind).
- Migrations live in `core/platform/database/migrations/` (revisions 0001 and 0002, portable across SQLite and Postgres, batch mode for SQLite). `RunStore.start()` applies them. A database made before migrations existed is stamped at 0001 first, and stored runs get their step rows backfilled from their snapshots. `backend/alembic.ini` runs them by hand.
- Endpoints: the Logs tab falls back to `step_logs` when the live copy in memory or Redis is gone. `GET /pipelines/executions/{id}/metrics` and `GET /pipelines/artifacts?kind=` read the tables.

Migration step 3, first slice (`feat/artifact-store`): `core/platform/storage/artifact_store.py` defines the `ArtifactStore` interface (`put`, `open_local`) with a local implementation (no copies, the default) and an S3 one (`ARTIFACT_STORE=s3`, boto3). `put` uploads a step output under `runs/<execution>/<node>/<output>/` and writes `MANIFEST.json` (path, size, sha256 per file) last as the commit; `open_local` refuses an artifact without a manifest, rejects unsafe paths, checks every checksum and caches the download in `RUNTIME_PATH/cache/artifacts`. `core/platform/storage/step_artifacts.with_artifacts` wraps every stage handler wherever it runs (API process or shared-memory worker): inputs whose local path is missing are downloaded first (the resolver records the upstream URIs in `job.metadata["input_artifacts"]`), and the files a step produced are uploaded afterwards (`result["artifacts"]`, also stored as `run_artifacts` rows). Docker Compose runs SeaweedFS's S3 API as `object-store` (MinIO's images are no longer publicly pullable; any S3 endpoint works) and sets `ARTIFACT_STORE=s3` for the API and workers.

Projects (2026-12-18, ISS-0045): `projects` and `project_members` (migration 0004), `pipeline_runs.project_id`, and `project_id` in graph and dataset metadata.

Lineage (2026-12-18, `feat/lineage`): `lineage_edges` (migration 0005, which also fills edges for runs already stored) holds one row per input → output pair of a completed step: `execution_id`, `node_id`, `src_kind`/`src_uri`, `dst_kind`/`dst_uri` and `relation` (`trained_on`, `derived_from`, `deployed_from`, `evaluated_on`, `predicted_with`). Edges come from what the artifact resolver wired (`resolved_inputs`) and the step's outputs; a Model Studio graph is the node `graph:<id>`. Kinds use the input vocabulary (`data`, `model`, `tokenizer`, `model_graph`, `report`, `endpoint`, `predictions`). Nodes are artifact URIs rather than the typed entity ids of §3.2, because datasets and models have no version rows yet; the edge table keeps that shape so typed ids can replace URIs later. An input a step's settings name by path counts too when the step hashed it, and a graph chosen in the settings is linked by its pinned revision (2026-12-29, ISS-0673, migration 0037). Not recorded: inputs that were not hashed (such as a dataset name on the Hugging Face Hub), checkpoints, and an output the step only handed on (the model an evaluation read). `GET /pipelines/lineage?uri=&direction=both|up|down&depth=` walks the edges breadth first (20 hops and 500 edges at most) within the current project; the Runs tab's "Lineage" button on a finished step shows what its output was made from and what used it.

Versioned edges (2026-12-20, D22 phase 3, migration 0026): `lineage_edges` also holds `src_sha256`, the content hash the input had when the step ran (from the step's `input_hashes`; NULL when the input was not hashed or the edge is older), and `step_fingerprint` (D22 §5). `GET /pipelines/lineage` returns both on each edge. `GET /pipelines/lineage/impact?uri=` walks downstream and gives every artifact a status by comparing each edge's recorded hash with the input's hash now (`core/pipeline/engine/lineage_status.py`): `current`, `stale` (an input changed, or one of its inputs is stale; `changed_inputs` names them) or `unknown`. It says that something changed, not whether the artifact still works: that needs the contracts of D22 phase 4. `GET /pipelines/executions/{id}/diff?other=` compares two runs step by step (`run_diff.py`): changed, inherited, added or removed steps, the first changed step, and each run's pipeline and recipe revision.

Lineage strip (2026-12-29, `feat/lineage-strip`): `GET /pipelines/lineage/strip` (exactly one of `uri`, `execution_id`, `deployment_id`) summarises the lineage of one object for its page: its data, model graph, runs, models and deployments, in that order, with the names and ids their own pages use (`controllers/lineage_strip.py`). The files in between (tokenizers, processed copies, reports) and runs that only evaluated are left out; a stage lists three objects and counts the rest. The dataset, dataset explorer, run, model and deployment pages show it (`components/lineage/LineageStrip.jsx`); the Lineage screen keeps the full graph.

Contracts (2026-12-20, D22 phase 4a, migration 0027): `lineage_edges.src_contract` holds the contract of the input when the step ran, read by `core/platform/storage/contracts.py` (table: ordered columns with coarse dtypes from CSV, JSONL, JSON or Parquet; images: class folders; tokenizer: vocabulary hash and special tokens). When an input changed and a contract was recorded, the impact view compares it with the current one: a removed, retyped or reordered column, a changed class list or vocabulary is `breaking` and the artifact becomes `invalid`; an added column or integer to number is `compatible` and it stays `stale`. Each edge then carries `change {result, reasons}`. Phase 4b: before an evaluation, batch inference or deployment step runs, `PipelineOrchestrator._check_model_input` reads the model's upstream lineage and raises `InvalidInputError` with the reasons when the model is `invalid`; a `stale` model still runs, and a job with `metadata.allow_invalid_inputs` skips the check. The check runs where the orchestrator registers handlers (local mode); the shared-memory worker path is not covered yet.

Artifacts tab (2026-12-18, `feat/artifacts-tab`): the dashboard's Artifacts tab lists every output of the current project's runs (`GET /pipelines/artifacts`, whose rows now carry `category`, in the lineage vocabulary, and `location`: `local`, `s3` for an object-store copy, or `url`), filtered by category and searched by path, step or pipeline. For a local output, `GET /pipelines/artifacts/details?uri=` returns its size, up to 200 files and the first lines of its first `.jsonl`/`.csv`/`.txt`/`.json` file, and `GET /pipelines/artifacts/download?uri=` serves the file, or a folder as a zip (4 GiB at most; symlinks and `checkpoints/` are left out). Both open only the path the run store recorded for a run of the current project, resolved under `RUNTIME_PATH` or `INPUT_PATH_ROOTS`; anything else is a 404. Each row also opens the lineage view.

Job history (2026-12-18, `feat/job-history`): `jobs` (migration 0006) keeps each job's list view (type, name, status, progress, timestamps, execution and node, error, metrics, result summary and project), saved with every run save and when a job is removed. Configs are not stored, because some carry credentials; the live listing masks credential-like config values too. On start, jobs a previous process left pending, queued, running or retrying become `interrupted`. `GET /jobs` merges live jobs with stored ones (newest first, within the current project) and `GET /jobs/{id}` answers for either. Deleting a run removes its jobs. Live job objects (config, result, controls) stay in memory: after a restart a stored job can be listed and inspected, not resumed or controlled.

Not yet: content addressing (`cas/`), scoped credentials per run, retention, experiment comparison.

Related: [d09-graph-ir.md](d09-graph-ir.md) (graph versions and hashes), [d11-data-pipeline-architecture.md](d11-data-pipeline-architecture.md) (dataset production), [d13-training-execution.md](d13-training-execution.md) (recipes, checkpoints, metric emission), [d15-scheduling-and-recovery.md](d15-scheduling-and-recovery.md) (attempts, artifact commit, usage), [d17-security-and-isolation.md](d17-security-and-isolation.md) (access control, secrets), [d18-api-and-plugins.md](d18-api-and-plugins.md) (tracker plugin interface).

---

## 1. Starting point

From [01-audit.md](01-audit.md) and the code:

- **Run and job state.** Held in process memory and in Redis. `RedisStateStorage` writes pipeline state with a TTL of 3600 s, so execution history in Redis expires.
- **Database.** There is no persistent run or artifact database:
  - `core/platform/config.py` has `DATABASE_URL = "sqlite:///./modelwright.db"`, and `main.py` creates an async SQLAlchemy engine at start-up, but no tables or models use it;
  - SQLAlchemy 2.0 is a dependency.
- **Files on local disk:**
  - data under `backend/data/` (`raw/`, `processed/`, `uploads/`, `cache/`, `evaluations/`, `deployments/`, `generated_pipelines/`);
  - models under `MODEL_STORAGE_PATH` (`backend/models/`), for example `models/training/<project>/<job_id>/` with `training_summary.json` (a project folder since ISS-0416; older runs wrote `models/training/<job_id>/`).

  Stage outputs are passed between stages as file paths (`artifact_resolver.py`). For that reason, `docker-compose.yml` bind-mounts the same `./data` and `./models` into the API and every worker.
- **MLflow.** *(Since D27 step 3 it is the plugin `plugins/modelwright-mlflow`, kind `tracker`, which copies each finished run; the flag below is gone. This paragraph describes the state before.)* It is in `pyproject.toml` (`mlflow>=3.16.1`), `MLFLOW_TRACKING_URI="./mlruns"` is set, and an `mlruns/` directory exists. The training path does not log to it: `use_mlflow` in `core/engines/ml/training/config.py` is unused, and the trainer calls `report_to=[]`.
- **Metrics and reproducibility.** Final metrics and the last 200 log entries go into `training_summary.json` and the job result. Only the seed is recorded for reproducibility.
- **Versioning and registry.** No dataset versioning, no model registry, no lineage.

---

## 2. Storage tiers

| Tier | Technology | Holds | Why |
|---|---|---|---|
| **Metadata** | PostgreSQL | Projects, users, datasets and versions, graphs and versions, recipes, runs, attempts, steps, artifacts, lineage, registry, nodes, allocations, usage | Relational integrity, transactions (artifact commit, [d15](d15-scheduling-and-recovery.md) §5.5), rich queries for comparison |
| **Objects** | S3-compatible store (MinIO locally and on-prem; S3/GCS/Azure Blob in cloud) | Dataset files and shards, checkpoints, model weights, generated code packages, logs, rich run artifacts (images, audio) | Scales independently, works from any node without a shared filesystem ([d14](d14-distributed-orchestration.md) §6.3) |
| **Hot state** | Redis (existing) | Queues, leases, run controls, live metric and event streams, short-term caches | Low latency; already used. **No longer the system of record.** |
| **Metric time series** | Postgres (downsampled) + tracker backend; optional TimescaleDB/ClickHouse later | Training metrics, system metrics | See §6 |
| **Node-local cache** | Local disk on each node, managed by the agent | Dataset shards, base model weights, container layers | Avoid refetching; data near compute |

Decision: **SQLite vs Postgres.** SQLite (the current default URL) is fine for a single-user laptop install but cannot serve multiple writers across hosts, and its JSONB and concurrency support are weaker. Recommendation: Postgres everywhere. The single-machine Docker Compose profile adds a Postgres container. A "lite" mode on SQLite may be kept for tests only, through SQLAlchemy and Alembic migrations written portably where practical.

---

## 3. Metadata model

### 3.1 ER diagram

```mermaid
erDiagram
  PROJECT ||--o{ DATASET : has
  PROJECT ||--o{ MODEL_GRAPH : has
  PROJECT ||--o{ TRAINING_RECIPE : has
  PROJECT ||--o{ EXPERIMENT : has
  PROJECT ||--o{ PIPELINE : has
  DATASET ||--o{ DATASET_VERSION : versions
  MODEL_GRAPH ||--o{ GRAPH_VERSION : versions
  TRAINING_RECIPE ||--o{ RECIPE_VERSION : versions
  PIPELINE ||--o{ PIPELINE_VERSION : versions
  PIPELINE_VERSION ||--o{ PIPELINE_EXECUTION : runs
  PIPELINE_EXECUTION ||--o{ RUN_STEP : contains
  EXPERIMENT ||--o{ RUN : groups
  RUN }o--|| GRAPH_VERSION : uses
  RUN }o--|| RECIPE_VERSION : uses
  RUN }o--o{ DATASET_VERSION : "reads (run_inputs)"
  RUN ||--|| RUN_SPEC : "executes with"
  RUN ||--o{ ATTEMPT : "tries"
  RUN_STEP }o--o| RUN : "may launch"
  ATTEMPT ||--o{ ALLOCATION : holds
  ALLOCATION }o--|| COMPUTE_NODE : on
  ATTEMPT ||--o{ USAGE_RECORD : meters
  RUN ||--o{ METRIC_SERIES : logs
  RUN ||--o{ ARTIFACT : produces
  ARTIFACT ||--o| CHECKPOINT : "is a"
  ARTIFACT ||--o{ ARTIFACT_FILE : contains
  REGISTERED_MODEL ||--o{ MODEL_VERSION : versions
  MODEL_VERSION }o--|| ARTIFACT : "points to"
  MODEL_VERSION ||--o{ MODEL_ALIAS : "tagged as"
  MODEL_VERSION ||--o{ DEPLOYMENT : "deployed as"
  LINEAGE_EDGE }o--|| ARTIFACT : "links any two entities"
  RUN ||--|| REPRO_RECORD : "captures"
```

### 3.2 Key tables

Columns are abbreviated. All tables have `id uuid pk`, `created_at` and `created_by`. Project-scoped tables have `project_id` for access control ([d17](d17-security-and-isolation.md)).

| Table | Key columns | Notes |
|---|---|---|
| `projects` | name, owner, settings jsonb, default_pool, budget_id | The unit of sharing and quota |
| `datasets` | project_id, name, modality, description | Logical dataset |
| `dataset_versions` | dataset_id, version_no, **manifest_hash** (sha256), manifest_uri, schema jsonb, stats jsonb, split_info jsonb, parent_version_id, produced_by_step_id, size_bytes, n_records, status | Immutable once `committed`. The manifest hash identifies the version (§5) |
| `model_graphs` / `graph_versions` | name; version_no, **graph_hash** (canonical MGIR hash, [d09](d09-graph-ir.md)), mgir jsonb or uri, codegen_package_uri, codegen_hash, parent_version_id, message | Code package = generated PyTorch from [d12](d12-codegen-and-sync.md) |
| `training_recipes` / `recipe_versions` | name; version_no, **recipe_hash**, body jsonb, program_ref (builtin or custom component@version) | [d13](d13-training-execution.md) §2 |
| `components` / `component_versions` | custom layers and training programs; source_uri, source_hash, image_digest | Registry of user code ([d18](d18-api-and-plugins.md)) |
| `pipelines` / `pipeline_versions` / `pipeline_executions` / `run_steps` | Replaces Redis-only pipeline state; `run_steps` = one row per pipeline node execution (status, timings, resolved config, outputs as artifact ids) | Existing `ExecutionContext` and node summaries map here |
| `experiments` | project_id, name, description, tags | Groups runs for comparison (equivalent to an MLflow experiment) |
| `runs` | experiment_id, graph_version_id, recipe_version_id, run_spec jsonb, **run_spec_hash**, state, current_attempt, priority, parent_run_id (sweeps), sweep_id, tracker_run_id, summary_metrics jsonb, started_at, ended_at, stop_reason | Central entity |
| `run_inputs` | run_id, dataset_version_id, binding (e.g. `train`, `eval`) | Many-to-many |
| `attempts` | run_id, attempt_no, state, exit_reason, failure_class, backend, backend_handle, world_size, started_at, ended_at | [d15](d15-scheduling-and-recovery.md) fencing token = attempt_no |
| `metric_series` | run_id, key, scope (train/val/system), rank nullable, last_value, last_step, n_points | Index of series. Points stored per §6 |
| `metric_points_downsampled` | series_id, step, wall_time, value, attempt_no, resolution | Bounded per series |
| `artifacts` | run_id, attempt_no, kind (checkpoint, model, dataset_shard, code_package, log, image, report, onnx, ...), uri_prefix, manifest_hash, size_bytes, state (`staged`/`committed`/`deleted`), retention_class, metadata jsonb | Commit protocol in [d15](d15-scheduling-and-recovery.md) §5.5 |
| `checkpoints` | artifact_id, step, epoch, metrics jsonb, is_best, is_final, sharded bool, world_size, format | Subtype of artifact |
| `registered_models` / `model_versions` / `model_aliases` | name; version_no, artifact_id, graph_version_id, run_id, signature jsonb (input/output specs), export_formats; alias (`champion`, `staging`, ...) | §9 |
| `deployments` | model_version_id, target (docker, k8s, batch, edge), endpoint, image_digest, state, config | Absorbs the current Docker deployment listing (`core/engines/ml/serving/deploy.py`) |
| `lineage_edges` | src_type, src_id, dst_type, dst_id, relation (`derived_from`, `trained_on`, `produced`, `evaluated_on`, `deployed_from`) | Generic DAG over all entities |
| `repro_records` | run_id, fields per §8 | One per run (updated per attempt for hardware) |
| `compute_nodes`, `allocations`, `usage_records`, `budgets` | See [d14](d14-distributed-orchestration.md) §4 and [d15](d15-scheduling-and-recovery.md) §3.3, §7 | |
| `audit_log` | actor, action, entity, payload | Controls, deletions, promotions |

Design choices:

- **Version rows are immutable.** Edits create new versions. Editing a graph in the UI creates a draft; saving commits a `graph_version` with a hash. Runs always reference versions, never mutable heads.
- **Hashes are computed over canonical forms:** sorted-key JSON for MGIR and recipes, manifests for data and artifacts. Identical content gives the same hash, which enables deduplication and "has this exact configuration run before?" queries.
- **JSONB for flexible bodies** (MGIR, recipe, run spec, stats), with GIN indexes on commonly filtered paths such as `recipe.optimizers.*.lr`. Hyperparameters are also flattened into `run_params(run_id, key, value_num, value_text)` for fast comparison queries (§6.4).

Difficulty: schema and migrations (Alembic) are Straightforward. Lineage capture that is *complete* (every stage registers inputs and outputs) is Substantial engineering, because each handler must be adapted.

---

## 4. Object storage layout

One bucket per installation (or per tenant in multi-tenant deployments), prefixes per concern:

```
s3://mlp-<install>/
  cas/sha256/ab/cd/<sha256>                       # content-addressed blobs (dataset files, shards, weights)
  datasets/<dataset_id>/manifests/<manifest_hash>.json
  graphs/<graph_id>/<graph_hash>/mgir.json
  graphs/<graph_id>/<graph_hash>/code/<codegen_hash>.tar.zst
  components/<component_id>/<source_hash>/...
  runs/<run_id>/attempt-<n>/checkpoints/step-<k>/ # sharded DCP files + MANIFEST.json (written last)
  runs/<run_id>/attempt-<n>/artifacts/<name>/...
  runs/<run_id>/attempt-<n>/logs/rank-<r>.log.zst
  runs/<run_id>/launch/<attempt>.json             # resolved launch manifest (d13 §11)
  models/<registered_model>/<version>/            # promoted, consolidated weights (safetensors), signature, export formats
  tmp/<upload_id>/                                # multipart uploads, GC'd
```

- **Content addressing for data and weights.** Files are stored once under `cas/` by sha256. Dataset manifests and model artifacts reference blobs by hash, so a new dataset version that changes 1% of files stores only that 1%. Large files are hashed by streaming. For very large files (over 5 GB), multipart upload is used, and the hash is computed client-side before upload.
- **Checkpoints are not content-addressed** by default (they are large, unique and short-lived). They live under the run prefix so that retention can delete by prefix. Promoted checkpoints are consolidated into `models/…` and may be moved into `cas/`.
- **Access:** nodes get short-lived, prefix-scoped credentials from the control plane: STS for S3, or MinIO's STS-compatible API (to be confirmed per deployment). A run can read its inputs and write only to `runs/<run_id>/attempt-<n>/` ([d17](d17-security-and-isolation.md)).
- **Local profile:** MinIO in Docker Compose replaces the bind-mounted `./data` and `./models`.

---

## 5. Dataset versioning

### 5.1 Options

| Option | How it works | Pros | Cons |
|---|---|---|---|
| **Own content-addressed manifests** | A version = a JSON/Parquet manifest listing `(logical_path, sha256, size, split, label/metadata columns)`; blobs in `cas/` | Exactly fits our metadata model and lineage; no extra service; works the same for files and shards; easy to diff | We write diff, merge, GC and import ourselves; no git-like branching UX out of the box |
| **DVC** | Git-tracked `.dvc` pointer files + remote cache | Familiar to ML engineers; integrates with Git repos; exported projects can use it | Built around a Git repo per project. Awkward as a backend service for a multi-user web platform. Pipelines feature overlaps ours. |
| **lakeFS** | Git-like branches/commits over an object store, S3-compatible gateway | Branch/merge/zero-copy for large data lakes; any S3 tool works | Another stateful service (with its own metadata DB); its commit model is at bucket/repo level, which is coarser than our per-dataset versions; a licence or feature split between the open-source and enterprise editions to check |
| **Table formats** (Delta Lake, Apache Iceberg, Lance) | Versioned tables with time travel | Excellent for tabular, time-series and embeddings; schema evolution | Not a fit for raw media files (images, audio, video) |
| **Hugging Face `datasets` + Hub revisions** | Git-LFS-based repos | Great for import/export and sharing | External service; not for private, on-prem data at scale |

### 5.2 Recommendation

- **Own manifests** as the platform's native versioning: one schema for all modalities.
- **Columnar manifests** (Parquet) once a dataset exceeds ~100k files. Sharded datasets (WebDataset tar shards, Parquet, Lance) are versioned at the shard level, and record-level metadata lives inside the shards.
- **Table formats as an optional storage format** for tabular and time-series datasets: an Iceberg or Delta snapshot ID can be recorded in the manifest instead of a file list. [d11](d11-data-pipeline-architecture.md) decides when the data pipeline emits them.
- **Interoperability, not dependence:**
  - *Export:* a dataset version can be exported as a DVC-tracked directory, or pushed to the HF Hub, for standalone projects ([d12](d12-codegen-and-sync.md) export).
  - *Import:* a lakeFS commit or a DVC revision can be imported as a dataset version (read through their S3 gateway or remote).

Manifest sketch:

```json
{
  "manifest_version": 1,
  "dataset_id": "…", "parent": "sha256:…",
  "schema": {"image": "file:image/jpeg", "label": "int64", "split": "string"},
  "format": "files",               // files | webdataset | parquet | lance | iceberg_snapshot
  "entries_uri": "s3://…/entries.parquet",   // or inline for small sets
  "splits": {"train": 48000, "validation": 6000, "test": 6000},
  "split_seed": 1234, "split_method": "stratified:label",
  "produced_by": {"pipeline_execution": "…", "step": "…", "code_hash": "…"},
  "stats_uri": "s3://…/stats.json"
}
```

Difficulty: manifests, CAS, diff and GC are Substantial engineering (moderate). DVC/lakeFS import is Straightforward per adapter. Record-level diffs for huge datasets are Substantial engineering.

---

## 6. Experiment tracking

### 6.1 Tracker choice

| Option | Pros | Cons |
|---|---|---|
| **MLflow** (self-hosted) | Open source, already a dependency; tracking + model registry; widely known; `log_metric`/`log_batch`; system metrics logging available; can sit on Postgres + S3 | Its UI is separate from ours; the metric store is not optimised for high-frequency metrics; its multi-tenancy and authorisation are limited; MLflow 3 changed parts of the model and registry concepts (for example the "logged model" entity, and aliases replacing stages), so we must pin and adapt |
| **Weights & Biases** | Best-in-class UI, sweeps, reports | SaaS-first (self-hosted is a paid offering); data leaves the platform unless self-hosted; licensing |
| **ClearML** | Open-source server with tracking, orchestration, datasets | Overlaps heavily with our orchestration; its own agent model conflicts with ours |
| **Aim** | Open source, fast UI for many runs and metrics | Smaller ecosystem; no registry |
| **Own store only** | Full control; single UI | We reimplement comparison, artifact browsing and the registry |

**Recommendation:** a platform **`ExperimentTracker` interface** with an **MLflow implementation** first, as per the shared baseline. Postgres stays the source of truth for runs, lineage and the registry. MLflow is the store for detailed metrics and parameters, and offers its UI as an optional deep-dive.

- **Mapping:** every platform run creates an MLflow run in the project's MLflow experiment and stores `tracker_run_id`.
- **What the platform UI renders itself:** live charts, comparison and lineage, from its own APIs. It does not embed the MLflow UI as its main experience.
- **Other trackers:** W&B, Aim or ClearML implementations can be plugins ([d18](d18-api-and-plugins.md)) for users who already use them. The interface is write-mostly: the platform does not depend on reading back from them.

```python
class ExperimentTracker(Protocol):
    def start_run(self, run: RunRef, params: dict, tags: dict) -> str: ...
    def log_metrics(self, tracker_run_id: str, points: list[MetricPoint]) -> None: ...   # batched
    def log_artifact_ref(self, tracker_run_id: str, name: str, uri: str) -> None: ...    # reference, not copy
    def end_run(self, tracker_run_id: str, status: str) -> None: ...
    def query_series(self, tracker_run_id: str, key: str, max_points: int) -> list[MetricPoint]: ...
```

### 6.2 Metric ingestion path

As described in [d13](d13-training-execution.md) §10: Runner buffer → node agent → Redis stream `run:{id}:metrics` → **metrics ingester** (a control-plane consumer group) →

1. WebSocket fan-out to live viewers;
2. `ExperimentTracker.log_metrics` (batched, retried, idempotent by `(run, key, step, attempt)`);
3. Postgres `metric_points_downsampled`.

**Volume.** A typical run logs 5–50 scalar keys every 10 steps. Over 100k steps that is up to 500k points: fine for MLflow and Postgres. Problem cases:

- per-layer gradient and weight norms on large graphs: hundreds of keys;
- per-rank metrics on 64+ ranks;
- sweeps with hundreds of runs.

**Downsampling.**

- **Policy:**
  - keep full resolution in the tracker for training scalars;
  - in Postgres, keep at most N points per series (default 2,000), using LTTB (largest-triangle-three-buckets) or min/max-per-bucket, recomputed incrementally;
  - per-rank and per-layer series are stored at reduced frequency by default, opt-in to full.
- **Charts** request `max_points` = pixel width. The server serves from the downsampled table, and from the tracker for zoomed ranges.
- **If MLflow's metric store becomes the bottleneck:** move raw points to a time-series store (TimescaleDB hypertables in the same Postgres, or ClickHouse) behind the same interface. This is a later decision. TimescaleDB is the lower-friction first step because it is a Postgres extension.

**Attempts.** Points carry `attempt_no`. After a restart from step k, points of the failed attempt beyond k are kept but rendered as superseded ([d15](d15-scheduling-and-recovery.md) §5.3).

### 6.3 System metrics and logs

- **System metrics** are sampled by node agents ([d15](d15-scheduling-and-recovery.md) §4), tagged by run/attempt/rank/device, and stored as separate series with scope `system`. MLflow has its own system-metrics logging, but it runs inside the training process, which in our design is sandboxed and may be multi-rank. The agent is the better sampler, so MLflow system logging stays off.
- **Logs:** each rank's stdout and stderr are captured by the agent, streamed live (tail in the UI over WebSocket), and stored compressed in object storage per attempt and rank. Structured events (step started, checkpoint committed, eval done) go to `run:{id}:events` and Postgres. This replaces the current `append_log` into Redis with its TTL. For full-text search across many runs, an optional Loki or OpenSearch sink comes later.

### 6.4 Comparison and hyperparameter analysis

- **Run table:** filter and sort by any flattened param (`run_params`), summary metric, dataset version, graph version, tags or state.
- **Overlay charts** for selected runs, aligned by step, wall time or tokens/samples seen.
- **Parallel coordinates** over chosen params and a target metric. Built from `run_params` + `summary_metrics` with SQL, rendered client-side. Straightforward.
- **Diff view:** the graph diff between two `graph_versions` (structural MGIR diff, [d09](d09-graph-ir.md)), the recipe diff (JSON diff), and data diff (manifest diff counts).
- **Sweeps:** a sweep is a parent run with children. The search algorithm can be Optuna, or Ray Tune on Ray clusters ([d14](d14-distributed-orchestration.md)). Each trial is a normal run with `sweep_id`, so tracking is the same. Early termination (ASHA/median stopping) uses the same stop control.
- **Parameter importance:** fANOVA or a random-forest importance over completed sweep trials. Straightforward with Optuna's importance tools.

---

## 7. Checkpoint management and retention

- **Commit:** per [d15](d15-scheduling-and-recovery.md) §5.5. Only committed checkpoints appear in the UI and can be resumed from.
- **Retention policy** (recipe default, overridable per project):
  - `keep_last: K` (default 3);
  - `keep_best: {metric, mode, n}`;
  - `keep_every_n_steps` (milestones);
  - `keep_final: true`;
  - plus anything referenced by a model version, a running attempt's resume point, or a pin by the user.
- **Built (2026-12-21, ISS-0505):** the project policy (`keep_best` by one metric, `keep_last`) from the Checkpoints screen,
  which a training step can replace with its own (`checkpoint_retention: step`, `keep_best`, `keep_best_metric`,
  `keep_last`; the metric's direction is derived from it). LM checkpoints are pruned while training and at the end. A
  graph writes its resume point `checkpoint.pt` every `checkpoint_every_epochs` epochs and keeps it after completion only
  with `keep_last`; with `keep_best` > 0 it also copies each one to `checkpoints/checkpoint-<step>/checkpoint.pt`, and
  those copies are ranked and pruned like LM checkpoints (the resume point is never ranked). Resuming from a copy
  continues from that epoch (ISS-0508). Not built: `keep_every_n_steps` milestones, pins, the delayed GC and the quota.
- **Retention service:** a background worker evaluates the policy after each commit and marks the rest `deleted`. A delayed GC removes the objects; the delay (e.g. 24 h) allows undo. Dead-attempt prefixes without commits are removed after N days.
- **Quotas:** storage per project is metered (`usage_records` with resource `storage_gb_month`) and can be budgeted ([d15](d15-scheduling-and-recovery.md) §7).
- **Operations in the UI:** list checkpoints with metrics; resume a run from a checkpoint; **fork** a new run from a checkpoint with a changed recipe (records lineage `derived_from`); consolidate and export (safetensors + MGIR) or register as a model version.

Difficulty: Straightforward for single-file checkpoints. Substantial engineering for sharded checkpoints, consolidation and resharding.

---

## 8. Reproducibility record

Captured automatically for every run, and updated per attempt where it varies:

| Field | Source |
|---|---|
| `graph_hash`, `codegen_hash`, generated code package URI | [d09](d09-graph-ir.md), [d12](d12-codegen-and-sync.md) |
| `recipe_hash` + full resolved recipe (after defaults and derived accumulation) | [d13](d13-training-execution.md) §2 |
| `run_spec_hash`, resolved world size and parallel config per attempt | Scheduler |
| `dataset_version` manifest hashes per binding | §5 |
| Custom component source hashes | Component registry |
| Container **image digest** (`sha256:…`, not a tag) | Agent at launch |
| Python lockfile hash (`uv.lock`/pip freeze inside the image), key library versions (torch, CUDA runtime, cuDNN, NCCL) | Captured by the runtime at start |
| Platform version (git commit of `platform_runtime`) | Build metadata |
| Seeds (global, data order, per-rank derivation rule), determinism flag | Recipe + Runner |
| Hardware per attempt: GPU model(s), driver version, CPU model, node IDs, interconnect | Agent inventory |
| Environment variables that affect numerics (`CUBLAS_WORKSPACE_CONFIG`, `NCCL_*` subset) | Runner |
| Source run/checkpoint if forked or resumed | Lineage |

- **"Reproduce run" action:** creates a new run with the same graph version, recipe version, dataset versions, image digest and seeds. It warns if the hardware class differs and explains what that means: bitwise equality is not expected across hardware ([d13](d13-training-execution.md) §8).
- **Exported projects** ([d12](d12-codegen-and-sync.md)) include this record as `reproducibility.json`.

**Implemented today (ISS-0093, ISS-0111):**
- **Input content hashes.** `resolve_job_inputs` lists each step's input fields with their artifact kind
  (`job.metadata["hash_inputs"]`). The storage hook around every handler (`core/platform/storage/step_artifacts.py`), once
  the inputs are local and before the handler runs, stores `input_hashes` (field to `{kind, path, sha256}`) on the job and
  the step result, so the step snapshot keeps them even when the step fails. A file's hash is the sha256 of its bytes
  (read in 1 MiB chunks); a folder's is the sha256 over `<relative path>\0<file sha256>\n` lines sorted by path
  (symlinks skipped), so listing order does not matter. File hashes are cached per process by (real path, size, mtime);
  `core/platform/storage/content_hash.py`. Hub model names and unreadable paths are not hashed.
- **Environment.** When a run starts, the orchestrator stores `environment` in its snapshot
  (`core/platform/environment.py` `RunEnvironment`): the code version (`BUILD_COMMIT`, set by the image build, else
  `git rev-parse HEAD`, else the package version), Python, torch, transformers, peft and numpy versions, device, GPU name
  and count, and the CUDA build. It is the starting process's environment; in `shared_memory` mode workers run the same
  image.
- **Where it shows.** `GET /pipelines/executions/{id}/record` (`sha256` per input, a `code_commit` input, `software`,
  `hardware`, checks `inputs_pinned` and `environment_recorded`) and `GET /models/{name}/versions/{v}`
  (`reproducibility.code_version`, `environment`, `data_hash` of the training data). Not yet: the determinism flags,
  graph/recipe/lock-file/image hashes, and hashes on lineage nodes.

Difficulty: capture is Straightforward. *Guaranteeing* re-runnability long-term needs image and blob retention for referenced runs: Substantial engineering (policy and storage cost).

---

## 9. Model registry and stages

- **Entities:**
  - A registered model has versions. Each version points to a committed **consolidated** artifact (weights in safetensors + MGIR graph version + signature + optional exports such as ONNX or TorchScript/`torch.export`), plus the run and checkpoint it came from.
  - **Lifecycle labels:** use **aliases** (`candidate`, `staging`, `champion`) and tags rather than fixed stages. This follows MLflow's move from stages to aliases, and supports multiple concurrent deployments.
  - Promotions are recorded in `audit_log` and can require an approval (role-based, [d17](d17-security-and-isolation.md)).
- **Where it lives:** Postgres tables are the source of truth. The MLflow Model Registry is mirrored through the tracker interface for users who use MLflow tooling. Decision rationale: the registry must reference platform entities (graph versions, dataset versions, deployments) that MLflow does not model.
- **Evaluation linkage:** evaluation runs reference a model version and a dataset version, and write metrics to the model version's evaluation table. That table backs model comparison (module H).
- **Deployment:** `deployments` reference a model version, never a raw path. The existing Docker serving (`core/engines/ml/serving/deploy.py`) is adapted to take a model version: it pulls weights from object storage into the image or container at start.

Difficulty: Straightforward (schema and UI). Signature inference for arbitrary graphs relies on MGIR input/output specs: Straightforward once [d09](d09-graph-ir.md) exists.

---

## 10. Migration from the current state

| Step | Change | Compatibility |
|---|---|---|
| 1 | Add Postgres to both Docker Compose files; Alembic migrations for `projects`, `pipelines`, `pipeline_executions`, `run_steps`, `artifacts`, `lineage_edges`; switch `DATABASE_URL` default to Postgres in Compose | SQLite default remains for tests |
| 2 | **Dual-write** pipeline execution state: the orchestrator's event handlers (`on_node_started/completed/failed`, `on_pipeline_*`) write to Postgres as well as Redis. History pages read from Postgres. The Redis TTL state stays as a cache. | UI unchanged |
| 3 | Add MinIO; introduce an `ArtifactStore` interface (`put`, `get`, `commit`, `open_local`). Handlers keep producing local paths, then a post-step hook uploads and commits them, recording artifact ids in `run_steps.outputs`. `artifact_resolver.py` resolves artifact ids to local paths through the node cache (download if missing). | Bind mounts still work in the local profile; remote workers no longer need them |
| 4 | Backfill importer: scan `backend/models/training/*/training_summary.json`, `data/processed/*`, `data/evaluations/*`, `data/deployments/*`; create dataset versions (manifest over existing files, CAS upload), runs (state `imported`, metrics from the summary, seed from `params`) and artifacts; mark reproducibility fields as unknown. | One-off, idempotent by content hash |
| 5 | Wire the `ExperimentTracker` (MLflow on Postgres backend store + MinIO artifact store) into the training handlers via the `RunHooks` shim ([d13](d13-training-execution.md) §4). Fixes the unused `use_mlflow` flag. Move `./mlruns` file store to server mode. | Existing `mlruns/` content can be ignored or imported |
| 6 | Introduce dataset versioning: every preprocessing/tokenization output becomes a `dataset_version`; uploads (`POST /preprocessing/upload`) create versions | Paths still resolvable |
| 7 | Graph versions, recipe versions and the registry arrive with Model Studio ([d09](d09-graph-ir.md)) and the new Runner ([d13](d13-training-execution.md)) | n/a |
| 8 | Remove Redis as a record (state TTL), keep it for hot paths only | After dual-write proves stable |

---

## 11. Capability classification

| Capability | Class |
|---|---|
| Postgres metadata model, migrations, dual-write from the existing orchestrator | Straightforward |
| MinIO/S3 artifact store with commit protocol | Straightforward to Substantial |
| Content-addressed dataset manifests, diff, GC | Substantial engineering (moderate) |
| DVC / lakeFS / HF Hub import and export adapters | Straightforward each |
| MLflow behind a tracker interface; live charts | Straightforward |
| High-volume metric ingestion with downsampling (many ranks, per-layer series, large sweeps) | Substantial engineering |
| Comparison, parallel coordinates, parameter importance | Straightforward |
| Complete lineage across data pipeline, training, evaluation and deployment | Substantial engineering |
| Checkpoint retention and GC; sharded checkpoint consolidation | Substantial engineering |
| Reproducibility record capture | Straightforward |
| Long-term guaranteed re-runnability (image and blob retention) | Substantial engineering |
| Model registry with aliases, approvals, deployment linkage | Straightforward |
