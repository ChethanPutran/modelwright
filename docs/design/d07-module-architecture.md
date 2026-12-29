# D07: Detailed module architecture

Purpose: for each module (A–H, plugins, frontend shell), define responsibilities, internal components, data objects, API surface, events, dependencies, and the backend package each one lives in, with migration notes from today's packages.

Status: draft

This document details the containers in [d06-high-level-architecture.md](d06-high-level-architecture.md). Event names, the event envelope and the ownership rules come from d06 §4. API paths are a sketch; the normative API and plugin contracts are in [d18](d18-api-and-plugins.md). All paths below are under `/api/v1`.

## 0. Proposed backend package layout

```
backend/src/
  backend/                      # control plane (FastAPI app); never imports torch at module import time
    main.py                     # app shell (kept)
    api/
      routes/                   # thin HTTP layer, one file per resource
        projects.py graphs.py catalog.py datasets.py data_graphs.py
        workflows.py runs.py recipes.py compute.py experiments.py
        models.py deployments.py plugins.py runtime.py
        legacy/                 # today's per-stage routes, kept until the UI migrates
      websocket.py              # kept; adds topic subscriptions
    platform/                   # cross-cutting: auth, projects, events, storage clients
      auth/ projects/ events/ (outbox, relay, bus) storage/ (db models, migrations, object store, redis)
    graph/                      # module B + C: MGIR, catalog, shape inference, validation
    codegen/                    # module D: lowering, import, sync, project export
    data/                       # module A: datasets, manifests, connectors, profiling, data-graph stages
    workflow/                   # evolved core/pipeline/engine: DAG executions of data/workflow graphs
    runs/                       # module E (control side): recipes, run specs, run state machine
    compute/                    # module F: inventory, scheduler, backends (local, ray, k8s, flower)
    tracking/                   # module G: tracking facade (MLflow), lineage, comparisons
    serving/                    # module H: evaluation suites, export, registry, deployments
    plugins/                    # plugin loader, manifests, registry
  platform_runtime/             # installed in run images; no FastAPI or DB deps
    bundle.py                   # load run bundle (generated code, recipe, manifests)
    loops/                      # supervised, custom_steps, federated client
    distributed/                # DDP/FSDP setup, torch.distributed.checkpoint I/O
    data/                       # manifest → DataLoader / Ray Data / streaming shards
    report.py                   # metrics, logs, progress to Redis streams + MLflow
    control.py                  # pause/stop polling (port of core/pipeline/engine/control.py)
  plugins_firstparty/
    text_lm/                    # today's core/engines/ml + core/engines/data_collection, repackaged
    vision/ audio/ tabular/ ... # later
```

Rules:

1. **Dependencies go one way.** `api → modules → platform`. Modules call each other only through each module's `service.py` public interface; they never touch each other's tables.
2. Each module has the same shape: `models.py` (Pydantic DTOs), `tables.py` (SQLAlchemy), `service.py` (public interface), `events.py` (event types it emits), and `internal/`.
3. `platform_runtime` is the only code that runs inside sandboxes, besides generated code and plugins. It is versioned and published with the platform, so a run records the runtime version it used.

## A. Data Studio (`backend/data/`)

**Responsibilities:**

- dataset registration, import and upload;
- connectors to external storage and public hubs;
- content-addressed versioning;
- profiling, previews and quality checks;
- splits;
- the *data pipeline graph*: its stages and their definitions. Executing a data graph is done by `workflow/`.

**Internal components:**

- `connectors/`: local upload (multipart, pre-signed URL), S3/GCS/Azure via `fsspec`, HF Hub, Kaggle, URL, plus today's scrapers (moved into the `text_lm` plugin as a connector).
- `manifests/`: builds a manifest per version: a Parquet table of `sample_id, uri, sha256, size, modality, split, label_ref, metadata…`, plus a `dataset_version.json` that holds the schema, parent version, the transform that produced it, and the root hash.
- `modalities/`: per-modality schema, reader, preview renderer and statistics (image, audio, video, text, tabular, time series, graph, point cloud/mesh). Each is a plugin interface; the core ships image, text and tabular.
- `profiling/`: statistics jobs (class balance, size distributions, nulls, duplicates, drift between splits), run as workflow steps.
- `quality/`: validation rules (Pandera-style for tabular, decode checks for media), leakage heuristics (cross-split exact/near duplicates, group overlap, temporal ordering).
- `stages/`: built-in data-graph stages (filter, map/transform, augment, split, dedup, tokenize, sample, join, label-import). Every stage declares typed ports: `Dataset[modality, schema]`.

**Key data objects:** `Dataset`, `DatasetVersion` (immutable: `root_hash`, `manifest_uri`, `schema`, `parent_ids`, `produced_by_run`), `Connector`, `DataGraph` (an MGIR document with `kind=data`, see [d09](d09-graph-ir.md)), `Profile`, `QualityReport`, `LabelSchema`.

**API sketch:**

```
POST   /projects/{p}/datasets                       create (empty or from connector)
POST   /datasets/{d}/uploads                        start multipart → pre-signed URLs
POST   /datasets/{d}/versions                       commit staged files → DatasetVersion
GET    /datasets/{d}/versions/{v}                   metadata + schema + stats
GET    /datasets/{d}/versions/{v}/samples?split=&q= paged preview (pre-signed blob URLs)
POST   /datasets/{d}/versions/{v}/profile           async → profile report
GET    /datasets/{d}/versions/{a}/diff/{b}          added/removed/changed samples
POST   /connectors   GET /connectors/{c}/browse     external storage
POST   /imports {source: "hf"|"kaggle"|"url", ref}  async import → DatasetVersion
```

Data graphs use the generic graph endpoints (`/graphs?kind=data`) and run via `/workflows/executions`.

**Events:**

- Emits `dataset.version_created`, `dataset.profiled`, `dataset.quality_failed`.
- Consumes `execution.finished`: it registers output datasets of data-graph executions as new versions, with lineage to the execution.

**Dependencies:** `platform/storage` (object store, DB), `workflow` (to run data graphs), `plugins` (modalities, stages, connectors).

**Migration notes:**

- `core/engines/ml/modalities/text/preprocess.py`, `core/engines/ml/modalities/text/tokenizer.py` and `core/engines/ml/modalities/text/corpus.py` become stages in the `text_lm` plugin.
- `core/preprocessing/` and `core/tokenization/` config models become those stages' parameter schemas.
- `core/engines/data_collection/` becomes the `web_text` connector (scrapers and their per-scraper pause/stop stay).
- `POST /preprocessing/upload` is replaced by `/datasets/{d}/uploads`.
- `core/engines/datasets/` is reviewed and merged into `data/modalities/text`.

## B. Model Studio (`backend/graph/`, catalog and editing side)

**Responsibilities:**

- the MGIR document model;
- graph drafts and versions;
- the component catalog;
- subgraph definitions;
- edit operations (JSON-Patch with revisions);
- import entry points (delegated to `codegen/`);
- activation inspection requests.

**Internal components:**

- `ir/`: MGIR schema (Pydantic, mirrored as JSON Schema for the frontend). Nodes have typed ports, parameters and a `component_ref@version`; edges carry tensor flow; there are `subgraph` definitions and instances, `custom_code` nodes, and structural nodes (`Repeat`, `Scan`, `Cond`, from the 24-month scope). Defined in [d09](d09-graph-ir.md).
- `catalog/`: resolves component manifests from built-ins and plugins and snapshots catalog versions per graph version, so old graphs keep their semantics.
- `drafts/`: mutable working copy per user and graph, with a revision counter; patches are validated against the schema; commits freeze an immutable, content-hashed `GraphVersion`.
- `templates/`: architecture templates (ResNet, U-Net, Transformer encoder/decoder, VAE, GAN pair, DDPM U-Net, GCN). These are ordinary graph versions in a public project, not special code.
- `inspect/`: submits a short *inspection run* (one forward pass on a sample batch with hooks) and returns activation summaries (shape, dtype, min/max/mean, histogram, sample images).

**Key data objects:** `Graph` (id, project, kind ∈ {model, data, workflow}), `GraphDraft`, `GraphVersion` (content hash, MGIR JSON in Postgres JSONB; large ones go to the object store), `ComponentManifest`, `SubgraphDef`.

**API sketch:**

```
GET    /catalog/components?kind=model&q=           manifests (ports, params schema, ui hints)
GET    /catalog/components/{id}@{ver}
POST   /projects/{p}/graphs {kind, name, from_template?}
GET    /graphs/{g}/draft                            MGIR + rev
PATCH  /graphs/{g}/draft {base_rev, ops[]}          → {rev, diagnostics, shapes}
POST   /graphs/{g}/commit {message}                 → GraphVersion
GET    /graphs/{g}/versions  GET /graphs/{g}/versions/{v}
GET    /graphs/{g}/versions/{a}/diff/{b}            structural diff
POST   /graphs/{g}/versions/{v}/inspect {dataset_version, n}  async
```

**Events:** emits `graph.draft_updated` (for other open sessions) and `graph.version_committed`. Consumes `plugin.installed` and `plugin.disabled`, which invalidate the catalog cache and mark drafts that use a disabled component.

**Dependencies:** `plugins` (component manifests), `graph/validate` (module C), `codegen` (import and code view), `runs` (inspection runs).

**Migration notes:**

- New package. `core/engines/runs/models.py` already has `VisualNode`/`VisualEdge`/`NodePosition`; these become the `ui` block of MGIR nodes (position, collapsed, colour).
- `core/models/` (GPT/BERT/BART/ViT/VLM classes) is not ported. Equivalent architectures come back as templates, and HF models come back through import.

## C. Tensor and graph validation (`backend/graph/validate/`)

**Responsibilities:** all static checks on graph versions and drafts; shape and dtype inference; device checks; memory estimates; human-readable diagnostics with fix suggestions.

**Internal components:**

- `structural.py`: cycles (except through structural nodes), missing required inputs, port type mismatches, unused outputs (a warning), and subgraph interface consistency. It generalises `core/pipeline/engine/dag_validator.py`, which handles pipelines.
- `params.py`: JSON Schema validation of node parameters, plus cross-field rules from manifests.
- `shapes/`:
  - a symbolic dimension engine (SymPy-backed expressions; constraints collected per graph);
  - per-component shape rules, declared in manifests as expressions or as Python functions for built-ins;
  - propagation in topological order;
  - custom-code nodes either declare a signature or are inferred in the validation sandbox with meta tensors.
- `dtypes.py`: dtype propagation and promotion rules; AMP compatibility.
- `devices.py`: per-backend op support tables (cpu, cuda, mps, rocm), bf16/fp8 capability by compute capability, and export-target support (ONNX opset, ExecuTorch).
- `memory.py`: parameter and gradient bytes, optimizer state by optimizer type, an activation estimate with checkpointing and FSDP sharding factors, and a range output. An optional *measured* mode runs a meta-device pass plus one real step in a sandbox.
- `explain/`: maps each diagnostic code (`E_SHAPE_MISMATCH`, `E_DTYPE`, `W_UNBOUND_DIM`, …) to a message template and fix suggestions, expressed as JSON-Patch ops the UI can apply in one click.

**Key data objects:** `Diagnostic {code, severity, node_ids, port, message, details, fixes[]}`, `ShapeMap {port_ref → [dim expr]}`, `ConstraintSet`, `MemoryEstimate {params, grads, optimizer, activations_low/high, per_device}`, `ValidationReport` (cached per `(graph_version, recipe_version?, compute_spec?)` hash).

**API sketch:**

```
POST /graphs/{g}/draft/validate {bindings: {batch: 32, seq_len: "S"}}   sync, inline in PATCH too
POST /graphs/{g}/versions/{v}/validate {recipe?, compute_spec?}         may be async (sandbox)
POST /graphs/{g}/versions/{v}/estimate {recipe, compute_spec}           memory/time estimate
```

**Events:** emits `graph.validated`. Consumes nothing; it is pure computation.

**Dependencies:** `graph/ir`, `plugins` (shape rules), sandbox pool (from `compute/`, for custom-code inference).

**Migration notes:** new; borrows only the DAG checks.

## D. Code generation and synchronization (`backend/codegen/`)

**Responsibilities:**

- MGIR → PyTorch source (lowering);
- standalone project export;
- code → MGIR import;
- round-trip of edits in synchronised regions;
- other lowerings (JAX) as later backends.

**Internal components:**

- `lower/torch/`: emits one module per subgraph definition plus a top-level `nn.Module`. It uses `libcst` to build code; names come from node labels; each emitted statement carries a stable `# mgir:<node_id>` marker in structured regions; custom-code nodes are inlined verbatim as methods or helper modules. Output is deterministic, so the same graph version gives byte-identical code, which allows caching by hash.
- `lower/training/`: renders the training recipe into `train.py` using `platform_runtime` loops, or into plain PyTorch for standalone export, so that exported projects have no platform dependency.
- `export_project/`: generates `pyproject.toml`, a lockfile, `model/`, `data/` loaders for the manifests, `train.py`, a README, and the MGIR JSON alongside.
- `import/`: `torch.fx` symbolic trace and `torch.export` → ATen/module graph → pattern-match to catalog components → collapse `nn.Module` hierarchy into subgraphs → wrap unmatched regions as custom-code nodes. HF `transformers` models get dedicated mappers for common families.
- `sync/`: parses edited generated code with `libcst`; changes inside markers are mapped to MGIR patches (parameter literals, component swaps within the known set, custom-code bodies); unmapped structural edits become custom-code nodes after the user confirms. Detail in [d12](d12-codegen-and-sync.md).

**Key data objects:** `CodeBundle {graph_version, files{path→content}, hash, source_map{node_id→spans}}`, `ImportReport {matched, wrapped_as_custom, warnings}`, `SyncResult {patch_ops[], demoted_regions[]}`.

**API sketch:**

```
GET  /graphs/{g}/versions/{v}/code?target=torch          CodeBundle (cached)
POST /graphs/{g}/draft/code-sync {base_rev, files}       → SyncResult (preview), then apply
POST /projects/{p}/imports/model {source: file|git|hf, entry, example_inputs}  async → Graph
POST /exports/project {graph_version, recipe_version, dataset_versions}       async → zip artifact
```

**Events:** emits `codegen.import_finished` and `codegen.export_ready`.

**Dependencies:** `graph`, `plugins` (each component manifest supplies its torch lowering template), sandbox pool (imports run user code: tracing executes `forward`).

**Migration notes:** `core/pipeline/engine/code_generator.py` is retired. It writes scripts that drive the pipeline engine; it is not model code.

## E. Training Studio (`backend/runs/` control side, `platform_runtime/` execution side)

**Responsibilities:**

- training recipes, versioned and separate from the architecture;
- run specs;
- the run state machine;
- checkpoint index;
- hyper-parameter sweeps (a parent run with child runs);
- custom loops;
- distributed strategy selection (resolved together with `compute/`).

**Internal components:**

- `recipes/`: recipe schema.
  - `loop`: `supervised`, `custom_steps`, `federated`.
  - `models`: graph-output bindings. A GAN binds `G` and `D` subgraphs.
  - `optimizers[]`, each bound to parameter groups.
  - `schedulers[]`, `losses[]` (loss components, or a loss subgraph).
  - `precision`, `grad_accum`, `clip`, `checkpoint {every, keep, on_preempt}`, `early_stopping`, `seed`, `determinism`, `callbacks[]` (plugin refs), `eval {every, metrics[]}`.
  - `custom_steps` takes user step functions as code blocks (`def train_step(ctx, batch)`), edited in Monaco, run sandboxed.
- `runs/state.py`: states are `draft → queued → provisioning → running ⇄ paused → (recovering → running) → succeeded | failed | cancelled`. Transitions are idempotent and event-sourced into a `run_event` table.
- `runs/spec.py`: freezes a `RunSpec` at submission: graph version, recipe version, dataset versions, compute spec, environment (image digest plus lockfile hash), `platform_runtime` version, and plugin versions.
- `sweeps/`: grid, random and Bayesian search (Optuna), submitting child runs and receiving their metrics. Ray Tune is considered when the Ray backend is in use.
- `platform_runtime/loops/`:
  - the `supervised` loop (AMP, accumulation, clipping, schedulers, early stopping, checkpointing via `torch.distributed.checkpoint`);
  - `custom_steps` (calls user functions with a context that holds models, optimizers, scaler, logger and distributed info);
  - `federated_client` (later).
  - The strategy wrapper (none/DDP/FSDP2) is applied by `platform_runtime/distributed/`.

**Key data objects:** `TrainingRecipe`, `RecipeVersion`, `RunSpec`, `Run`, `RunEvent`, `Checkpoint {run, step, uri, sharded, metrics}`, `Sweep`.

**API sketch:**

```
POST /projects/{p}/recipes   PATCH /recipes/{r}   POST /recipes/{r}/versions
POST /runs {kind: train|eval|export|inspect|batch_infer|data, spec}   → 202 {run_id}
GET  /runs?project=&state=&graph=   GET /runs/{id}   GET /runs/{id}/events
POST /runs/{id}/{pause|resume|stop|cancel}
POST /runs/{id}/resume-from {checkpoint_id, overrides?}   → new run linked as child
GET  /runs/{id}/checkpoints
POST /sweeps {base_spec, search_space, objective, budget}
```

**Events:**

- Emits `run.submitted`, `run.state_changed`, `run.checkpoint_saved` and `sweep.trial_finished`.
- Consumes `sched.allocated`, `sched.preempted` and `worker.lost`, plus `runtime.*` from the per-run streams `run:{id}:events` and `run:{id}:metrics`.

**Dependencies:** `graph` (validation), `codegen` (bundle), `data` (manifests), `compute` (placement), `tracking`.

**Migration notes:**

- `core/engines/ml/modalities/text/trainer.py` becomes an `hf_causal_lm` / `hf_masked_lm` recipe template in the `text_lm` plugin. It must start honouring the checkpoint, scheduler and early-stopping fields that it ignores today.
- `core/engines/ml/training/config.py` is mined for recipe fields.
- `core/finetuning/` (LoRA) becomes a recipe option (`adapters: lora`) for imported HF graphs.
- `core/features/training/trainer.py`, `core/tasks/` and `core/rag/` are archived.

## F. Compute and orchestration (`backend/compute/`)

**Responsibilities:**

- inventory of pools and nodes;
- node agent registration;
- resource estimation (with module C);
- placement and gang allocation;
- quotas and priorities;
- execution backends;
- sandbox lifecycle;
- failure detection;
- cost metering.

**Internal components:**

- `inventory/`: `ComputePool` (a local pool, a Ray cluster, a Kubernetes namespace via KubeRay, later a Slurm partition) and `Node` (CPU, RAM, GPUs with model/VRAM/compute capability, interconnect group, labels, cost/hour). It is populated by agents (local/BYO nodes) and by backend APIs (Ray `cluster_resources`, Kubernetes node lists).
- `agent/`: a process on each BYO machine. It runs the resource probe (from `core/pipeline/execution/resource_manager.py` plus NVML), a heartbeat (from `engine/orchestration` `WorkerHeartbeat`), and a container launcher (Docker/containerd with the gVisor `runsc` runtime). It authenticates with a node token.
- `scheduler/`: a queue per pool with priorities and quotas. Placement filters on accelerator type, VRAM ≥ the estimate, and same interconnect group for DDP/FSDP. It does gang allocation for multi-rank runs and best-fit packing. Preemption is optional (it requires `checkpoint.on_preempt`). It reuses the memory-reservation idea of `core/pipeline/engine/scheduler.py`, generalised to multi-resource vectors. Details are in [d15](d15-scheduling-and-recovery.md).
- `backends/`:
  - `local`: today's Redis Streams worker pool, extended to launch containers;
  - `ray`: Ray Jobs API plus Ray Train `TorchTrainer` for DDP/FSDP; placement groups for gang scheduling;
  - `k8s`: a `RayJob` custom resource via KubeRay, with Kueue for quota;
  - `flower` (later): a SuperLink job plus client registration.
  - All implement `launch / signal / status / logs / teardown`.
- `sandbox/`: image resolution (base image + project lockfile → built image, cached by hash), runtime class (runc, runsc, kata), scoped credentials (object-store prefix policy, run token), network policy, and limits.
- `recovery/`: heartbeat timeouts, exit-code classification (OOM, NCCL error, preempted, user error), and restart policy. It applies the latest-checkpoint resume.
- `metering/`: GPU-seconds and node-hours per run × price → cost per run and project.

**Key data objects:** `ComputePool`, `Node`, `NodeHeartbeat`, `ComputeSpec`, `ResourceEstimate`, `Allocation {run, pool, nodes, gpus, gang_id}`, `Quota`, `CostRecord`, `EnvironmentImage`.

**API sketch:**

```
GET  /compute/pools   POST /compute/pools {type: local|ray|k8s, connection}
GET  /compute/nodes   POST /compute/nodes/register (agent, node token)   DELETE /compute/nodes/{n}
POST /compute/estimate {graph_version, recipe_version, compute_spec}
GET  /compute/queue?pool=   GET /compute/usage?project=&from=&to=
POST /compute/environments {base, lockfile}  → image build (async)
POST /runtime/agents/heartbeat   (agent → control plane, node token)
```

**Events:**

- Emits `node.joined`, `node.lost`, `sched.allocated`, `sched.released`, `sched.preempted`, `worker.lost` and `env.image_ready`.
- Consumes `run.submitted`, `run.state_changed` and agent heartbeats.

**Dependencies:** `platform/storage`, Redis (streams, leases). `compute` does not import `graph`: the `/compute/estimate` route composes `graph.validate.memory` (bytes needed) with `compute.quote` (where it fits, what it costs) in the API layer, which avoids a cycle, since `graph` and `codegen` use `compute/sandbox`.

**Migration notes:**

- `core/pipeline/engine/orchestration/` becomes `compute/backends/local/` (tasks, leases, retry and stale-claim logic kept) plus `platform/events/` (the stream primitives).
- `pipeline_bridge.SharedMemoryNodeDispatcher` becomes the local backend's `launch`.
- `core/pipeline/execution/` is merged into `compute/inventory` and `agent`, then deleted.

## G. Experiment management (`backend/tracking/`)

**Responsibilities:**

- the experiment tracking facade;
- live metric fan-out;
- system metrics per run;
- run comparison;
- lineage graph;
- reproducibility records.

**Internal components:**

- `facade.py`: the `Tracker` interface (`start_run`, `log_params`, `log_metrics`, `log_artifact`, `register_model`, `transition`). `MlflowTracker` is the first implementation. Platform run IDs map 1:1 to MLflow run IDs.
- `live/`: consumes the `run:{id}:metrics` stream, downsamples them (LTTB) for the UI, and pushes to WebSocket subscribers. The durable record goes to MLflow.
- `system_metrics/`: the runtime samples NVML/psutil every N seconds per rank and emits them as metrics under the `sys/` prefix.
- `lineage/`: edges `dataset_version → run → artifact → model_version → deployment`, plus `graph_version → run` and `recipe_version → run`. Kept in Postgres and queryable both ways.
- `compare/`: parameter diff (flattened RunSpec), metric overlays, and graph diff via `graph/`.
- `repro/`: renders a run's reproducibility card and a "re-run" action that resubmits an identical spec.

**Key data objects:** `Experiment` (a named group of runs in a project), `MetricSeries` (in MLflow), `LineageEdge`, `ReproRecord`.

**API sketch:**

```
GET /experiments  POST /experiments
GET /runs/{id}/metrics?keys=&downsample=   GET /runs/{id}/logs?rank=&since=
POST /runs/compare {run_ids, metrics}     GET /lineage/{kind}/{id}?direction=up|down
POST /runs/{id}/rerun
```

**Events:** emits nothing core. Consumes `runtime.metric`, `runtime.log`, `run.state_changed` and `run.checkpoint_saved`.

**Dependencies:** MLflow server, `runs`, `graph`, `data`.

**Migration notes:**

- Connect the existing `use_mlflow` flag path. The `mlruns/` directory in `backend/` (a local MLflow file store) is replaced by the MLflow server with a Postgres backend and the object store.
- Today's execution logs and history (`/pipelines/executions/{id}/logs`) are kept and become `/runs/{id}/logs`.

## H. Evaluation and deployment (`backend/serving/`)

**Responsibilities:**

- evaluation suites (task-specific metrics as plugins);
- error analysis artifacts;
- model comparison;
- the model registry facade;
- export to formats;
- deployments (online API, batch inference);
- edge packaging.

**Internal components:**

- `eval/`: `EvalSuite {metrics[], slices[], dataset_version}`. Execution is an `eval` run; per-example predictions are stored as Parquet for slicing; worst-k examples are stored as previews.
- `registry/`: `ModelVersion` over the MLflow registry, with stage/alias (`candidate`, `production`), signature (input/output tensors with shapes from MGIR), and links to the source run and graph version.
- `export/`: `export` runs that produce `torch.export` (`.pt2`), ONNX (dynamo exporter), ExecuTorch (`.pte`) and TensorRT (later). An export target's op support is pre-checked by `graph/validate/devices.py`.
- `deploy/`: targets are `docker` (generalising `core/engines/ml/serving/deploy.py`: a generated FastAPI server from the model signature), `k8s` (Deployment + Service, or Ray Serve), and `edge` (artifact plus benchmark report). Batch inference is a `batch_infer` run over a dataset version, producing a dataset version.

**Key data objects:** `EvalSuite`, `EvalResult`, `ModelVersion`, `ExportArtifact`, `Deployment {target, endpoint, state, resources}`.

**API sketch:**

```
POST /models {from_run, artifact}           GET /models/{m}/versions
POST /models/{m}/versions/{v}/alias {name}  POST /models/{m}/versions/{v}/export {format}
POST /deployments {model_version, target, resources}   GET /deployments  DELETE /deployments/{d}
POST /runs {kind: eval|batch_infer, ...}
```

**Events:** emits `model.registered`, `model.promoted` and `deployment.state_changed`. Consumes `run.state_changed` for eval, export and batch runs.

**Migration notes:**

- `core/engines/ml/modalities/text/evaluate.py` becomes LM metrics in `text_lm`.
- `core/engines/ml/optimization/optimize.py` (int8 dynamic quantisation, pruning, bf16) becomes `optimize` stages/runs.
- `core/engines/ml/serving/deploy.py` is generalised into `deploy/docker`.
- `core/features/deployment/onnx.py` is replaced.
- Cloud targets (2026-12-19; since D27 step 3 in `plugins/modelwright-cloud`, the interface and registry stay in
  `core/engines/ml/serving/cloud/`): `base.CloudTarget` is the interface
  (`push_artifact`, `create_or_update`, `status`, `invoke`, `delete`, `availability`), `ContainerTarget` builds and
  pushes the model server image for SageMaker (`sagemaker.py`, with a `/ping`/`/invocations` shim), Azure ML
  (`azure_ml.py`) and Vertex AI (`vertex_ai.py`); Hugging Face Inference Endpoints (`huggingface.py`) uploads the model
  to a private Hub repository and calls the REST API through an injectable HTTP client. Provider SDKs are imported
  lazily; `registry.catalog()` marks a target unavailable, with the packages to install, when its SDK is missing, and
  the stage catalog shows it disabled with that note. `deploy_to_cloud` runs push, create and the status poll for the
  deployment handler. Credentials are `secret://NAME` references only (`DeploymentConfig.cloud_credentials`), read by
  the step through `with_secrets` and by the Deployments screen through the secret store
  (`core/features/deployment/cloud_endpoints.py`). Live verification is open (ISS-0197); builds through the deploy
  runner are open (ISS-0198). Edge stays in `PLANNED_TARGETS`.

## Workflow engine (`backend/workflow/`): the evolved `engine`

Not a spec module, but the glue for data graphs and end-to-end workflows (for example, ingest → clean → train → eval → register).

- **Keeps:**
  - DAG model;
  - optimizer (parallel levels);
  - FIFO/priority strategies;
  - per-execution/node controls;
  - pending-node settings edits (`PATCH /pipelines/executions/{id}/nodes/{n}/settings`);
  - retry handler;
  - WebSocket notifications.
- **Changes:**
  1. Nodes are MGIR nodes of `kind=data|workflow` with **typed ports**. Explicit edges replace `artifact_resolver`'s nearest-upstream guessing; the `@stage:` reference syntax remains for compatibility.
  2. State persists to Postgres; Redis keeps the hot state and controls.
  3. Handlers become **stage implementations from plugins**. Lightweight stages run in the local backend; heavy stages (train, eval, export) submit **runs** and wait on `run.state_changed`.
  4. The executor stops calling ML code in-process.
- **API:** `/workflows` (definitions are graphs) and `/workflows/executions/*`. The latter is the renamed `/pipelines/executions/*` with the same pause/resume/stop and node actions.

## Plugin system (`backend/plugins/`)

- **Plugin shape:** a Python distribution with one entry point in the group `platform.plugins`, exposing a `Plugin` object. The plugin lists its items, one JSON manifest per item. Each manifest declares its `kind` (model component, workflow step, connector, modality, metric, training loop, exporter, deployment target, compute backend). The names and manifest schema are owned by [d18](d18-api-and-plugins.md) §6.
- **Manifest contents:** id, version, platform API range, permissions (network, GPU), Python dependencies, and per contribution: ports, params JSON Schema, UI hints (icon, colour, group, widget overrides), shape rule, torch lowering template, docs.
- **Loader:** the control plane loads **manifests only**, which are declarative and never import plugin code. Plugin code is imported only inside sandboxes and worker images, built with the plugin installed. Exception: first-party plugins marked `trusted`, whose Python shape rules may run in the API.
- **Registry:** `Plugin`, `PluginVersion`, `Contribution`. Per-project enablement; version pinning recorded in graph versions and run specs.
- **API:** `GET /plugins`, `POST /plugins {source: pypi|git|wheel}` (admin), `POST /projects/{p}/plugins/{id}/enable`, `GET /api/v2/components?kind=…` ([d18](d18-api-and-plugins.md)).
- **Migration:** `core/pipeline/engine/handlers/registry.py` (`build_node_handlers`) and `stage_catalog.py` become the `text_lm` plugin's contributions. The stage field schema documented in `stage_catalog.py` (`text | number | select | multiselect | boolean | slider | artifact`, options with `disabled`/`note`, `options_endpoint`) becomes the UI-hint vocabulary layered on JSON Schema.
- **Normative definitions:** [d18](d18-api-and-plugins.md).

## Frontend shell (`frontend/src/`)

- **Stack:** React 19, MUI (v9 since 2026-12-29) and Vite are kept. Every canvas uses `@xyflow/react` (`reactflow` v11 was removed on 2026-12-29). Added: ELK (`elkjs`, in a web worker), Monaco (`@monaco-editor/react`), TanStack Query for server state, and Zustand for editor state. Recharts is kept for small charts, with a canvas-based chart library for long metric series ([d08](d08-technology-choices.md)).
- **Layout:** a project-scoped app with routes `/p/:project/{data,models,training,runs,experiments,models-registry,deployments,compute,settings}`. Today's `pages/Dashboard` (builder, runs, history, active jobs, logs) moves to `/p/:project/workflows` and `/runs`.
- **Shared graph editor package** (`src/graph-editor/`): one canvas used for the model, data and workflow graph kinds. It provides:
  - node rendering from manifests (ports, parameter forms generated from JSON Schema plus UI hints, reusing the pattern of `StageConfig.jsx`);
  - edge validation hints;
  - subgraph drill-in;
  - ELK auto-layout;
  - minimap;
  - search palette;
  - undo/redo as a JSON-Patch stack;
  - diagnostics overlay;
  - shape labels on edges.
  - Graph-kind specifics are plugged in as "graph kind adapters". Defined in [d10](d10-visual-editor.md).
- **Code pane:** Monaco side-by-side with the canvas. It shows the generated code with source-map highlighting (selecting a node highlights its code and vice versa); editable regions are gated by `/code-sync`.
- **Live data:** one WebSocket client with topic subscriptions, feeding a TanStack Query cache.
- **Migration:** the existing `services/`, `hooks/` and contexts are kept where they work; the pre-existing lint errors flagged in the audit are fixed when the files are touched; `BuilderTab`/`StageBuilderPanel` are replaced by the canvas.

## Cross-module dependency summary

```mermaid
flowchart LR
  api[api] --> graph & codegen & data & workflow & runs & compute & tracking & serving & plugins
  graph --> plugins & compute
  codegen --> graph & compute
  data --> workflow
  workflow --> runs
  runs --> graph & codegen & data & compute & tracking
  serving --> runs & tracking
  compute --> platform
  graph & codegen & data & workflow & runs & tracking & serving & plugins --> platform[platform: auth, events, storage]
```

Cycles are forbidden. Where a lower module needs to react to a higher one (for example, `data` registering outputs of a workflow execution), it does so through events, not imports.
