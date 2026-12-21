# Audit: current system vs. the Universal Visual ML Platform spec

Date: 2026-12-17, updated 2026-12-19 (modalities, layer folders) · Branch: `feat/distributed-shared-memory-orchestration` · Spec: [00-spec.md](00-spec.md)

## Summary

The repository today is an **end-to-end language-model pipeline platform**:

collect → clean → tokenize → train / fine-tune → evaluate → optimize → deploy as a Docker container

- **Data and models:** text (GPT-2-style and BERT-style models), plus tabular data, image folders, time series and audio
  clips trained through Model Studio graphs. Data types, tasks and training backends are registries in `core/engines/ml`
  (2026-12-19, `docs/architecture/modality-generalization.md`); audio and video are featurized into image folders.
- **Hardware:** it runs on one machine on the CPU.
- **Scale-out:** it can spread pipeline steps over several worker processes coordinated through Redis.
- **Coverage:** it covers part of modules A, E, F, G and H of the spec.
- **Gaps:** Model Studio, tensor and graph validation, and code generation (modules **B, C and D**) are the core of the spec. A first slice of each exists (2026-12-18, `feat/model-studio`): a canvas editor over a 35-component core library, symbolic shape validation with fix suggestions, and one-way PyTorch generation. A drawn graph can be trained on tabular data or an image folder from the training stage ("Custom graph (Model Studio)"); the trained model can then be evaluated (accuracy, macro F1, confusion matrix or R², RMSE), optimized (int8, pruning, bf16) and deployed as a `/predict` server.

Status legend:

- **Done**: implemented and exercised end to end.
- **Partial**: some of it works, or the code exists but isn't wired in or tested.
- **Missing**: not started.

## What exists (verified)

| Area | Where | Verified by |
|---|---|---|
| Multi-source scraping (Wikipedia, arXiv, web crawler, Gutenberg, Open Library), with pause/stop per scraper and a live monitor | `backend/src/backend/core/engines/data_collection/` | tests plus a live run |
| Text preprocessing: normalisation, URL and citation stripping, exact and MinHash/LSH near-duplicate removal, language filter, keywords and entities, chunking, train/validation split | `core/engines/ml/modalities/text/preprocess.py` | tests |
| Tokenizer training (BPE, WordPiece, Unigram) | `core/engines/ml/modalities/text/tokenizer.py` | tests |
| LM training: causal or masked objective, from scratch or pretrained, full or LoRA, with pause/stop | `core/engines/ml/modalities/text/trainer.py` | tests and a smoke run |
| Evaluation: loss, perplexity, token accuracy, samples | `core/engines/ml/modalities/text/evaluate.py` | smoke run |
| Optimization: int8 dynamic quantization, L1 pruning, bf16, each with size and latency measured before and after | `core/engines/ml/optimization/optimize.py` | smoke run |
| Docker deployment of a FastAPI model server (`/predict`, and `/generate`, `/fill-mask` for text), plus listing and removal | `core/engines/ml/serving/deploy.py` | live run |
| Evaluation, optimization and `/predict` serving of models trained from Model Studio graphs (tables and image folders) | `core/engines/ml/runtime/graph_runtime.py`, `core/engines/ml/evaluation/graph_model.py`, `core/engines/ml/optimization/graph_model.py` | tests and a live Docker run |
| Evaluation pass criteria (`criteria`, `criteria_passed`), macro/weighted F1, precision and recall, and `run_if` suggestions in the canvas inspector (D22 §4.7) | `core/engines/ml/evaluation/criteria.py`, `core/engines/ml/tasks/metrics.py`, `builder/canvasModel.js` | tests and a headless browser check |
| Modality, task and backend registries (text, tabular, image, time series; language modeling, classification, regression, forecasting, GAN); a `featurize` stage that turns a time series into supervised windows (forecast with the `tcn_forecaster` Model Studio template, sized from the windows, through the "Time-series forecaster" pipeline template) and an image folder into uniform (resized, optionally grayscale and augmented) images; `modality` and `learning_task` fields in the training stage | `core/engines/ml/{registry.py,modalities,tasks,backends.py}`, `core/features/stages/featurize.py` | `tests/ml/` |
| Pipeline engine: dependency graph, scheduler that reserves memory per job, input auto-wiring, pause/resume/stop per run, step and scraper, editing settings of pending steps | `core/pipeline/engine/` | tests |
| Shared-memory/Redis orchestration across worker processes | `core/pipeline/engine/orchestration/`, `docker-compose.yml` | tests |
| Stage catalog served by the backend (fields, options, defaults) | `core/pipeline/engine/stage_catalog.py`, `GET /pipelines/stages` | headless UI check |
| UI: pipeline builder, pipeline runs, history, active jobs, execution logs; survives reload | `frontend/src/pages/Dashboard/` | headless UI check |
| Saved pipelines per project (canvas document, revisions with conflict check, YAML view, latest run drawn on the canvas); project overview (run counts, best headline metric, metric per run, recent runs, storage), activity feed, notifications for finished and failed runs with per-user read state, command-palette search, sidebar counts and executor line, empty states, onboarding checklist (d21 Home and build) | `core/features/workspace/`, `api/routes/workspace.py`, `/pipelines/definitions`, `/projects/{id}/overview` | `tests/api/test_workspace.py` |

A full API run of all 8 stages on the topic "volcanoes" completed in about 35 s. The Docker endpoint answered `/generate`.

## Module A: Data Studio (about 20%)

| Item | Status | Notes |
|---|---|---|
| Text and document datasets | Done | json, jsonl, csv, parquet, txt, directories |
| Image, video, audio, tabular, time-series, graph, 3D datasets | Partial | Training a Model Studio graph reads tabular files (CSV, Parquet, JSONL), image folders (`root/<class>/<image>`, resized and augmented by the `featurize` stage, `core/engines/ml/modalities/image`), time series (windowed by the `featurize` stage, `core/engines/ml/modalities/timeseries`) and audio (WAV class folders turned into log-mel spectrogram images by the `featurize` stage, `core/engines/ml/modalities/audio`, then trained as image classification) and video folders (`root/<class>/<clip>`, sampled into frame image folders by the `featurize` stage, `core/engines/ml/modalities/video`; frame-level classification); graph and 3D are missing (TODO.md); text preprocessing is text only |
| Upload local datasets | Done | Datasets screen: upload by button or drop (files, or a ZIP such as an image folder), list, and a preview of the files and first records (`/datasets`, `GET /datasets/{id}/details`) |
| Dataset statistics | Partial | Tables, time series and text: column types, missing values, distributions, correlations, time range and gaps, trend, seasonality, stationarity, anomalies, text lengths, token estimate, duplicates, vocabulary; with a chosen target column its class balance, baseline score, feature importance and leakage suspects (`core/engines/datasets/profile.py`, `GET /datasets/{id}/profile`, `PUT /datasets/{id}/target`). Images have class balance, sizes and brightness. No splits or lineage counts, no label noise (ISS-0095, ISS-0357) |
| Import from public repositories | Partial | Hugging Face Hub: search, details and import of a dataset's Parquet files as a dataset version, image columns as an image folder, gated datasets with a token from the secret store; the import can be stopped from the Jobs screen (`/data-sources`, `core/features/data_sources/`, d11 §4.3.1); datasets without a Parquet conversion cannot be imported (ISS-0199); Kaggle (secret `USERNAME:KEY`), OpenML and the torchvision image datasets import through `core/features/data_sources/connectors.py` (SDKs optional, tested against fakes only, ISS-0411); Zenodo listed as coming soon (ISS-0149, ISS-0152) |
| Connect external storage | Partial | Storage connections (S3, local folder) per project with a live status check; add, edit and remove from the Sources screen (ISS-0148); S3 and local-folder connections can be browsed (folders, files, paged) and a picked set of files and folders imported as a dataset or a new version (2026-12-21, ISS-0466); GCS (`gs://`, service-account JSON secret) and Azure Blob (`az://`, connection-string secret) connections are checked live too (ISS-0411); GCS and Azure connections cannot be browsed or imported from yet (ISS-0467). Streaming: `s3://` (platform bucket) and `hf://` stage inputs are read shard by shard without a local copy (`ml/runtime/streaming.py`) |
| Synthetic data generation | Partial | Data-pipeline step `synthesize` (`steps/synthetic.py`): seeded noisy copies of table rows, word dropout/swap copies of texts, augmented copies of images; train rows only by default. No generative (model-based) synthesis |
| Annotation and labeling | Partial | Native labeling tasks on image folders and tables: per-labeler queues, class and box annotations, Cohen's kappa agreement, model suggestions with uncertainty order, Label Studio / CSV / COCO export, saving labels as a dataset version (`/labeling-tasks`, `core/features/labeling/`, d11 §8.1; suggestions and saving run as orchestrator jobs, ISS-0200); no Label Studio sync, no text spans or audio (ISS-0145 to ISS-0147, ISS-0154) |
| Cleaning and preprocessing | Done (text) | |
| Augmentation | Partial | Image augment step in data pipelines (flip, rotation, colour jitter; seeded): written as copies, or applied online per training batch by the image trainer's loader transform, which also applies the dataset's normalisation (`core/features/data_pipelines/steps/image_steps.py`, `core/engines/ml/modalities/image/loader_transform.py`, ISS-0157); the `featurize` stage augments offline; no augmentation for other modalities |
| Train/validation/test split | Partial | Data pipelines: train/validation/test, stratified, seeded (`steps/split.py`); the text preprocessing stage still writes train and validation only |
| Visualization and analysis | Partial | A `stats.json` file is written; nothing is shown in the UI |
| Dataset versioning | Partial | Uploads of the same file name are versions of one dataset: version list, statistics, quality checks, samples and diffs per version (`core/engines/datasets/explorer.py`); no immutable version store (ISS-0095) |
| Quality validation and leakage detection | Partial | Duplicate removal (text preprocessing; corrupt and duplicate image removal in data pipelines); train/test leakage by exact and near-duplicate (text shingles, image dHash) and shared groups (`ml/evaluation/leakage.py`): evaluation reports of image classifiers, and the dataset quality check `split_leakage` for image folders with a train/test manifest. Text and table evaluation do not run it (ISS-0412) |
| Node-based data pipeline editor | Partial | DataPipeline screen (`/data-pipelines`): a graph of image and table steps with sampled before/after previews, stats and diagnostics, and a build job that writes a dataset version with provenance (`core/features/data_pipelines/`, d11 §5.5). Palette plus drag, connect and delete on the canvas; table steps run on the built-in engine or pandas (the pipeline's framework; ISS-0358); Spark is not offered (ISS-0358). Few step types; no Hub source, joins or custom code (ISS-0155) |

## Module B: Model Studio (about 20%)

First slice, 2026-12-18: `core/engines/model_studio/` (backend), `frontend/src/pages/ModelStudio/` (route `/studio/models`). See [d09](d09-graph-ir.md), [d10](d10-visual-editor.md), [d12](d12-codegen-and-sync.md).

| Item | Status | Notes |
|---|---|---|
| Visual graph editor (drag, drop, connect) | Partial | `@xyflow/react` canvas: palette, inspector generated from each component's JSON Schema, multi-port nodes, undo/redo, multi-select, ELK layered layout in a Web Worker. Subgraphs open in their own view; no in-place collapse yet |
| Classical ML estimators (scikit-learn) as components | Partial | 24 `estimator.*` components (2026-12-21, `core/engines/model_studio/estimators.py`, d09 §9.x): scalers, PCA, linear and logistic regression, ridge, lasso, elastic net, trees, random forest, histogram gradient boosting, SVM, k-NN, naive Bayes, k-means, and optional xgboost and lightgbm (unavailable until installed). One chain per graph, no mixing with neural-network layers (`E-EST-*` diagnostics); readable scikit-learn code generation; a separate trainer with pause and stop between chunks and folds, cross-validation and skops model files; evaluation, batch inference and a torch-free `/predict` server. Gaps: ISS-0395 to ISS-0399 (single-call fits are not interruptible, no encoders or imputers, ONNX needs skl2onnx, no live Docker run). |
| Component library | Partial | 40 core components (35 layers and ops, 5 losses): Linear; Conv1d/2d, ConvTranspose2d, pooling; LSTM/GRU/RNN; self-attention, Transformer encoder layer; Embedding; BatchNorm, LayerNorm, GroupNorm, RMSNorm; Dropout; activations; flatten/reshape/permute/mean/select; add/mul/matmul/concat. Losses: cross-entropy, MSE, L1, Huber, BCE-with-logits, used through an objective graph. Component packs (`component_packs.py`) add a diagonal state-space layer, a TCN block (dilated causal Conv1d with a residual), diffusion timestep embedding, VAE reparameterize and KL, graph convolution, ViT patch embedding and class token, and accuracy/MAE metrics; `component_packs_flow_pointcloud.py` adds the flow layers ActNorm, affine coupling and invertible 1x1 (each returns the output and a per-sample log-determinant) and the point-cloud layers shared MLP, max-pool over points, farthest-point sampling and kNN grouping. Plugins can add more (see Plugin system). Data modalities `graph` and `point_cloud` featurize raw graphs and clouds into descriptor tables (`ml/modalities/{graph,point_cloud}`); no native message-passing or PointNet layers (ISS-0413) |
| Branching, merging and residual connections; reusable subgraphs | Done | Branching, merging and residuals work. Definitions are reusable subgraphs: group a selection, edit, reuse from the palette, expand; validated with the instance's arguments and incoming types; generated as their own `nn.Module` classes |
| Tensor shape inspection and intermediate outputs | Done | Every edge shows its inferred shape (symbolic and at example sizes). The tensor inspector runs one batch of an uploaded dataset through a revision and records each module's output and parameter statistics, histograms and per-head attention maps (`core/engines/model_studio/inspector.py`, 2026-12-19; limits in ISS-0124) |
| Import existing models | Partial | Hugging Face (and torchvision or timm when installed) models import as graphs (2026-12-19, `core/engines/model_import/`): built on the meta device from the config, library layers become components, attention blocks and unmapped parts opaque `external` nodes, weights bound where nodes map exactly (ISS-0175). No Python-file import (sandbox, ISS-0181); graphs with external nodes cannot train until they are replaced |
| Custom Python/PyTorch components | Partial | Write, test and register per project (`core/engines/model_studio/custom_components.py`, 2026-12-19): the test runs one forward pass in a limited child process (T0) or a hardened throw-away Docker container (T1, `custom_sandbox.py`, `CUSTOM_CODE_ISOLATION=container`, required with auth on; through the deploy runner when set; ISS-0122) and checks the declared shape rule (d17 §4.4). Registered components are in the palette and usable in graphs (`custom_lowering.py`, ISS-0123): validation, codegen, dry-run through the test runner at the isolation tier, and training where the policy allows custom code in process (auth off, process tier); container training, serving under the policy and older versions are open (ISS-0206) |
| Comments on graph nodes | Done | Threads pinned to node uids with replies, @mentions and resolve, per graph and project (`core/engines/model_studio/comments.py`, 2026-12-19). Live co-editing done (ISS-0121, 2026-12-19): a WebSocket room per graph (`core/engines/model_studio/live.py`) with avatars, cursors, node tags, server-validated versioned edits (last writer wins per node field), comment pushes, and Redis pub/sub across API processes; limits in ISS-0203 |
| Saved graphs with revisions | Done | File store under `var/models/graphs/` (Postgres later, ISS-0004). Revisions record their number and author; `GET /model-graphs/{id}/diff` compares two revisions (nodes by uid, settings, wiring, size) and `/runs` lists the runs that trained each revision (2026-12-19) |

Assistant (2026-12-20, `core/features/assistant/`, d21 "Assistant"): a chat on the Pipeline Canvas and in Model Studio, answered by Claude (Anthropic API, `ANTHROPIC_API_KEY`) with read-only tools over the project's stage catalog, runs, datasets, model graphs and validation. It drafts steps checked against the stage catalog; the user applies them, the assistant never writes. Replies stream token by token over SSE (`POST .../messages/stream`, 2026-12-21, ISS-0216 closed). Partial: the integration is tested only against a fake client, never live (ISS-0217).

Classroom (2026-12-21, `core/features/classroom/`, `/classroom`): a course per project with students, assignments, submissions linked to runs (the metric is read from the run's training step) and models, results, and bundles published from finished exports; instructors are maintainers and above. Gaps: reminders, roster sync, metered GPU hours (ISS-0484).

SDK and CLI (2026-12-21, `sdk/`, package `modelwright-sdk`, import `modelwright`, command `mw`): an httpx client for pipelines (save, run, code), runs (list, status, logs, wait, control), datasets, models and deployments; `GET /pipelines/definitions/{id}/code?format=python` writes SDK code; `GET /sdk` lists the clients (ISS-0101, ISS-0105, ISS-0084 closed; ISS-0481).

Training a drawn graph works (2026-12-18): "Train" in Model Studio opens the builder with a training stage set to "Custom graph (Model Studio)", and `core/engines/model_studio/trainer.py` trains it on tabular data or an image folder (d13 status note). Language models still use the GPT-2-style and BERT-style path.

## Module C: Tensor and graph validation (about 35%)

`core/engines/model_studio/validator.py` runs the d09 §11 passes P1 (structure: missing or doubled inputs, cycles, dead nodes, unknown components), P2 (parameter schema and cross-field rules), P3 (symbolic shapes and dtypes with sympy, assumptions as warnings) and P6 (parameter count, weights, activation and training-memory estimate). Diagnostics use the d09 codes and carry machine-applicable fixes (set a parameter, insert an adapter, change an input dtype). P7, the dry-run, builds the generated module and runs it on the `meta` device. Incremental validation: `NodeCache` memoises each node's parameter check and shape rule by (component, parameters, input types), so an edit re-runs only the edited node and the downstream nodes whose input types changed; results equal a full validation (property test on random edits). `POST /model-studio/validate` takes `cache_key` (editing session, per project) and `changed_nodes` (reporting only) and returns `incremental`. Missing: P4 backend capability checks, P5 device and precision checks.

## Module D: Code generation and synchronization (about 20%)

One-way MGIR → readable PyTorch (`model.py` with `build_model()`), deterministic, only non-default arguments emitted; checked against PyTorch for parameter counts and output shapes on every template. Code → graph (2026-12-19, `core/engines/model_studio/code_sync.py`, ISS-0178): an edited `model.py` is parsed with `ast` and matched against the component templates; changed parameters, rewiring and new layers become graph changes, other code becomes custom-code (`external`) nodes. Missing: libcst emission and ruff formatting (ISS-0035), standalone project export.

## Module E: Training Studio (about 30%)

| Item | Status | Notes |
|---|---|---|
| Learning rate, batch size, epochs and max steps, gradient accumulation, seed | Done | |
| Optimizer and scheduler choice, mixed precision, gradient clipping, early stopping, checkpointing | Done | Nine torch optimizers (adamw, adam, sgd, rmsprop, adagrad, adamax, nadam, radam; adafactor for LMs), parameter groups (no decay on biases and norms, per-pattern learning-rate multipliers), AMP (fp16 with GradScaler, bf16; CPU-safe fallback recorded in the run), gradient accumulation and EMA of weights in the graph, GAN, program and language-model trainers (`ml/training/{options,optim}.py`); determinism switch recorded in the run. Checkpoints on stop with resume |
| Custom loss, custom training loop | Partial | Objective graphs are the custom loss. Training-program plugin API (`ml/training/programs.py`: `TrainingProgram` setup/step/evaluate/state_dict/save, `PROGRAMS` registry): supervised and GAN registered as runner programs (they keep their own loops, adapters in `model_studio/programs.py`); VAE and DDPM diffusion are loop programs (`model_studio/generative.py`) listed in the stage; flow matching registered `available=False`. Not built: loading programs from user plugins |
| Single CPU | Done | |
| Single GPU | Untested | The code path exists; the development machine is CPU only |
| Multi-GPU, multi-node, DDP, FSDP, tensor and pipeline parallelism | Partial | DDP and FSDP (FSDP2 `fully_shard`) for graph training and the loop programs, spawned per rank (`ml/training/distributed.py`): sampler sharding, rank-0 reporting and checkpoints, pause/stop agreed across ranks. Tested on CPU with two gloo processes (DDP, FSDP, stop, resume). Multi-node config (nodes, node rank, master address and port) is wired but untested on hardware, as are NCCL/GPU runs. FSDP checkpoints keep weights, not optimizer state; EMA is refused under FSDP; GAN and supervised-with-custom-components and language models do not train across processes yet. Tensor and pipeline parallelism missing |
| Federated learning | Partial | Simulated sites in one process (`core/engines/ml/federated`, `core/features/federated`, `/federated-jobs`): FedAvg and FedProx, client sampling, update clipping with Gaussian noise, pause/resume/stop, persisted rounds and per-site contributions, live settings; optional lazy Flower backend (fake-tested). Missing: real sites and datasets, graph models, a pipeline stage, an audited DP accountant (ISS-0485) |

## Module F: Compute and resource orchestration (about 25%)

| Item | Status |
|---|---|
| Local execution with a worker pool | Done |
| Multiple processes or hosts coordinated through Redis | Partial: covered by tests, not run on real separate hosts |
| Resource discovery (CPU, RAM) | Partial: psutil; GPUs through NVML (`core/pipeline/execution/gpus.py`, ISS-0005), tested with a fake NVML only, not on a GPU |
| Resource estimation | Partial: memory estimated from the model and batch for scheduling (`resource_estimate.py`) and a formula recipe estimate with parameters, memory breakdown, steps, LR curve and per-machine fits (`core/features/training/estimate.py`); no timed dry run, so no time or cost (ISS-0138) |
| Scheduling, allocation and release | Done (memory based) |
| Utilisation monitoring | Partial: `/system/resources`; per-machine history (5-minute samples, 62 days) and a cross-project step queue on the Compute screen (`core/pipeline/compute`); per step, GPU memory and utilisation, CPU and RAM sampled every 5 s while any step runs, with the peaks and the machine kept on the run's steps (`core/pipeline/step_resources`, `core/pipeline/compute/metering.py`, ISS-0091; limits ISS-0139) |
| Failed or disconnected workers, checkpoint recovery | Partial: a task whose worker died is requeued, a training step continues from its latest checkpoint, bounded by `COMPUTE_CRASH_RESUME_MAX_ATTEMPTS` and recorded on the step (`core/pipeline/engine/crash_resume.py`, ISS-0451); tested with an in-memory store, not a killed process |
| Per-project quotas, preemption, budget enforcement | Done (2026-12-21): concurrent steps, memory and GPU-hours per project, optional budget enforcement, optional preemption of lower-priority steps (`core/pipeline/engine/quotas.py`, `/compute/quotas`, ISS-0450) |
| Ray executor | Partial: `ORCHESTRATION_BACKEND=ray` runs steps as Ray tasks; needs the `ray` package, tested with a fake client only (`core/pipeline/compute/ray_backend.py`, ISS-0452) |
| Cloud GPUs, remote machines, edge devices, heterogeneous hardware | Partial: a GPU machine reached over SSH can be provisioned as a worker with its price per GPU-hour (`core/pipeline/compute/cloud/`, ISS-0453); Lambda instances and RunPod pods can be created and deleted from the Compute screen (D23 phase 7, tested against faked provider APIs); node units can run as Kubernetes pods (D23 phase 7); (a remote machine can join the shared Redis queue with a one-time registration token; verdicts and results are signed per machine, registrations can be revoked and required, a machine can be renamed and a lost one removed (ISS-0391), `core/pipeline/compute/join.py`, ISS-0186; Redis ACLs still the boundary, ISS-0202); a machine can run several isolated workers pinned to GPUs: worker flags `--gpus` / `--pools`, and a node agent (`runner node-agent`, D23 phase 1) that runs a node's plan of compute units as processes, restarts and drains them (`core/pipeline/compute/agent/`, `nodes.py`, `node_store.py`, `plan.py`); the Compute page adds nodes (this machine, a registered or SSH machine) and edits their workers, steps name a pool, GPUs or a node and a Placer sends each step to one unit's stream with a waiting reason (`core/pipeline/engine/placement.py`, D23 phase 2), a reachability check tests Redis and the artifact store, and costs are counted per unit; waiting steps of different projects are ordered by fair share (recent use, then priority, then age) and units can be reserved for projects (D23 phase 3, ISS-0417); a node runs its units as processes or Docker containers with hard limits, and engines can name their own environment (D23 phase 4); a distributed training step over several nodes is placed on one unit per node at once and its ranks meet without manual addresses (D23 phase 5; DeepSpeed not yet); preprocessing can run as PySpark jobs, in a local Spark or on a configured cluster, in the `spark` engine environment (D23 phase 6) |
| Cost tracking | Partial: monthly GPU-hours metered from each step's machine and GPU count, per-machine rates, budget state and a budget alert event (`core/pipeline/compute/costs.py`, `metering.py`, `GET /compute/costs`, ISS-0185); no hard budget limit, no usage records table, no wasted-cost split (ISS-0201) |

## Module G: Experiment management (about 20%)

| Item | Status |
|---|---|
| Run history, step logs, progress (history persists across restarts in the run store, SQLite or Postgres, ISS-0004; step logs still live in Redis or memory) | Done |
| Final metrics (loss, perplexity, samples) | Done |
| Live loss graphs | Partial: loss and accuracy/R²/perplexity charts per training step in the Runs tab (live in local and shared-memory modes); no run comparison |
| CPU and GPU monitoring per run | Missing |
| Checkpoint management | Partial: checkpoints kept for stopped training steps, resume from the Runs tab, a checkpoint browser (`GET .../checkpoints`), a per-project retention policy (best-k by metric + last) applied to LM training checkpoints, which a training step can replace with its own, plus the checkpoint interval of graph training and keeping a graph's last checkpoint after it completes (ISS-0505), and promote to a registry version with lineage (`core/features/checkpoints`); no quota, graph checkpoints are not promotable (ISS-0136, ISS-0137) |
| Training recipes | Built: saved training settings with revisions, YAML, a form from the stage catalog and Run through the orchestrator (`core/features/training/recipes.py`); a formula estimate (`POST /recipes/{id}/estimate`, ISS-0138); a recipe also holds settings for other stages (per stage type or per step), and any canvas step can name a recipe and revision (latest or pinned, applied when the run starts); the recipe screen checks it against a saved pipeline (D22, ISS-0359) |
| Hyperparameter comparison | Partial: sweeps over a recipe (`core/features/sweeps`): grid, random and an independent-parameter TPE, median pruning, pause/resume/stop, train best; trials are runs; the runner lives in the API process (ISS-0135) |
| Reproducibility record (code version, environment, data hash, seed) | Done: each step stores a sha256 of every input it read (files, folders, cached; `core/platform/storage/content_hash.py`) and each run its environment (commit, Python, torch/transformers/peft/numpy, device; `core/platform/environment.py`). `GET /pipelines/executions/{id}/record` shows hashes, software, hardware, the commit and pinned/environment checks; the model registry version shows code version, environment, data hash and seed (ISS-0093, ISS-0111). Not recorded: determinism flags; re-runs are not implemented |
| Model and dataset versioning | Missing |
| Project bundles (export and import) | Partial: signed `.mwbundle` export of graphs, dataset uploads and run records, and import with signature and hash checks, a preview against the project and keep / replace / rename per item (`core/features/bundles/`); only bundles signed by the same platform key import; no recipes, models or comments (ISS-0085, ISS-0187, ISS-0188) |
| MLflow or similar tracker | Partial: a `use_mlflow` flag exists but isn't connected |
| Automations (scheduled and event-driven runs) | Partial: schedule, finished-run and new-dataset-version triggers, run/promote/notify actions, a scheduler in the API lifespan (2026-12-19, `core/features/automations/`, ISS-0176); no metric or webhook triggers, in-app notifications only (ISS-0180) |

## Module H: Evaluation and deployment (about 40%)

| Item | Status |
|---|---|
| LM evaluation | Done |
| Metrics for other task types, error analysis, model comparison | Partial: graph models get classification (accuracy, macro F1, per-class, confusion matrix) and regression (MSE, RMSE, MAE, R²) metrics, and models trained on time-series windows also sMAPE and MASE (single or multi-step targets); no comparison view ; evaluation reports keep every wrong prediction of a classifier and serve reports, mistakes and thumbnails at `/evaluation/reports` (slices by class and manifest columns and the leakage check for image-folder classifiers; none for tables or LMs, ISS-0112, ISS-0412) |
| Model registry | Done: registered models and versions per project with stage (staging, production, archived), lineage to the producing run, metrics from the newest evaluation report, model card and export through the optimization stage (`core/features/registry/`, `/models`; ISS-0110, ISS-0116) |
| Export formats | Partial: Hugging Face and torch formats work; graph models export to ONNX from the optimization stage, checked with onnxruntime, and deploy; no ONNX for language models |
| API deployment (Docker) | Done |
| Batch inference | Done: a `batch_inference` stage runs a stored graph or causal language model over a table, an image folder or texts and writes `predictions.jsonl` (`core/engines/ml/inference/batch.py`); pause, stop with partial output, step stats |
| Kubernetes | Done: the `kubernetes` target builds the model server image (optionally pushed to `image_registry`) and writes a Deployment, Service and API-key Secret (`core/features/deployment/kubernetes.py`), hardened (non-root uid 10001, no privilege escalation, all capabilities dropped, no service-account token, probes on `/health`); `kubectl apply` only when `k8s_apply` is set. Not run against a live cluster yet |
| Monitoring of deployed models | Partial: model servers count requests, errors, latency and predicted classes on `GET /metrics`; the API collects them per minute into `deployment_metric_buckets`, measures predicted-class drift (PSI against the newest evaluation report) and input drift of graph models (PSI per feature and MMD of input vectors against `input_reference.json` written at training time) and opens and resolves alerts from rules (`core/features/monitoring/`, d21 Monitoring); Docker, Kubernetes (pod by pod, platform in the cluster) and Compose (through the deploy runner); Kubernetes and Compose tested with fakes only; no input drift for language models |
| Staged rollouts (canary, A/B, blue-green) | Partial: the replicas forward a share of requests to a candidate container (on Kubernetes a candidate Deployment and Service; older Docker deployments are upgraded in place with `POST .../routing-token`, ISS-0165); stages advance after soak when guardrails pass and roll back automatically when they fail; completing promotes the version in the registry (`core/features/rollouts/`); no swap after completion (ISS-0170), no feedback guardrail (ISS-0168) |
| PDF export of evaluation reports and model cards | Done: rendered on request with matplotlib's PDF backend (`core/features/reports/`; ISS-0174) |
| Cloud targets (SageMaker, Azure ML, Vertex AI, HF Endpoints) | Partial: one module per provider behind `CloudTarget` (`core/engines/ml/serving/cloud/`): push the model (server image to ECR / ACR / Artifact Registry, or a private Hub repository), create or update the endpoint, wait for it, status, Try it, delete (`DELETE /deployment/deployments/{id}`); credentials only as `secret://NAME`; Azure and Vertex SDKs optional (target listed unavailable without them). Tested against faked providers only, never a live account (ISS-0197); container builds bypass the deploy runner (ISS-0198) |
| Edge deployment | Listed in the UI as "coming soon", not implemented |

## Architectural principles and constraints

| Constraint | Status |
|---|---|
| Use existing frameworks (PyTorch, Hugging Face, PEFT) | Met |
| Not limited to image classification or traditional ML | Partly met: text LMs, and graphs on tabular, image, time-series and audio data; video missing |
| Model designer not restricted to predefined architectures | Partly met: Model Studio draws arbitrary graphs from the core library and trains them on tabular or image-folder data |
| Arbitrary custom Python/PyTorch code | Not met |
| Visual and code development treated as equals | Partly met: graph → code only |
| Data graphs separate from model graphs | Partly met (data stages are separate; model graphs live in Model Studio) |
| Model architecture separate from training config | Partly met: Model Studio graphs are separate artifacts referenced by the training stage, either directly or as a pinned `model_graph` artifact from a Model Graph step; LM architectures are still part of the training config |
| Training orchestration separate from the ML framework | Partly met (`core/pipeline` vs. `core/engines/ml`; trainers looked up through the backend registry) |
| Plugin/component system | Partial: `core/features/plugins` (versioned manifest, entry-point group `modelwright.plugins` and opt-in folder plugins under `RUNTIME_PATH/plugins`, enable/disable, permission approval, failure isolation with rollback); `GET/POST /plugins`, `PATCH /plugins/{id}` are real (admin only). Plugins can register Model Studio components and cloud deployment targets; the stage, connector and metric kinds are accepted in manifests but marked incompatible until their registries exist; the API never installs packages; the Plugins page is still unrouted |
| Reproducibility and fault tolerance | Partly met (pause/stop and controls, checkpoints and resume, artifact lineage (a run records its pipeline revision, recipe binding, sweep trial, definition hash and a config hash and fingerprint per step, D22 §5; lineage edges record the input's content hash, so `GET /pipelines/lineage/impact` marks what was made from a changed artifact as stale, and `GET /pipelines/executions/{id}/diff` compares two runs step by step; no artifact contract yet, so a change cannot be classified breaking or compatible: D22, ISS-0359) and an Artifacts tab with preview and download; a run record with input content hashes, the run environment and checks, run comparison and an audit bundle; determinism flags and re-runs are missing, ISS-0093) |
| Scale from one laptop to clusters | Partly met (Redis workers; no GPU or cluster scheduler) |
| Security and isolation of user code | Partly met: opt-in authentication (bootstrap token, personal tokens, OIDC) with platform roles and per-project roles; an append-only audit log of API writes (`core/tenancy/audit`); encrypted, write-only project secrets with a use log (`core/tenancy/secrets`); no sandbox |

## Known technical debt

- Legacy packages that the live pipeline doesn't use: `core/models`, `core/rag`, `core/tasks` (`old/` was removed on 2026-12-17). Decide whether to keep them or delete them.
- Lint errors that predate this work: `PipelineStatsBar`, `SavePipelineDialog`, `usePipelineHistory`, `useStatistics`, contexts.
- Job state is held in memory or Redis; there is no persistent database of runs and artifacts.
- `backend/.env` contains secrets. It is git-ignored, and the keys should be rotated.

## Design documents

The documents that answer each of the spec's 20 deliverables are listed in the [index](README.md).
