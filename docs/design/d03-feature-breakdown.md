# D03: Detailed feature breakdown

Purpose: list every feature of modules A–H with its priority, difficulty and current implementation status, so that roadmap and architecture decisions can be traced to concrete features.

Status: draft

Related: [d01-product-scope-and-requirements.md](d01-product-scope-and-requirements.md) (FR IDs), [01-audit.md](01-audit.md) (status source), [d19-mvp-and-roadmap.md](d19-mvp-and-roadmap.md) (sequencing).

---

## How to read the tables

- **Priority:** **MVP** = needed for the first usable end-to-end slice (see D19). **v1** = first release for external teams. **Later** = after v1.
- **Difficulty** (README conventions): **Straightforward** = known techniques and libraries exist. **Substantial engineering** = known how, but large. **Research** = open problem; feasibility is uncertain.
- **Status** comes from [01-audit.md](01-audit.md) and a skim of the code. **Done** = implemented and exercised. **Partial** = some code exists or only for text/LMs. **Missing** = not started. Paths are relative to `backend/src/backend/` unless they start with `frontend/`.
- **FR** links each feature to the requirement in D01.

## Summary

| Module | Features | MVP | v1 | Later | Done | Partial | Missing | Research items |
|---|---|---|---|---|---|---|---|---|
| A Data Studio | 26 | 15 | 8 | 3 | 3 | 7 | 16 | 1 |
| B Model Studio | 24 | 13 | 9 | 2 | 0 | 3 | 21 | 1 |
| C Validation | 13 | 7 | 5 | 1 | 0 | 1 | 12 | 2 |
| D Codegen & sync | 12 | 4 | 6 | 1 (+1 not planned) | 0 | 1 | 11 | 2 |
| E Training Studio | 22 | 14 | 5 | 3 | 4 | 7 | 11 | 2 |
| F Compute | 19 | 5 | 9 | 5 | 2 | 4 | 13 | 2 |
| G Experiments | 14 | 7 | 6 | 1 | 2 | 2 | 10 | 0 |
| H Eval & deploy | 17 | 7 | 6 | 4 | 3 | 3 | 11 | 0 |
| X Cross-cutting | 10 | 6 | 4 | 0 | 0 | 3 | 7 | 0 |

Counts use the first priority listed for a row (for example "MVP / v1" counts as MVP); "Done" includes rows done for the LM path only.

The pattern matches the audit. The pieces that make the product distinctive (**B, C, D**) are essentially greenfield. **A, E, F, G and H** are partially done, but only along the text/LM path, and need generalising rather than writing from scratch.

---

## A. Data Studio

| # | Feature | Description | Priority | Difficulty | Status (location) | FR |
|---|---|---|---|---|---|---|
| A1 | Local file upload API | Multipart/resumable upload into project storage | MVP | Straightforward | Partial: `POST /preprocessing/upload` (`api/routes/preprocessing.py`), text only, no resumable upload | A-01 |
| A2 | Upload UI | Drag-drop files/folders with progress | MVP | Straightforward | Missing | A-01 |
| A3 | Schema and modality detection | Infer modality, columns and types; editable typed schema | MVP | Substantial engineering | Partial: text formats (json, jsonl, csv, parquet, txt, directories) read in `core/engines/ml/modalities/text/corpus.py`; no schema model | A-02 |
| A4 | Modality-agnostic dataset abstraction | Typed records with per-modality loaders; one dataset API for all modalities | MVP | Substantial engineering | Missing (`core/engines/datasets/` is a legacy factory, unused by the live pipeline) | A-02 |
| A5 | Hugging Face Hub import | Dataset by name/revision/config, streamed or materialised | MVP | Straightforward | Missing | A-03 |
| A6 | Other public sources | torchvision/torchaudio built-ins, Kaggle, OpenML | v1 | Straightforward | Missing | A-03 |
| A7 | Text scraper sources | Wikipedia, arXiv, web crawler, Gutenberg, Open Library, with pause/stop and live monitor | MVP (keep) | Straightforward | **Done**: `core/engines/data_collection/`, `frontend/src/pages/Dashboard/components/DataCollectionMonitor.jsx` | A-05 |
| A8 | External storage connectors | S3-compatible, GCS, Azure Blob, NFS; credentials in secret store | v1 (S3 in MVP for internal storage) | Straightforward | Missing | A-04 |
| A9 | Data graph editor (node canvas) | Typed-port node graph for data processing in the shared editor framework | MVP | Substantial engineering | Partial: stage list with dependencies in `frontend/src/pages/Dashboard/components/BuilderTab.jsx`, `StageBuilderPanel.jsx`; `PipelineVisualizer.jsx` already uses `reactflow` v11 | A-06 |
| A10 | Data graph execution engine | DAG execution with caching of node outputs by input hash | MVP | Substantial engineering | Partial: `core/pipeline/engine/` (DAG validator, scheduler, executor, artifact resolver) runs coarse stages; no per-node caching by content hash | A-16 |
| A11 | Text transforms | Normalise, strip URLs/citations, dedupe (exact + MinHash/LSH), language filter, keywords/entities, chunking | MVP (keep) | Straightforward | **Done**: `core/engines/ml/modalities/text/preprocess.py` | A-07 |
| A12 | Tokenizer training | BPE, WordPiece, Unigram | MVP (keep) | Straightforward | **Done**: `core/engines/ml/modalities/text/tokenizer.py` | A-07 |
| A13 | Image transforms | Resize, crop, normalise, colour, format conversion | MVP | Straightforward | Missing | A-07 |
| A14 | Tabular transforms | Impute, encode, scale, feature derivation, filters | MVP | Straightforward | Missing | A-07 |
| A15 | Time-series transforms | Resample, window, lag/rolling features | v1 | Straightforward | Missing | A-07 |
| A16 | Augmentation (offline and online) | torchvision v2 / Albumentations / audio and text augmenters; usable in the loader | v1 | Substantial engineering | Missing | A-08 |
| A17 | Splitting strategies | Random, stratified, group, time-based; seeded; train/val/test | MVP | Straightforward | Partial: train/validation only (`core/engines/ml/modalities/text/preprocess.py`) | A-09 |
| A18 | Dataset versioning | Content-addressed manifest, schema, splits, producing graph revision | MVP | Substantial engineering | Missing | A-10 |
| A19 | Dataset viewer | Paged per-modality sample views, column stats, label distribution | MVP (image, text, table) | Substantial engineering | Partial: `stats.json` written by preprocessing, not shown in UI | A-11 |
| A20 | Quality checks | Missing values, duplicates, imbalance, schema violations, corrupt files | v1 | Substantial engineering | Partial: text duplicate removal only | A-12 |
| A21 | Leakage detection | Cross-split duplicates/near-duplicates, group and temporal leakage, target-leak heuristics | v1 | Substantial engineering | Missing | A-13 |
| A22 | Perceptual near-duplicate detection (image/audio) | Embedding-based near-dup across splits at scale | v1 | Substantial engineering | Missing | A-13 |
| A23 | Annotation integration | Round-trip with Label Studio; annotations become a new version | v1 | Straightforward | Missing | A-15 |
| A24 | Synthetic data generation | Parametric generators; model-based generation via a model node | Later | Substantial engineering | Missing | A-14 |
| A25 | Graph, video, 3D loaders and viewers | PyG datasets, video decode, point clouds/meshes | Later | Substantial engineering | Missing | A-17 |
| A26 | Distributed data processing | Run data graphs on Ray Data for large datasets | Later | Substantial engineering | Missing; leakage detection on very large multimodal data at quality parity is closer to **Research** | A-16 |

## B. Model Studio

| # | Feature | Description | Priority | Difficulty | Status (location) | FR |
|---|---|---|---|---|---|---|
| B1 | Canvas editor core | Pan/zoom, drag from library, connect typed ports, multi-select, undo/redo, copy/paste, autosave | MVP | Substantial engineering | Missing (only the pipeline visualiser exists: `frontend/.../PipelineVisualizer.jsx`) | B-01 |
| B2 | Auto-layout | ELK layered layout, incremental re-layout | MVP | Straightforward | Missing | B-01 |
| B3 | Component library panel | Searchable, categorised, rendered from backend manifests | MVP | Straightforward | Partial: pattern exists for stages (`core/pipeline/engine/stage_catalog.py`, `GET /pipelines/stages`, `frontend/src/components/StageCatalogGate.jsx`) | B-01 |
| B4 | Schema-driven inspector | Parameter forms from JSON Schema plus UI hints; expression fields | MVP | Substantial engineering | Partial: stage config forms (`StageConfig.jsx`) driven by catalog fields | B-02 |
| B5 | Graph-level hyperparameters and expressions | `d_model`, `n_heads` referenced by node params; safe expression language | MVP | Substantial engineering | Missing | B-02 |
| B6 | Multi-input/output, branch, merge, residual | Add/concat/mul/custom merges, multiple heads | MVP | Straightforward | Missing | B-03 |
| B7 | Subgraphs | Group to component, nest, open in place or tab | MVP | Substantial engineering | Missing | B-04 |
| B8 | Repeat blocks | Repeat a subgraph N times with per-index params, without copying nodes | MVP | Substantial engineering | Missing | B-04 |
| B9 | Core component library | Linear, conv/pool, RNN/GRU/LSTM, embedding, attention, Transformer blocks, norms, activations, dropout, tensor ops, math, losses (about 80–150 manifests over `torch.nn` / `torch` ops) | MVP | Straightforward (per item), Substantial (overall) | Missing (legacy `core/models/` GPT/BERT/BART/ViT/VLM classes are whole models, not components) | B-05 |
| B10 | SSM components | S4/Mamba-style blocks, probably plugins wrapping existing kernels | v1 | Substantial engineering | Missing | B-06 |
| B11 | Diffusion and flow-matching blocks | U-Net blocks, timestep embeddings, noise schedulers, samplers, flow-matching losses | v1 | Substantial engineering | Missing | B-06 |
| B12 | GAN/VAE patterns | Reparameterisation, KL loss, discriminator blocks, multi-model graphs | v1 | Straightforward | Missing | B-06 |
| B13 | GNN components | Message-passing layers via PyTorch Geometric, graph-typed ports | v1 | Substantial engineering | Missing | B-06 |
| B14 | Point-cloud components | PointNet-style, kNN grouping | Later | Substantial engineering | Missing | B-06 |
| B15 | Custom-code node | Monaco editor; `nn.Module` or function; declared or traced ports | MVP | Substantial engineering | Missing | B-07 |
| B16 | Register custom component | Publish a node or subgraph to the project/org library with a version | v1 | Straightforward | Missing | B-08 |
| B17 | Edge shape/dtype annotations | Symbolic shape labels on edges; parameter count per node | MVP | Substantial engineering (depends on C) | Missing | B-09 |
| B18 | Intermediate output inspection | Run a sample batch; tensor stats, histograms, image/attention previews per edge | v1 | Substantial engineering | Missing | B-10 |
| B19 | `torch.fx` import | Trace modules into MGIR; untraceable parts become opaque nodes | v1 | Substantial engineering | Missing | B-11 |
| B20 | Pretrained model nodes | HF/timm/torchvision as opaque nodes (MVP); block-level expansion (v1) | MVP / v1 | Substantial engineering | Partial: HF LMs can be fine-tuned by name (`core/engines/ml/modalities/text/trainer.py`) but are not graph nodes | B-12 |
| B21 | Architecture visualisation and export | Collapse/expand hierarchy, minimap, SVG/PNG | MVP | Straightforward | Missing | B-13 |
| B22 | Graph versioning and visual diff | Immutable revisions; added/removed/changed nodes highlighted | v1 | Substantial engineering | Missing | B-14 |
| B23 | Templates | ResNet, U-Net, GPT block, ViT, VAE, DCGAN expanding into editable graphs | v1 | Straightforward | Missing | B-15 |
| B24 | Real-time collaborative editing | Multi-user editing with CRDT | Later | Substantial engineering; conflict semantics for typed graphs edge on **Research** | Missing | — |

## C. Tensor and graph validation

| # | Feature | Description | Priority | Difficulty | Status (location) | FR |
|---|---|---|---|---|---|---|
| C1 | Structural validation | Cycles, missing required inputs, dangling outputs, port-type compatibility at connect time | MVP | Straightforward | Partial: DAG and input-wiring checks for *pipelines* in `core/pipeline/engine/dag_validator.py`, `POST /pipelines/validate`; nothing for model graphs | C-05 |
| C2 | Parameter constraint checks | Component-declared constraints (for example divisibility, ranges) | MVP | Straightforward | Missing (pipeline config validation via Pydantic only) | C-03 |
| C3 | Symbolic shape propagation | Per-component shape functions over named symbolic dims with constraint solving | MVP | Substantial engineering | Missing | C-02 |
| C4 | Shape inference via meta tensors | Use `torch` meta/FakeTensor execution for components without hand-written shape rules | MVP | Substantial engineering | Missing | C-02, C-09 |
| C5 | Dtype checking | Integer vs float ports, mixed-precision compatibility | MVP | Straightforward | Missing | C-04 |
| C6 | Device compatibility | Ops/dtypes unsupported on the target (for example bf16 on older GPUs, MPS gaps) | v1 | Straightforward | Missing | C-04 |
| C7 | Export/backend support checks | Flag ops unsupported by ONNX opset / TorchScript / `torch.export` | v1 | Substantial engineering | Missing | C-06 |
| C8 | Memory estimation | Params + activations + optimizer state + parallelism, as ranges | v1 | Substantial engineering | Missing; current scheduler uses fixed per-job-type figures (`core/pipeline/engine/scheduler.py`) | C-07 |
| C9 | Diagnostics with fixes | Severity, location, explanation, one-click fix actions | MVP | Substantial engineering | Missing | C-08 |
| C10 | Incremental validation | Re-validate only the affected subgraph on edit; under 200 ms | MVP | Substantial engineering | Missing | C-01 |
| C11 | Custom-code contract checking | Trace custom nodes with meta tensors; mark unverified contracts | v1 | Substantial engineering | Missing | C-09 |
| C12 | Dynamic and data-dependent shapes | Variable sequence lengths, masks, jagged tensors, unknown dims | v1 | **Research** (full generality); practical subset is Substantial | Missing | C-10 |
| C13 | Accurate memory/time prediction for arbitrary graphs and parallel strategies | Including fragmentation, recomputation, comms overlap | Later | **Research** | Missing | C-07 |

## D. Code generation and synchronisation

| # | Feature | Description | Priority | Difficulty | Status (location) | FR |
|---|---|---|---|---|---|---|
| D1 | MGIR → PyTorch module codegen | Readable `nn.Module` per graph/subgraph; `__init__` and `forward`; node-ID comments | MVP | Substantial engineering | Missing. `core/pipeline/engine/code_generator.py` generates a *pipeline runner script*, not model code; its templating approach can be reused | D-01 |
| D2 | Deterministic output | Stable naming, ordering, formatting (ruff/black) | MVP | Straightforward | Missing | D-02 |
| D3 | Custom code passthrough | Emit custom-code nodes verbatim into modules | MVP | Straightforward | Missing | D-03 |
| D4 | Side-by-side code view | Read-only Monaco view with node↔code highlighting | MVP (read-only) | Substantial engineering | Missing | D-05 |
| D5 | Standalone project export | Model package + data loading + training script from recipe + lock file | v1 | Substantial engineering | Missing | D-04 |
| D6 | Training script generation | Plain PyTorch and Lightning Fabric variants from the recipe | v1 | Substantial engineering | Missing | D-04 |
| D7 | Round-trip of edits within generated regions | Parse edited code back to MGIR for the supported subset (constructor args, wiring in `forward`) | v1 | **Research** in general; Substantial engineering for the restricted subset | Missing | D-06 |
| D8 | Fallback to custom-code node on unsupported edits | Detect out-of-subset edits; convert the affected node with confirmation | v1 | Substantial engineering | Missing | D-06 |
| D9 | Python source import | Import from files/packages via `torch.fx` + source capture | v1 | Substantial engineering | Missing | D-07 |
| D10 | ONNX / TorchScript / `torch.export` export | From generated module | v1 | Straightforward to Substantial (op coverage) | Partial: legacy, untested `core/features/deployment/onnx.py` | D-08 |
| D11 | JAX/Flax lowering | Second backend from MGIR | Later | Substantial engineering | Missing | — |
| D12 | Lossless arbitrary Python ↔ graph sync | Full bidirectional sync for unrestricted code | Not planned (explicitly out of scope) | **Research** | Missing | — |

## E. Training Studio

| # | Feature | Description | Priority | Difficulty | Status (location) | FR |
|---|---|---|---|---|---|---|
| E1 | Training recipe object | Separate, versioned entity: loss, optimizer, LR, scheduler, precision, accumulation, clipping, checkpointing, early stopping, seeds | MVP | Straightforward | Partial: fields in `core/engines/ml/training/config.py`, `core/engines/ml/training/finetuning_config.py`; architecture is mixed into training config (audit) | E-01 |
| E2 | LR, batch size, epochs/steps, accumulation, seed | Basic hyperparameters | MVP | Straightforward | **Done** for LMs: `core/engines/ml/modalities/text/trainer.py` | E-01 |
| E3 | Optimizer and scheduler choice | Library of optimizers and schedulers; plugin extensible | MVP | Straightforward | Partial: config fields exist, not honoured by `core/engines/ml/modalities/text/trainer.py` | E-02 |
| E4 | Mixed precision, gradient clipping | fp16/bf16 autocast, clip-norm | MVP | Straightforward | Partial: fields exist; bf16 used in optimize stage only | E-02 |
| E5 | Checkpointing | Periodic + best, sharded for FSDP, to object storage | MVP | Substantial engineering (sharded) | Partial: `save_strategy="no"` in `core/engines/ml/modalities/text/trainer.py` | E-02 |
| E6 | Early stopping | On any logged metric | MVP | Straightforward | Partial: field exists, ignored | E-02 |
| E7 | Losses as components | Built-in and custom losses; multi-loss weighting | MVP | Straightforward | Missing | E-01 |
| E8 | Standard supervised loop | Generic trainer for any MGIR model + dataset + loss | MVP | Substantial engineering | Missing (LM-only trainer) | E-03 |
| E9 | LM loop (causal/masked) | Existing trainer kept as a loop type | MVP (keep) | Straightforward | **Done**: `core/engines/ml/modalities/text/trainer.py` | E-03 |
| E10 | Custom training loop | User-supplied step/fit function with a context API (model, optimizers, loaders, logger, accelerator) | MVP | Substantial engineering | Missing | E-03 |
| E11 | Callbacks | EMA, sample logging, gradient stats; plugin extensible | v1 | Straightforward | Missing | E-03 |
| E12 | Pause/resume/stop | At step boundaries; resume from checkpoint | MVP | Substantial engineering | Partial: pause/stop for LM training via controls (`core/pipeline/engine/control.py`); resume after process loss missing | E-09 |
| E13 | Single CPU | | MVP | Straightforward | **Done** | E-04 |
| E14 | Single GPU | | MVP | Straightforward | Partial: code path exists, untested on GPU (audit) | E-04 |
| E15 | Multi-GPU DDP (single node) | Ray Train / torchrun | v1 | Substantial engineering | Missing | E-05 |
| E16 | Multi-node DDP | Ray Train across nodes | v1 | Substantial engineering | Missing | E-05 |
| E17 | FSDP | Fully sharded with auto-wrap policies derived from MGIR subgraphs | v1 | Substantial engineering | Missing | E-05 |
| E18 | Tensor and pipeline parallelism | Through DeepSpeed/Megatron-style or PyTorch DTensor/pipelining for supported families | Later | Substantial engineering; **automatic** partitioning of arbitrary user graphs is **Research** | Missing | E-06 |
| E19 | Fine-tuning modes | Full, frozen subgraphs, LoRA/PEFT on any linear/attention node | MVP | Straightforward | **Done** for LMs (full, LoRA): `core/engines/ml/modalities/text/trainer.py`; generalisation missing | E-07 |
| E20 | Hyperparameter sweeps | Grid/random/Bayesian via Optuna or Ray Tune | v1 | Straightforward | Missing | E-08 |
| E21 | Federated learning module | Flower-based run type, simulation first | Later | Substantial engineering | Missing | E-10 |
| E22 | Heterogeneous synchronous training | Mixed devices in one training group with load balancing | Later | **Research** | Missing | F-10 |

## F. Compute and distributed resource orchestration

| # | Feature | Description | Priority | Difficulty | Status (location) | FR |
|---|---|---|---|---|---|---|
| F1 | Local worker pool execution | Run jobs in worker processes on the host | MVP (keep) | Straightforward | **Done**: `core/pipeline/execution/`, `core/pipeline/engine/executor.py` | — |
| F2 | Multi-process/host coordination via Redis | Shared-memory/Redis coordinator and workers | MVP (keep as single-node executor) | Substantial engineering | Partial: `core/pipeline/engine/orchestration/`, `docker-compose.shared-memory.yml`; tested, not run across real hosts | — |
| F3 | Executor interface | Common interface over local pool, Ray, KubeRay | MVP | Substantial engineering | Missing | NFR-E-02 |
| F4 | Ray cluster backend | Submit runs as Ray jobs / Ray Train trainers | v1 | Substantial engineering | Missing | F-01 |
| F5 | KubeRay backend | Ray on Kubernetes; namespace per project | v1 | Substantial engineering | Missing | F-01 |
| F6 | Remote machine registration | Agent bootstrap over SSH; joins as a Ray node or standalone worker | v1 | Substantial engineering | Missing | F-01 |
| F7 | Resource discovery and inventory | CPU, RAM, GPU model/VRAM/compute capability, disk, network, driver versions | MVP (local) | Straightforward | Partial: psutil CPU/RAM; GPU discovery in `core/pipeline/execution/resource_manager.py` unverified on GPU | F-02 |
| F8 | Resource estimation | From validation estimates + recipe; suggest batch size/parallelism | v1 | Substantial engineering | Partial: fixed memory per job type (`core/pipeline/engine/scheduler.py`) | F-03 |
| F9 | Scheduling, allocation, release | Priority queue, memory/GPU-aware placement | MVP | Substantial engineering | **Done** (memory-based, single node): `core/pipeline/engine/scheduler.py` | F-04 |
| F10 | Gang scheduling and quotas | All-or-nothing multi-GPU allocation; per-project quotas | v1 | Substantial engineering | Missing | F-04 |
| F11 | Utilisation monitoring | Host and per-run CPU/GPU/VRAM/network time series | v1 | Straightforward | Partial: host snapshot at `/system/resources`; not per run | F-05 |
| F12 | Heartbeats and lost-worker detection | Worker liveness; mark runs failed or retry | v1 | Straightforward | Missing | F-06 |
| F13 | Checkpoint-based automatic recovery | Bounded retries; resume from latest checkpoint | v1 | Substantial engineering | Missing | F-06 |
| F14 | Elastic training | Resize a DDP group on node loss or gain (torchrun elastic / Ray) | Later | Substantial engineering | Missing | F-06 |
| F15 | Cost tracking | Rates per resource type; cost per run/project | v1 | Straightforward | Missing | F-07 |
| F16 | Cloud provisioning/autoscaling | Ray autoscaler / Kubernetes node pools | Later | Substantial engineering | Missing | F-08 |
| F17 | Edge device targets | Register devices for deployment/inference | Later | Substantial engineering | Missing | F-09 |
| F18 | Heterogeneous-hardware training | Mixed GPU generations or GPU+CPU in one job | Later | **Research** | Missing | F-10 |
| F19 | Training over WAN / poor networks | Communication-efficient training across sites | Later | **Research** | Missing | F-10 |

## G. Experiment management

| # | Feature | Description | Priority | Difficulty | Status (location) | FR |
|---|---|---|---|---|---|---|
| G1 | Run history, step logs, progress | List runs, per-step status and logs | MVP (keep) | Straightforward | **Done**: `frontend/.../HistoryTab.jsx`, `PipelineRunsTab.jsx`, `ExecutionLogsTab.jsx`; `GET /pipelines/executions/{id}/logs` | G-01 |
| G2 | Final metrics | Loss, perplexity, samples | MVP (keep) | Straightforward | **Done** for LMs: `core/engines/ml/modalities/text/evaluate.py` | G-01 |
| G3 | Persistent run metadata store | Postgres for runs, params, lineage (replacing in-memory/Redis state) | MVP | Substantial engineering | Missing (audit: no persistent DB) | G-01, NFR-F-02 |
| G4 | Tracking interface + MLflow backend | Platform API for metrics/params/artefacts; MLflow behind it | MVP | Straightforward | Partial: finished runs are copied to MLflow by a plugin (D27, kind `tracker`) | G-01 |
| G5 | Live metric charts | Streamed over the existing WebSocket (`frontend/src/context/WebSocketContext.jsx`) | MVP | Straightforward | Missing | G-02 |
| G6 | System metrics per run | CPU/GPU/VRAM charts per run | v1 | Straightforward | Missing | G-02 |
| G7 | Artefact store | S3/MinIO for checkpoints, samples, exports | MVP | Straightforward | Missing (local filesystem `data/` today) | G-05 |
| G8 | Run comparison | Overlaid curves, parallel coordinates, param diff | v1 | Substantial engineering | Missing | G-03 |
| G9 | Graph diff in comparison | Visual MGIR diff between runs | v1 | Substantial engineering | Missing | G-03 |
| G10 | Reproducibility record | MGIR hash, recipe, run spec, dataset hash, image digest, lock file, git commit, seeds, hardware | MVP | Substantial engineering | Partial: only the seed is stored | G-04 |
| G11 | One-click re-run | Re-submit from the record | v1 | Straightforward (given G10) | Missing | G-04 |
| G12 | Checkpoint browser | List, download, resume, promote, retention | v1 | Straightforward | Missing | G-05 |
| G13 | Lineage graph | Dataset → run → model → deployment | v1 | Substantial engineering | Missing | G-06 |
| G14 | Notes, tags, search | Annotate and find runs | Later | Straightforward | Missing | — |

## H. Evaluation and deployment

| # | Feature | Description | Priority | Difficulty | Status (location) | FR |
|---|---|---|---|---|---|---|
| H1 | LM evaluation | Loss, perplexity, token accuracy, samples | MVP (keep) | Straightforward | **Done**: `core/engines/ml/modalities/text/evaluate.py` | H-01 |
| H2 | Classification/regression metric packs | Accuracy, F1, AUROC, confusion matrix; MAE, RMSE, R² | MVP | Straightforward | Missing | H-01 |
| H3 | Other task packs | Detection/segmentation (mAP, IoU), generative (FID, CLIP score), forecasting (MAPE), retrieval | v1 | Straightforward (via torchmetrics etc.) | Missing | H-01 |
| H4 | Per-sample predictions and error analysis | Predictions table, slicing, worst-k, confusion drill-down | v1 | Substantial engineering | Missing | H-02 |
| H5 | Model comparison | Several versions on one eval dataset version | v1 | Straightforward | Missing | H-03 |
| H6 | Model registry | Versions, stages, model cards, lineage | v1 | Straightforward (MLflow registry behind interface) | Missing | H-04 |
| H7 | Optimisation passes | int8 dynamic quantisation, L1 pruning, bf16, with before/after size and latency | MVP (keep, generalise) | Straightforward | **Done** for LMs: `core/engines/ml/optimization/optimize.py` | H-05 |
| H8 | Export: state dict + code, HF format | | MVP | Straightforward | Partial: HF and torch formats work for LMs | H-05 |
| H9 | Export: ONNX, TorchScript, `torch.export` | | MVP (ONNX) / v1 | Straightforward to Substantial | Partial: legacy untested `core/features/deployment/onnx.py` | H-05 |
| H10 | Docker API deployment | Generated FastAPI server, build, run, list, remove | MVP | Substantial engineering (generalising) | **Done** for LMs: `core/engines/ml/serving/deploy.py` (`/generate`, `/fill-mask`) | H-06 |
| H11 | Generic request/response schema | Derived from model input/output ports and dataset schema | MVP | Substantial engineering | Missing | H-06 |
| H12 | Batch inference | Over a dataset version, output as new dataset version | v1 | Straightforward | Missing | H-07 |
| H13 | Kubernetes serving (KServe or Ray Serve) | Autoscaled serving on the cluster | v1 | Substantial engineering | Missing (listed "coming soon" in UI) | H-09 |
| H14 | Cloud managed targets | SageMaker, Vertex, Azure ML, HF Endpoints | Later | Substantial engineering | Missing (UI placeholders only) | H-09 |
| H15 | Edge export | ONNX Runtime Mobile, ExecuTorch, TensorRT, TFLite via conversion | Later | Substantial engineering | Missing | H-08 |
| H16 | Monitoring of deployed models | Latency, throughput, drift | Later | Substantial engineering | Missing | — |
| H17 | Legacy deployment backends | TorchServe/TF Serving modules | Later (decide keep/delete) | — | Partial: `core/features/deployment/torchserve.py`, `tensorflow_serving.py`, legacy and unused | — |

## X. Cross-cutting

| # | Feature | Description | Priority | Difficulty | Status (location) | FR |
|---|---|---|---|---|---|---|
| X1 | Projects | Ownership and grouping of all entities | MVP | Straightforward | Missing | — |
| X2 | Authentication | Local accounts + OIDC | MVP | Straightforward | Missing (audit: no API auth) | X-03 |
| X3 | Roles and quotas | Owner/editor/viewer; compute quotas | v1 | Straightforward | Missing | X-03 |
| X4 | Versioned REST API | `/api/v1/...`, OpenAPI | MVP | Straightforward | Partial: FastAPI routes exist (`api/routes/`), unversioned | X-01 |
| X5 | Python SDK + CLI | Submit, import, validate, pull/push graphs | v1 | Substantial engineering | Missing | X-01 |
| X6 | Plugin system | Entry points + manifest for components, stages, connectors, metrics, targets | v1 (internal in MVP) | Substantial engineering | Partial: stage handler registry in code (`core/pipeline/engine/handlers/registry.py`), stage catalog served to UI | X-02 |
| X7 | Sandboxed user-code execution | Containers with gVisor/Firecracker options, limits, egress policy | MVP (container), v1 (hardened) | Substantial engineering | Missing | NFR-SEC-01 |
| X8 | Secret store | Credentials injected into runs | MVP | Straightforward | Missing (`backend/.env` holds secrets; audit says rotate) | NFR-SEC-03 |
| X9 | Project bundles | Export/import graphs, recipes, manifests, run records | v1 | Straightforward | Missing | X-04 |
| X10 | Event stream | Run/node events over WebSocket and Redis | MVP (keep) | Straightforward | Partial: WebSocket + Redis events for pipelines (`frontend/src/services/websocket.js`) | — |

---

## Research items consolidated

These items are labelled **Research**. Each needs a time-boxed spike and a fallback before it can be committed to a release. Details are in [d20-risks-and-research.md](d20-risks-and-research.md).

| Item | Fallback if the research fails |
|---|---|
| C12 Fully general dynamic/data-dependent shape checking | Mark dims "unknown" and validate at runtime on a sample batch |
| C13 Accurate memory/time prediction for arbitrary graphs and strategies | Measure on a dry-run batch; show ranges |
| D7 General round-trip of edited code into the graph | Restricted subset + custom-code node fallback (D8) |
| D12 Lossless arbitrary Python ↔ graph | Not offered |
| E18 Automatic tensor/pipeline partitioning of user graphs | Manual annotations on subgraphs + framework-provided strategies for known families |
| E22 / F18 Heterogeneous synchronous training | Homogeneous groups only; heterogeneous devices for independent jobs, sweeps, or federated runs |
| F19 Training over WAN | Federated module (E21) or communication-efficient methods as an experimental plugin |
| A26 (partial) Leakage detection at quality parity on huge multimodal data | Sample-based checks with stated confidence |

## Reuse map (what existing code becomes)

| Existing code | Feature rows it serves | Action |
|---|---|---|
| `core/pipeline/engine/*` | A9, A10, F9, X10, C1 | Keep; generalise from "stages" to typed data-graph nodes; persist state in Postgres |
| `core/pipeline/engine/stage_catalog.py` + `GET /pipelines/stages` | B3, B4, X6 | Generalise into the component manifest service |
| `core/pipeline/engine/code_generator.py` | D1 (approach only) | Keep for pipeline scripts; model codegen is new |
| `core/engines/ml/*` | A11, A12, E9, E19, H1, H7, H10 | Keep as built-in stages/loop types and the LM template |
| `core/engines/data_collection/*` | A7 | Keep as source nodes |
| `core/pipeline/engine/orchestration/*`, `core/pipeline/execution/*` | F1, F2, F7 | Keep as local executor behind F3 |
| `frontend/.../PipelineVisualizer.jsx` (reactflow v11) | A9, B1 | Migrate to `@xyflow/react`; the shared editor framework grows from here |
| `core/models/`, `core/features/training/trainer.py`, `core/rag`, `core/tasks`, `old/` | — | Legacy; decide keep/delete (audit). Do not build on them |
| `core/features/deployment/onnx.py`, `torchserve.py`, `tensorflow_serving.py` | H9, H17 | Legacy; rewrite ONNX export on top of generated modules |
