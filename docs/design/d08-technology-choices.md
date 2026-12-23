# D08: Technologies and frameworks

Purpose: for each technology area, list the alternatives and trade-offs, then recommend one and say why.

Status: draft

Used by [d06](d06-high-level-architecture.md) and [d07](d07-module-architecture.md). Difficulty labels follow the [README](README.md).

**About status claims.** Facts about project maintenance, licensing and ownership change. Where this document is unsure about something as of late 2026, it marks it **[verify]**. Those items must be checked against the project's own repository and release notes before a decision is final. Nothing here was benchmarked for this platform; "fast" or "mature" means community consensus, not our measurement.

## Summary

| Area | Recommendation | Main runner-up |
|---|---|---|
| ML framework | PyTorch (primary); JAX/TF only via MGIR lowering later | JAX |
| Graph IR basis | Own MGIR (JSON), torch.fx/torch.export for import, torch.export/ONNX for export | ONNX as storage format |
| Canvas | React Flow (`@xyflow/react`) + ELK (`elkjs`) | Rete.js |
| Code editor | Monaco | CodeMirror 6 |
| Backend framework | FastAPI (keep) + SQLAlchemy 2 + Alembic + Pydantic v2 | Litestar |
| Distributed execution | Ray (Ray Train → torch DDP/FSDP); torchrun inside for non-Ray backends | Lightning Fabric + torchrun |
| Cluster | Optional Kubernetes via KubeRay (+ Kueue); local Docker by default; Slurm later | Slurm |
| Workflow engine | Own (evolved `engine`) | Dagster / Temporal |
| Metadata DB | PostgreSQL | none serious |
| Object storage | S3 API; MinIO locally | SeaweedFS / Garage |
| Dataset versioning | Own content-addressed manifests; lakeFS integration optional | DVC |
| Tracking/registry | MLflow behind `Tracker` facade | W&B (hosted), ClearML |
| Data processing | Arrow + Polars core; Ray Data for scale; DALI optional | pandas only |
| Sandboxing | Docker containers; gVisor (`runsc`) default where GPU support allows; Kata for strong GPU isolation | Firecracker |
| Federated | Flower | NVIDIA FLARE |
| Serving | Generated FastAPI server (default), Ray Serve for scaling; Triton and vLLM as targets | BentoML |
| Auth | OIDC; Keycloak bundled for self-host | Authentik / Zitadel / Ory |

## 1. ML framework

| Option | Strengths | Weaknesses |
|---|---|---|
| **PyTorch** | Dominant in research and open models; eager debugging; `torch.fx`/`torch.export` give graph capture; mature DDP/FSDP2/DTensor; ecosystem (HF, PyG, timm, Lightning) | Graph capture is partial (dynamic Python); compile stack still evolving |
| JAX | Functional, excellent for compiler-driven parallelism (GSPMD, `shard_map`); jaxpr is a clean IR | Smaller ecosystem outside Google/DeepMind-style research; users must think functionally; mutable-module UIs map poorly |
| TensorFlow/Keras | Keras 3 is multi-backend (TF/JAX/PyTorch); TFLite/LiteRT for edge | TF itself is declining in new research; Keras-on-PyTorch adds a layer |

**Recommendation:** PyTorch only for execution through at least the 12-month milestone. MGIR is written to be backend-neutral (components declare semantics, not PyTorch calls; lowering templates are per backend), so a JAX lowering is a contained project later (**E**). Keras 3 is a possible cheap route to JAX/TF: lowering MGIR to Keras 3 code gives three backends. This is worth a spike at 24 months; it is not a commitment. Custom-code nodes are PyTorch-only, so multi-backend parity is limited to graphs without custom code (**R** for parity).

## 2. Graph IR basis

| Option | Fits | Doesn't fit |
|---|---|---|
| **Own IR (MGIR)** | Exactly our needs: typed ports, symbolic shapes, subgraph defs with parameters, UI metadata, custom-code nodes, versioned component refs, JSON diffs for an editor | We must specify, version and maintain it; no external tooling |
| ONNX | Standard, broad runtime support, shape inference, protobuf | Operator-level (too low for "Transformer block" UX), no first-class subgraph *definitions* with params, custom ops awkward, protobuf not editor-friendly, no training semantics |
| torch.fx | Captures real PyTorch modules; readable codegen | Python-object graph tied to a live module; flat, no UI metadata; not a stable serialisation format |
| torch.export (ExportedProgram) | Sound, stable-ish serialised ATen graph with dynamic-shape constraints; the path to ExecuTorch/AOTInductor | ATen level, post-decomposition; loses module structure for editing; requires tracing |
| MLIR / StableHLO | Real compiler IR, multi-level, portable across XLA backends | Heavy toolchain; wrong abstraction level for a visual editor; PyTorch→StableHLO via torch-xla/torch-mlir adds dependencies **[verify current torch-mlir status]** |

**Recommendation:** own MGIR as the **source of truth and storage format**. Use each of the others at the boundary it is good at:

- `torch.fx` / `torch.export` for **import**;
- `torch.export` / ONNX for **export** and runtime portability;
- `torch.export` dynamic-shape semantics (`Dim`) as the reference model for MGIR symbolic dims, so export can map them directly.

ONNX opset semantics are the naming reference for low-level math ops. Every other IR is a *lowering target*, never the editor's model. The specification is in [d09](d09-graph-ir.md). Labels: defining and maintaining MGIR is **E**; keeping it in sync with PyTorch semantics is the main ongoing cost.

## 3. Canvas library

| Option | Strengths | Weaknesses |
|---|---|---|
| **React Flow / xyflow (`@xyflow/react` v12)** | React-native (nodes are React components, so MUI forms work inside nodes); large community; sub-flows/groups; MIT licence; already in the repo as `reactflow` v11 (`PipelineVisualizer.jsx`) | No built-in auto-layout (use ELK/dagre); performance needs care above about 1–2k rendered nodes (virtualisation, memoised nodes); some advanced examples are behind "Pro" |
| Rete.js v2 | Designed for node editors with dataflow semantics; framework-agnostic | Smaller community **[verify maintenance cadence]**; React integration via plugin; less flexible styling |
| LiteGraph.js | Canvas-rendered, fast at large graphs; used by ComfyUI (the ComfyUI organisation maintains a fork) | Imperative, canvas-drawn widgets (no React/MUI in nodes); original upstream repository largely inactive **[verify]** |
| JointJS / GoJS | Mature diagramming, built-in layouts | GoJS is commercial; JointJS+ is commercial for advanced features; heavier and more "diagram" than "node editor" |

**Recommendation:** React Flow (`@xyflow/react`), with `elkjs` (layered algorithm, run in a web worker) for auto-layout of DAGs and ports. Mitigate the scale limit by design rather than by library: subgraphs are collapsed by default, so typical views have fewer than 300 nodes. If a fully expanded large model view is needed, offer a read-only canvas/WebGL renderer (for example, a Netron-style view) instead of making the editor handle 10k nodes. The upgrade from `reactflow` v11 to `@xyflow/react` v12 is **S**.

## 4. Code editor

| Option | Strengths | Weaknesses |
|---|---|---|
| **Monaco** | VS Code editor: Python highlighting, multi-file models, diff editor, decorations (for node↔code highlighting), LSP via `monaco-languageclient` (pyright/basedpyright) | Large bundle (lazy-load it); mobile support weak |
| CodeMirror 6 | Small, modular, excellent extension model, good on mobile | Fewer IDE features out of the box; LSP integration is more work |

**Recommendation:** Monaco, lazy-loaded. The diff editor is needed for the code-sync preview ([d12](d12-codegen-and-sync.md)), and decorations are needed for the source map. CodeMirror stays an option for small inline code fields in forms.

## 5. Backend framework

Keep **FastAPI**: it is in place, async, uses Pydantic v2 (which MGIR and the manifests also use), and generates OpenAPI that the frontend and SDK can be generated from. Add SQLAlchemy 2 (already pinned in `pyproject.toml`, unused) with Alembic migrations and `asyncpg`. Alternatives (Litestar, Django + DRF, a Go control plane) bring no benefit large enough to pay for a rewrite. Rule: the control plane never imports `torch` at import time, which keeps API start-up fast and memory low. Torch-dependent work runs in workers or sandboxes.

## 6. Distributed execution

| Option | What it is | Fit |
|---|---|---|
| **Ray + Ray Train** | General distributed runtime (actors, placement groups, autoscaler) plus Train wrappers that launch torch DDP/FSDP process groups; Ray Data for streaming input; Ray Tune for sweeps; Ray Serve for serving | One runtime for train, data, sweeps and serving; works on a laptop, VMs (`ray up`) and Kubernetes (KubeRay); handles gang placement and worker restarts |
| Lightning Fabric | Thin library over torch.distributed (strategies: DDP, FSDP, DeepSpeed) inside *your* loop | Excellent inside the runtime; does not launch or schedule across machines by itself |
| plain `torchrun` (torch elastic) | PyTorch's launcher with rendezvous and elastic restarts | Minimal dependencies; we would build placement, monitoring and multi-node launch ourselves |
| Horovod | Ring-allreduce library | Activity has declined sharply **[verify maintenance status]**; PyTorch-native DDP/FSDP has superseded it for our use |
| DeepSpeed launcher | Launcher + ZeRO, offload, pipeline engine | Valuable *optimisations*; its launcher (pdsh/ssh-based) is not a scheduler |

**Recommendation:**

- **Ray** is the distributed backend.
- Inside each rank, `platform_runtime` uses **native torch.distributed** (DDP, FSDP2, DTensor for tensor parallelism, `torch.distributed.pipelining` for pipeline parallelism, `torch.distributed.checkpoint`) directly, rather than through Fabric. That keeps one less abstraction between generated code and PyTorch, and generated standalone projects can use `torchrun` with the same code.
- DeepSpeed ZeRO and offload are an optional strategy plugin.
- For the Kubernetes-without-Ray or Slurm cases, the same runtime starts under `torchrun`, because the backend interface hides the launcher.

Fabric was a close second. It would be the choice if we wanted strategy switching with less code, and adopting it later inside `platform_runtime` is cheap. Labels: Ray integration is **E**; torch strategies are **E**; automatic TP/PP for arbitrary graphs is **R** ([d05](d05-technical-feasibility.md)).

## 7. Cluster backend

| Option | Strengths | Weaknesses |
|---|---|---|
| **Kubernetes + KubeRay (+ Kueue)** | Standard in orgs and clouds; KubeRay gives RayCluster/RayJob CRDs; Kueue adds quota and gang admission; Kubeflow Trainer is an alternative operator | Heavy for laptops and small labs; GPU operator setup |
| Slurm | Dominant on HPC and university clusters; excellent batch scheduling | No container-native multi-tenancy by default; integration via `sbatch` + Ray-on-Slurm or torchrun. Ownership changed recently **[verify: reported acquisition of SchedMD by NVIDIA]** |
| Nomad | Simpler than Kubernetes; GPU device plugin | Smaller ML ecosystem; licence changed to BSL in 2023 |
| Bare machines (our agent + Docker) | Zero infrastructure; matches "remote desktops", "BYO GPU box" | We own health, placement and networking |

**Recommendation:** three backends behind the same interface.

1. **Local / bare**: today's Redis worker pool plus the node agent and Docker. This is the default.
2. **Ray on VMs or bare nodes**: for multi-node without Kubernetes.
3. **Kubernetes via KubeRay**, with Kueue for quota.

A Slurm adapter (Ray-on-Slurm or `sbatch` + torchrun) follows when there is user demand. Kubeflow Pipelines is not adopted (see §8). Kubeflow Trainer is noted as an alternative to KubeRay for non-Ray jobs **[verify Trainer v2 API stability]**.

## 8. Workflow engine

| Option | Strengths | Weaknesses for us |
|---|---|---|
| **Own (evolved `engine`)** | Already works and is tested: DAG execution, per-node pause/resume/stop, pending-node edits, retries, artifact wiring, WebSocket events, stage catalog | Must add durability (Postgres) and typed ports ourselves |
| Prefect | Pythonic, dynamic flows, good UI | Its own UI/state model would duplicate ours; fine-grained pause of running steps is not its model |
| Dagster | Asset-oriented (fits datasets), strong lineage | Code-defined assets clash with user-drawn graphs; heavy |
| Argo Workflows / Kubeflow Pipelines | Kubernetes-native, scalable | Kubernetes required; laptop profile impossible |
| Temporal | Durable execution, excellent reliability semantics | Another cluster service; workflows are code, not user graphs; a learning curve |

**Recommendation:** keep our own engine; the graphs are user-authored data, and our controls (scraper-level pause, node settings edits) are product features. Make it durable (Postgres + outbox) and keep it small, because heavy work is delegated to runs. Re-evaluate **Temporal** if the engine's reliability work grows past about one engineer-quarter. Its durable-execution model is the right one, and adopting it would mean writing an interpreter workflow that walks our graph, which is feasible.

## 9. Metadata database

**PostgreSQL** (16+): relational integrity for projects, graphs, runs and lineage; JSONB for MGIR documents and manifests; `LISTEN/NOTIFY` for the outbox relay; recursive CTEs for lineage queries; also MLflow's backend store. SQLite is supported only for tests. A graph database for lineage is not needed at our scale (recursive CTEs suffice). Label: **S**.

## 10. Object storage

The **S3 API** everywhere. MinIO for laptop and self-hosted profiles; any S3-compatible store (AWS S3, GCS via the interoperability API, Ceph RGW, R2) in production. **[verify]** MinIO's licence is AGPLv3, and in 2025 it changed its community edition distribution (the admin console was removed from the community build, binaries were reportedly no longer published). Check the current state. Keep SeaweedFS and Garage as drop-in alternatives; we rely only on the S3 API. Use pre-signed URLs for browser upload and preview, and prefix-scoped credentials for sandboxes. Label: **S**.

## 11. Dataset versioning

| Option | Strengths | Weaknesses |
|---|---|---|
| **Own content-addressed manifests** | Exactly the granularity we need (sample-level hashes, splits, labels, lineage to runs); stored in our Postgres + object store; no extra service | We build diffing and garbage collection |
| lakeFS | Git-like branches/commits over object storage; zero-copy | Extra service; repository/branch model to map onto projects |
| DVC | Git-centric, widely known, good for code+data in Git | Assumes a Git working copy; awkward as a server-side service. **[verify: corporate ownership of DVC changed in 2025]** |
| Delta Lake / Apache Iceberg | Table versioning for tabular data at scale | Tabular only |

**Recommendation:**

- **Own manifests**: a Parquet table of samples with `sha256` plus a JSON version header, with blobs deduplicated by hash under `objects/sha256/…`.
- Optional **lakeFS** integration as a connector for organisations that already use it.
- **DVC** import/export for interoperability: read `.dvc` files and export a version as a DVC-tracked directory.
- Iceberg/Delta as tabular *sources* via connectors.

Label: **S–E**. Details in [d16](d16-storage-and-experiments.md).

## 12. Experiment tracking and model registry

| Option | Strengths | Weaknesses |
|---|---|---|
| **MLflow** (3.x) | Open source, self-hostable, tracking + registry + model format; already a dependency (`mlflow>=3.16.1` in `pyproject.toml`) | UI is basic for large comparisons; we will build our own UI views anyway |
| Weights & Biases | Best-in-class UI, sweeps, reports | Hosted SaaS by default; self-hosted is paid; acquired by CoreWeave in 2025 **[verify terms]** |
| ClearML | Open source, includes orchestration and data management | Overlaps heavily with what we build (agents, queues); harder to use only the tracking part |
| Aim | Fast open-source metric explorer | Narrow scope (no registry); **[verify maintenance cadence]** |

**Recommendation:** MLflow behind a platform `Tracker` interface. Our UI reads tracking data through our API, so users never need the MLflow UI. Adapter plugins for W&B and ClearML let users mirror runs to tools they already use. Label: **S**.

## 13. Data processing

| Option | Use |
|---|---|
| **Apache Arrow / Parquet** | Canonical in-memory and on-disk format for manifests, tabular data, predictions |
| **Polars** | Default dataframe engine in stages (fast, lazy, Arrow-native) |
| pandas | Compatibility for user code and plugins (Arrow-backed dtypes) |
| **Ray Data** | Streaming, distributed preprocessing and feeding of training when the Ray backend is used; last-mile into torch |
| NVIDIA DALI | GPU-accelerated image/video/audio decode and augmentation; optional plugin for throughput-bound vision/video |
| WebDataset / MosaicML Streaming (`streaming`) | Shard formats for large media datasets **[verify `streaming` maintenance after the Databricks acquisition]** |
| torchvision v2, torchaudio, Albumentations, PyG, Open3D | Modality transforms behind stage plugins |

**Recommendation:** Arrow as the interchange format, Polars in core stages, Ray Data for scale-out, DALI and the shard formats as plugins. Avoid Spark: the `main.py` stub to initialise Spark is removed. Spark can be a connector later. (Update: Spark came back as an optional extra, first for text preprocessing (ISS-0417), then as a data-pipeline framework. Polars and Spark are data-pipeline frameworks as optional first-party plugins, `plugins/modelwright-polars` and `plugins/modelwright-spark`, so a default install has neither (ISS-0554).) Label: **S** for each piece, **E** to make it coherent.

## 14. Sandboxing user code

| Option | Isolation | GPU | Ops cost |
|---|---|---|---|
| Docker (runc) | Namespaces + cgroups; shared kernel | Native (NVIDIA Container Toolkit) | Lowest |
| **gVisor (`runsc`)** | User-space kernel intercepts syscalls; strong reduction of kernel attack surface | `nvproxy` supports NVIDIA GPUs for a list of driver versions and CUDA workloads **[verify current coverage, including NCCL/multi-GPU]** | Moderate; some syscall/IO overhead |
| Firecracker | microVM, strong isolation, fast boot | No general GPU passthrough **[verify]** | High (custom orchestration; e.g. via firecracker-containerd or Kata) |
| Kata Containers | Lightweight VMs as an OCI runtime | PCI passthrough (VFIO) possible | Moderate-high; needs virtualisation support on hosts |

**Recommendation:** tiered by trust and hardware.

- Single-user laptop: Docker (runc), with no secrets mounted.
- Multi-user team/cluster: **gVisor by default**, falling back to **Kata** for GPU workloads where `nvproxy` does not cover the driver, NCCL or interconnect needs.
- Firecracker only for CPU-only, short-lived, high-churn sandboxes (the custom-code shape-inference pool) if gVisor start-up latency proves too high.

All tiers get:

- seccomp/AppArmor profiles;
- read-only root filesystem;
- no API credentials;
- prefix-scoped object-store tokens;
- default-deny egress, with an allow-list for package mirrors during image builds only;
- cgroup limits.

Details in [d17](d17-security-and-isolation.md). Label: **E**.

## 15. Federated learning

| Option | Strengths | Weaknesses |
|---|---|---|
| **Flower** | Framework-agnostic, PyTorch-friendly, active community, simulation engine (on Ray), strategies (FedAvg, FedProx, FedOpt…), secure aggregation and DP utilities, SuperLink/SuperNode deployment model | Newer deployment APIs changed across 1.x releases **[verify API stability]** |
| NVIDIA FLARE | Production-oriented, strong security and provisioning, used in healthcare | Heavier; more NVIDIA-ecosystem oriented |
| FedML | Broad, includes MLOps | Rebranded under TensorOpera **[verify current open-source status]** |
| PySyft | Privacy research | Shifted focus to remote data science **[verify]** |
| TensorFlow Federated | Research | TF-only |

**Recommendation:** **Flower** as the `flower` execution backend (a later module, 24-month scope):

- the server runs as a platform job;
- clients are node agents bound to local datasets or external Flower SuperNodes;
- the model comes from the same MGIR → torch lowering;
- the recipe's `loop: federated` supplies the strategy, rounds and client fraction.

It is kept explicitly separate from DDP: different run type, different failure semantics, different trust model. Label: **E**.

## 16. Serving

| Option | Strengths | Weaknesses |
|---|---|---|
| **Generated FastAPI server** (current `core/engines/ml/serving/deploy.py` approach) | Simple, works today, any model, easy to customise | No dynamic batching, manual scaling |
| Ray Serve | Python-native, autoscaling, model composition; fits the Ray backend | Requires Ray in serving |
| NVIDIA Triton Inference Server | High performance, multi-framework (ONNX, TensorRT, PyTorch), dynamic batching | Operational complexity; NVIDIA-centric. **[verify: product rebranding/positioning within NVIDIA Dynamo in 2025]** |
| vLLM (and SGLang) | State of the art for LLM serving | LLM-only |
| BentoML | Good packaging DX, adaptive batching | Another packaging format |
| TorchServe | PyTorch-native | Marked as limited maintenance by the PyTorch project in 2025 **[verify]**; do not adopt |
| ONNX Runtime / ExecuTorch / LiteRT | Edge and embedded runtimes | Export-dependent |

**Recommendation:** deployment *targets* are plugins.

- Ship the generated FastAPI server (generalised from `core/engines/ml/serving/deploy.py`, with the signature taken from MGIR) as the default.
- Ship Ray Serve for scale-out.
- Add vLLM as the target for LLM-family graphs (it replaces the current `/generate` server for those).
- Add Triton for ONNX/TensorRT exports.
- Edge targets use ONNX Runtime Mobile, ExecuTorch and LiteRT artifacts.

Label: **S–E**.

## 17. Authentication and authorisation

- **Current state:** none. There is no API authentication ([01-audit.md](01-audit.md)).
- **Recommendation:**
  - **OIDC** with the authorization-code flow + PKCE for the SPA, and JWT validation in FastAPI middleware;
  - **Keycloak** bundled in the self-hosted compose and Helm profiles. It is mature and has groups, SSO and LDAP federation.
- **Alternatives:**
  - Authentik, Zitadel and Ory (Kratos/Hydra) are lighter or more modern;
  - hosted IdPs (Auth0, Entra ID, Google) are fine because we depend only on OIDC.
- **Authorisation:**
  - project-level RBAC (`owner`, `maintainer`, `member`, `viewer`) in our database;
  - an optional policy engine (OpenFGA or Cerbos) if fine-grained sharing is needed later.
- **Non-user tokens:**
  - machine tokens for the SDK/CLI as personal access tokens;
  - node agent tokens issued at registration;
  - run tokens that are short-lived and scoped to one run's runtime API and object-store prefix.

Label: **S**.

## 18. Other choices (brief)

- **Events and queues:** Redis Streams. Kept from `engine/orchestration`, which already uses consumer groups and leases. NATS JetStream or Kafka are considered only if event volume outgrows Redis; metrics are batched per rank, so this is unlikely early.
- **Frontend state and data:** TanStack Query (server cache) plus Zustand (editor state); JSON Schema forms with `@rjsf/mui`, or our own renderer extended from `StageConfig.jsx` (decided in [d10](d10-visual-editor.md)).
- **Metric charts:** Recharts (already used) for small charts. For long live series, uPlot or ECharts. Recharts slows down with tens of thousands of points.
- **Symbolic shapes:** SymPy for the expression engine (it is also what PyTorch's ShapeEnv uses), wrapped so that a faster engine can replace it.
- **Code manipulation:** `libcst` (it preserves formatting and comments) for codegen and sync; `ruff format` on output.
- **Hyper-parameter search:** Optuna (backend-agnostic); Ray Tune when on Ray.
- **Observability:** OpenTelemetry, Prometheus and Grafana; NVIDIA DCGM exporter on GPU nodes.
- **Packaging of user environments:** `uv` lockfiles (the backend already uses `uv.lock`) used to build per-project images, cached by lockfile hash.

## 19. Decisions other documents depend on

1. MGIR is the source of truth. Every other IR is an import or export boundary.
2. `platform_runtime` uses native torch.distributed; Ray is the launcher and scheduler, not a training API that user code must know.
3. The control plane never imports torch at import time and never executes user or plugin code (except manifests and trusted first-party shape rules).
4. Every heavy operation, including export, evaluation, inspection, import tracing and batch inference, is a **run** on the execution plane.
5. Anything external (tracking, storage, cluster, serving, IdP) sits behind a platform interface, with one reference implementation at first.
