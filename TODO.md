# TODO: planned work and improvements

Planned work that is not a defect. Defects and debt are tracked in
[`docs/design/ISSUES.md`](docs/design/ISSUES.md). The long-term plan and phases are in
[`docs/design/d19-mvp-and-roadmap.md`](docs/design/d19-mvp-and-roadmap.md).

Rules:
- Tick an item (`[x]`) when it is done, with the commit or PR, and remove it at the next clean-up. Done items don't
  pile up here.
- Link the design document or `ISS-NNNN` an item comes from. A code comment `TODO` must point to an item here or to an
  issue.

## Owner actions (repository settings, not code)
- [x] Exposed credential removed (ISS-0014), as reported by the owner.
- [x] Turn on GitHub private vulnerability reporting (Settings → Code security), enabled 2026-12-20. `SECURITY.md` and the conduct
  reporting rely on it.
- [ ] Branch ruleset on `main` (Settings → Rules → Rulesets). Require these status checks: `gate`, `commits`, `pr-title`,
  `pr-body` and `CodeQL`. Allow squash merges only, block force pushes and deletion, 0 required approvals while one
  person merges, and do not require branches to be up to date. `gate` (`scripts/ci_gate.py`) stands in for `tests`, `ruff`,
  `mypy`, `architecture`, `lint-build` and `compose`: those workflows run only when matching files change, so they
  cannot be required one by one, but `gate` runs on every pull request and waits for exactly the ones the changed files
  trigger. Leave `npm-audit` and `pip-audit` advisory. The first pull request with `gate` merged must be checked for
  the name `gate` before the rule is saved.
- [ ] Each clone: `git config core.hooksPath .githooks && git config commit.template .gitmessage`.
- [ ] Once the job summaries of a few backend pull requests show that pytest-testmon's choice holds every test that
  failed, set the repository variable `TESTMON_SELECT` to `on` (Settings → Secrets and variables → Actions →
  Variables), so pull requests run only those tests (ISS-0638).

## Verify recent changes
- [x] Browser-tested 2026-12-21 on a throwaway stack (own backend and Redis, demo project, real Docker): Sweeps (create,
  pause, resume, stop, rename, delete, train best), Automations (create, validate, toggle, run now, duplicate), Deployments
  (deploy, restart, remove) and Monitoring (traffic, drift, alert rules). Found ISS-0462 to ISS-0465.
- [x] Browse and import from a storage connection (S3 and local folder), 2026-12-21, branch `feat/storage-browse-import` (ISS-0466).
- [x] GCS and Azure Blob connections browsed and imported from (ISS-0467).
- [x] Storage browsing through the real SDKs against emulators in CI: S3 (SeaweedFS) with a connection's own keys, GCS
  (fake-gcs-server) and Azure (Azurite), listings that need the provider's cursor, walks, reads and the root boundary
  (`tests/storage/test_storage_emulators.py`). Branch `test/storage-emulators`.
- [ ] Storage browsing is not yet checked against a real AWS S3 bucket, GCS bucket or Azure account (sign-in, IAM
  refusals), or with auth on (a viewer is refused); images do not install the `cloud-storage` extra.
- [ ] Still not browser-tested: Batch Inference beyond loading; Automations edit of triggers and conditions, and a schedule
  firing on its own; Rollouts; deployment API keys and Try it; Compute machine rename and remove against shared workers (ISS-0411).
- [x] Restart on a deployment and Stop on a sweep now ask first (ISS-0514, branch `fix/ui-cosmetics`).
- [x] Cosmetics seen 2026-12-21: a single latency point is drawn as a dot; the seeded automation runs as the project
  automation account, not a user id (ISS-0567); a cron field keeps its expression with the words under it; the sweep
  Setting list leaves out settings a sweep cannot vary (ISS-0568); alert texts say "over the last N minutes" and the
  rule column is "Window (min)"; an unreadable image is named, not PIL's repr (ISS-0569). Branch `fix/ui-cosmetics-2`.
- [x] The Model Studio first view of a graph is readable and the sidebar counts follow navigation (ISS-0514).
- [x] The Runs loss chart labels a language model's steps as steps while it is in its first epochs. Branch `fix/ui-cosmetics-2`.
- [x] The Model Studio open dialog asks first and offers Delete anyway (ISS-0514).
- [x] Delete guard (ISS-0384, ISS-0394): a model graph a registered model was trained from is guarded (ISS-0570). Branch `fix/graph-delete-guard`.
- [x] Build the new backend image and run `docker compose up --build` end to end (ISS-0017): UI, API, coordinator and
  two workers sharing `../var`. Done 2026-12-18 with the full pipeline including deployment, branch `fix/compose-deploy-runner`.
- [x] Container setups for one machine and several (`docker-compose.{gpu,remote,worker,worker-gpu}.yml`); CPU shapes run.
- [ ] Run the GPU container files on a host with a working driver, and the several-machine setup on two real machines.
- [ ] Run the full pipeline once on a GPU machine (training, fine-tuning, optimization, Docker deploy with a CUDA base
  image). Also check there what NVML discovery and step metering record (ISS-0005, ISS-0185): the steps' `placement`
  GPUs, `memory_used_gb`, and the GPU-hours on the Compute cost report.
- [ ] Run the new compute paths for real: a Ray cluster of several machines (one machine is done, ISS-0452), a worker killed mid-training with
  Redis (crash resume, ISS-0451), an SSH GPU machine provisioned from `POST /compute/cloud/machines` (ISS-0453), and quotas
  with preemption on two concurrent runs (ISS-0450). All are tested with fakes only.
- [x] Pause-to-checkpoint as a gentler preemption (ISS-0450), also when a more urgent step waits for a unit; branch `feat/preempt-to-checkpoint`. The Compute screen's quotas and cloud machines and the
  Lambda and RunPod targets are built (D23 phases 3 and 7).
- [x] Machine page (D28 phases 1 and 2): a page per machine with its live steps, workers, checks, usage and step history.
  Branch `feat/machine-detail-view`.
- [x] Machine page follow-ups (D28 §7): a compact Machines list, a read-only page for project members, machine history
  retention (`COMPUTE_MACHINE_HISTORY_DAYS`) and the Runs tab's `step` parameter. Branch `feat/machine-page-follow-ups`.
- [x] Machine page phase 3 (D28 §9): the last lines of a worker's log on demand, asked of the node agent over the plan
  channel, redacted, at most 64 KB, audited as `machine_log_viewed`. Branch `feat/machine-worker-log`.
- [ ] Join a worker on a second real host with `COMPUTE_REQUIRE_REGISTRATION=true` and a join token, then revoke it
  (ISS-0186; tested only against one local Redis).
- [ ] Hold one live assistant conversation with a real `ANTHROPIC_API_KEY` (a goal, a failed-run question, apply a
  draft) and record the result in ISS-0217; the assistant is tested only against a fake Anthropic client.
- [x] Demo data on every screen (ISS-0190): `python -m backend.seed` fills the Demo project through the stores and the
  API (real CPU runs, registry, people, data pipeline, bundle, audit); `SEED_DEMO_ON_FIRST_START` seeds an empty
  database (off by default). Branch `feat/full-demo-seed`.
- [ ] Run `python -m backend.seed --deploy` on top of the new demo with Docker (`SEED_DEPLOY_TEST=1 pytest
  tests/seed/test_demo_deploy.py`): not run in `feat/full-demo-seed`, whose `--deploy` path changed only in how it
  reuses the registered model and the running app.

## Data, labeling and admin follow-ups (branch `worktree-agent-ae296eb144d8a5a6e`)
- [x] Storage connections create, edit and delete; labeling task and sweep edit; dataset delete blocked by readers;
  Parquet preview and columns; automation reference checks; user delete and Team disable; Rotate in the secret dialog;
  settings backup and reset with the runtime overrides; Hub models without `model_type` (ISS-0148, ISS-0243 to ISS-0247,
  ISS-0271, ISS-0273 to ISS-0275).
- [x] A rotation-policy field on the secret add and edit forms (ISS-0320).
- [x] Add automation triggers and path-based readers to the dataset delete check (ISS-0321).

- [x] Versioning and connections (D22, ISS-0359): phases 1 to 7 and per-stage recipes built 2026-12-20 (see D22 "Build status"). Nothing left (recipe entries per step and the `dependency_changed` trigger were built last).

## CI/CD
- [ ] Turn the real-cluster Kubernetes tests back on in CI (disabled 2026-12-26, ISS-0600): start a kind cluster in a job
  of its own, set `KUBERNETES_TEST_CONTEXT` and run `tests/shared_memory/test_kubernetes_launcher.py`.
  They were already being skipped: `kind load docker-image python:3.12-slim` failed on the runner; fix that first.
- [x] Decide on CD: publish the backend image to GitHub Container Registry on pushes to `main` and on tags. The
  `docker` workflow only builds today; publishing needs `packages: write` and a tagging scheme. `publish.yml`
  (backend and frontend images; `main`, `sha-…`, semver tags). Branch `chore/frontend-hygiene`.
- [x] Drop the Docker image builds from pull-request CI (`docker.yml` keeps only the Compose file check; images are
  still built by `publish.yml` on `main` and tags). Branch `ci/drop-docker-image-builds`.
- [x] Faster CI installs: use the CPU-only torch index for Linux in `backend/pyproject.toml` (`[tool.uv.sources]`).
  Today the locked torch from PyPI pulls CUDA wheels (several GB). Check that local GPU use still works.
- [x] Faster image rebuilds: a BuildKit cache mount for uv (`--mount=type=cache,target=/root/.cache/uv`) in
  `backend/Dockerfile`.
- [x] Make the `mypy` job blocking once its baseline is stable on CI. Branch `chore/frontend-hygiene`.
- [x] Dependabot (pip/uv, npm, GitHub Actions) and a security scan (e.g. `pip-audit`, `npm audit`, CodeQL). Branch
  `chore/frontend-hygiene` (ISS-0041).
- [x] Burn down the lint baselines (`scripts/lint_baseline/`), starting with the files added on this branch
  (`core/engines/ml/*`: missing annotations and docstrings). Branch `refactor/lint-burn-down` (both baselines empty).

## Training (d13)
- [ ] Share the CPU cores between steps that train at the same time: up to `PIPELINE_WORKERS` steps run together and
  PyTorch starts a thread per core in each, so they slow each other down (`torch.set_num_threads` per step).
- [x] Shared optimisation options (AMP, accumulation, EMA, param groups, more optimizers, determinism), training-program plugin API with VAE and diffusion programs, DDP/FSDP on one node (tested on CPU). Branch `worktree-agent-af48e6b4e25c75787`.
- [x] Distributed: NCCL/GPU DDP and FSDP verified on two GPUs (graphs, programs, language models); FSDP optimizer-state checkpoints; distributed language-model training (ISS-0472, ISS-0564).
- [ ] Distributed: a multi-machine run on hardware; GAN and custom-component graphs across processes; EMA under FSDP; distribution fields on the finetuning stage.
- [x] Training programs: flow matching (ISS-0565).
- [ ] Training programs: loading programs from user plugins, moving supervised and GAN onto the generic loop.
- [x] Wire optimizer, scheduler, gradient clipping, mixed precision, checkpointing and early stopping into
  `core/engines/ml/modalities/text/trainer.py` (ISS-0002). Branch `feat/training-controls`.
- [x] Live loss and metric charts in the Pipeline Runs tab (the stage reporter already sends metrics). Branch
  `feat/live-loss-charts`.
- [x] Resume a stopped training step from its last checkpoint. Branch `feat/training-controls`.

- [x] Recipe from a pipeline (ISS-0392): `POST /recipes/from-pipeline` and a "Create recipe" action on the Pipeline
  Canvas, seeded from the Training step, the bound graph and dataset, and one `stages` entry per other stage in it.
- [x] Recipe form without repeated questions (ISS-0392): a graph-bound recipe stores `model_type: graph` and hides
  Model family; the dataset's target setting prefills Target column and Task.
- [x] Recipe sections for stages the attached pipeline lacks shown as unused, and pipeline steps the recipe does not cover
  flagged (ISS-0394).

## One pipeline for any model (D29, ISS-0729; design under review)
- [ ] Models from components (D31): manifest reader, writers, one loader, one server, one evaluator (ISS-0729).
- [x] Characterization tests for each trainer (D29 §9): `backend/tests/characterization/`.
- [x] Value types with meaning, and the compatibility check (`ml/runtime/values.py`).
- [x] The generic loop takes a source, a training scheme, early stopping, target metric and best weights.
- [x] Graph, vision-language, GAN and language trainers onto the loop, in that order.
- [x] Measure each moved trainer against the old one on a GPU (D29 §9, 2027-01-02): all within 5 % in speed and GPU memory;
  the GAN takes about 80 MB (6 %) more host memory, a fixed amount.
- [x] Training stage builds the run from components (`ml/components.py`, `ml/training/assembled.py`).
- [x] One evaluator for assembled runs, the same code as their validation (`ml/evaluation/assembled_model.py`).
- [x] One interface for the built-in evaluations (`ml/evaluation/formats.py`).
- [ ] Save language, graph and vision-language models as components, so they are trained, evaluated and served from parts
  (their own measuring and loading code today).
- [x] One server for assembled runs (`ml/runtime/pipeline_runtime.py`).
- [x] Move the language, graph, estimator and vision-language servers onto it: one app, and the routes of each format
  as a runtime module.
- [x] Definition of done: a new file format and model as a plugin only (D29 §7; `backend/tests/plugins/rings/`).
- [x] A model sized from the data: `size(types)` on a model component (ISS-0733).
- [x] Repeat step, engine and API: a group of steps run in rounds until a condition holds (D29 §11).
- [x] Repeat step in the builder: group steps, set its condition, show the rounds of a run (D29 §11).
- [x] Repeat step: hold a round while people label, without holding a worker or memory (D29 §11): the Wait for labels
  step.
- [x] Streaming data sources for assembled runs: bounded memory, shards, background loading, resume in place (D29 §5).
- [x] The language, graph, vision-language and GAN trainers no longer hold large data: mapped token and table files,
  pictures read per batch (ISS-0414).
- [x] Each process of a distributed run reads its own part of a streamed source, whatever the shard sizes.

## Evaluation (ISS-0731)
- [x] ROUGE, average precision, and scoring a predictions file (ranking, boxes, masks).
- [x] FID for generated images.
- [x] A judge model that rates a language model's answers.
- [x] Benchmark suites (`lm-eval`).

## Production readiness (D30; order under review)
- [ ] Work through [D30](docs/design/d30-production-roadmap.md), P0 first; close each item's issue when its check passes.

## Data (d11)
- [x] Polars and Spark frameworks for the data-pipeline table steps, as first-party plugins (ISS-0554).
- [x] PySpark engines of the Preprocessing and Featurize stages moved into the Spark plugin (ISS-0556).
- [x] Plugins in Docker and through `uv sync`: the backend's `plugin-<name>` extras, the image's `PLUGINS` build
  argument (Compose, the GHCR `-plugins` backend image; ISS-0560).
- [x] Data pipelines: a Code view that shows the pipeline as a script for its framework (next to YAML).
- [x] Data pipelines: Filter by domain, a URL blacklist step (ISS-0561).
- [x] Data pipelines: the canvas labels a Join's first and second input (ISS-0562).
- [x] Data pipelines: a `modalities` tag on steps and row streams, so the palette shows the steps that fit and the
  validator refuses a wrong connection; universal steps stay untagged.
- [x] Data pipelines: text steps that reuse the text engine: clean, filter by length and language, near-duplicate
  removal, chunk.
- [x] Data pipelines: a WARC source, HTML text extraction, fastText language detection, and tokenize and pad, in the
  `modelwright-web-text` plugin (kind `data_step`).
- [x] Data pipelines: a join step with a second input (key columns; matched rows or every row of the first input).
- [x] Data pipelines: Spark versions of the text steps where the framework helps (clean, filter, near duplicates; ISS-0557). Polars: none, see the issue.
- [x] Data pipelines: an opt-in build mode that fuses consecutive Spark steps into one plan (rows stay in Spark; ISS-0559).
- [x] Test split in preprocessing (ISS-0013). Branch `feat/data-stages`.
- [x] Dataset upload screen (the `POST /preprocessing/upload` endpoint exists). `/datasets` page and API. Branch `feat/data-stages`.
- [x] Import from the Hugging Face Hub as a data-collection source (`huggingface`, dataset viewer API). Branch `feat/data-stages`.
- [x] Show `stats.json` (document counts, duplicates removed, lengths) in the step details. Branch `feat/data-stages`.
- [x] Connectors: Kaggle, OpenML, torchvision datasets; GCS and Azure Blob connection checks (ISS-0411).
- [x] Hugging Face bucket connections (`hf://buckets/<namespace>/<name>`, ISS-0530): live check, browse and import, with a token secret for private buckets. Browsing real bucket content is not yet checked: the one bucket tried live was empty.
- [x] Evaluation slices and train/test leakage (exact, near-duplicate, group) for image-folder classifiers; dataset `split_leakage` check (ISS-0112, ISS-0412).
- [x] Streaming record sources (`s3://` platform bucket shards, `hf://`) behind `load_records` (ISS-0414).
- [x] Synthetic rows: the `synthesize` data-pipeline step (table, text, image).
- [x] `graph` and `point_cloud` modalities featurized into descriptor tables (ISS-0413).
- [x] Leakage and slices for table and text evaluation (ISS-0412).
- [ ] A native graph/point-cloud network; epoch-wise streaming training.

## Evaluation and deployment (d07, d18)
- [x] Batch inference stage (run a stored model over a dataset). Branch `feat/batch-inference`.
- [x] Export stage: `torch.export` / ONNX (ISS-0006), as an `onnx` optimization of graph models. Branch `feat/onnx-export`.
- [x] Kubernetes deployment target: image, hardened manifests, optional push and `kubectl apply`. Branch
  `feat/k8s-manifests`. Still to do: apply it once against a real cluster (kind or minikube).
- [x] Cloud deployment targets (SageMaker, Azure ML, Vertex AI, HF Endpoints) behind one interface
  (`core/engines/ml/serving/cloud/`), credentials from project secrets, SDKs optional. Branch `feat/cloud-deploy-targets`.
  Still to do: one live deployment per provider (ISS-0197) and builds through the deploy runner (ISS-0198).
- [x] Assistant on the Pipeline Canvas and in Model Studio (d21 "Assistant", un-deferred 2026-12-20): Claude with
  read-only tools, conversations per project, proposals the user applies. Branch `feat/assistant`. Streaming replies done 2026-12-21 (ISS-0216).
- [x] Assistant on every screen: a floating button with a chat that knows the open screen. Branch `feat/assistant-everywhere`.
  Still to do: a live check (ISS-0217).

- [x] Classroom (`/classroom`), federated learning simulator (`/federated-jobs`), `modelwright-sdk` and the `mw`
  CLI, Python code view of a pipeline (ISS-0101, ISS-0105, ISS-0084). Uncommitted at the time of writing. Still to do:
  a federated pipeline stage and real datasets/graphs across sites, classroom reminders (ISS-0484, ISS-0485, ISS-0481).

## Platform foundations (d19 phase 0)
- [x] Run history store, SQLite or Postgres (ISS-0004 slice 1). Branch `feat/platform-foundations`.
- [x] Artifact, step-log and metrics tables with Alembic migrations (ISS-0004, d16). Branch `feat/run-store-tables`.
- [x] Opt-in API tokens, UI token prompt (ISS-0001 slice 1). Branch `feat/platform-foundations`.
- [x] OIDC sign-in, users and platform roles; token management in the UI (ISS-0001 slice 2). Branch `feat/auth-roles`.
- [x] Projects and per-project roles (ISS-0045). Branch `feat/projects`.
- [x] Close the remaining project-scoping gaps: WebSockets, literal input paths, legacy job routes (ISS-0046). Branch `fix/project-scoping-gaps`.
- [x] Lineage between step inputs and outputs, with a Runs tab view (ISS-0004, d16 §3). Branch `feat/lineage`.
- [x] Job records that survive a restart (ISS-0004, d16 §3). Branch `feat/job-history`.
- [x] Artifacts tab: run outputs (datasets, tokenizers, models, reports, endpoints) with details, preview and download (d16 §3). Branch `feat/artifacts-tab`.
- [x] Projects as workspaces: projects page first, sidebar project list, per-project browser state, scoped statistics and containers (ISS-0057). Branch `feat/project-workspaces`.
- [x] Object storage behind an artifact store interface (S3 API; SeaweedFS in Compose). Branch `feat/artifact-store`.
- [x] Decide on the legacy packages (ISS-0007, ISS-0008): unreachable modules and Spark removed.

## Model Studio MVP (d09, d10, d12; d19 phase 1)
- [x] Classical ML estimators as a component family (`estimator.*`: scikit-learn, optional xgboost and lightgbm), with
  validation (`E-EST-*`), code generation, a fit trainer with stop and cross-validation, evaluation and a torch-free
  server (d09 §9.x). Branch `feat/model-studio-estimators`.
- [ ] Estimator follow-ups (ISS-0395 to ISS-0399): imputer and encoder transforms, interruptible xgboost and lightgbm
  fits, a project export and code sync for estimator graphs, CalibratedClassifierCV for SVC before scikit-learn 1.11.
- [x] MGIR schema and validator with shape inference for the first component set (MLP, CNN, RNN, attention, norms,
  activations; losses still to come as objective graphs). Branch `feat/model-studio`.
- [x] Canvas page on `@xyflow/react` with a palette, an inspector and shape badges on edges. Branch `feat/model-studio`.
- [x] PyTorch code generation from MGIR and a meta-device dry-run. Branch `feat/model-studio`.
- [x] "Train this graph": a "Custom graph (Model Studio)" option in the training stage, a "Train" button that opens the
  builder pre-filled, and a supervised trainer for tabular and image-folder data (d13 status). Branch `feat/train-graph`.
- [x] A `model_graph` artifact kind, so the graph can come from an upstream step through `ArtifactSelect` (d10 §14
  item 2): a Model Graph stage pins a validated revision. Branch `feat/model-graph-artifact`.
- [x] Evaluation, optimization and deployment of trained graph models (ISS-0037). Branch `feat/graph-model-stages`.
- [x] Live loss chart for training runs from the per-epoch history the trainer already reports (d13 §10). Branch
  `feat/live-loss-charts`.
- [x] Subgraphs: create from selection, expand, edit in their own view, validation and codegen of definition instances
  (d09 §4, d10 §7). Branch `feat/model-studio-subgraphs`.
- [x] Subgraphs: collapse/expand in place on the parent canvas; edit definition parameters in the UI. Branch
  `feat/subgraph-collapse`.
- [x] Model Studio: flow and point-cloud component packs, incremental validation (`NodeCache`, `cache_key` on validate) and the
  plugin system (`core/features/plugins`, `/plugins` routes). PR #214.
- [ ] Plugins: registries for connector, stage and metric kinds; route the Plugins page and show status and errors
  (ISS-0460).
- [x] ELK auto-layout in a Web Worker (d10 §2.3). Branch `feat/model-studio-subgraphs`.
- [x] Zustand store with Immer patches for undo (d10 §2.2). Branch `feat/studio-store`.
- [x] Losses as objective graphs (five loss components, an `objective` submodel used by graph training). Branch
  `feat/model-studio-subgraphs`.
- [x] Component packs for SSM, diffusion, VAE, GNN (d09 §9); metrics as graph outputs. Branch `feat/component-packs`.
- [x] GAN training recipe (two optimisers, alternating generator and discriminator steps) for graph training.
  Branch `feat/gan-recipe`.
- [x] Validation passes P4 (backend capability) and P5 (device and precision) (d09 §11): run target selects in the
  Problems panel. Branch `feat/validation-p4-p5`.
- [x] Standalone project export (model, training script, requirements) (d12 §9): "Export" in Model Studio. Branch
  `feat/project-export`.

## Plugins: what could move out of the core, and new ones (ideas, 2026-12-28, not scheduled)

The planned ones (`modelwright-rl`, `modelwright-robotics`, `modelwright-sciml`) are under the starter library below.

- [x] Remove packages nothing imports: celery, faiss-cpu, plotly and sentence-transformers (ISS-0634).
- Core and plugins ([D27](docs/design/d27-core-and-plugins.md)), after M01-M04, in this order:
  - [x] Step 1: the plugin kinds of D27 §5 and the viewers of §6, each with a test plugin; plugin API 2.0. One pull
    request each:
    - [x] Plugin API 2.0 (1.x plugins still load), `modality` and `training_program`. Branch `feat/plugin-api-2`.
    - [x] `optimization` and `evaluator`, and `made_by_plugin.json` naming the plugin that made a model. Branch
      `feat/plugin-optimizations-evaluators`.
    - [x] `content` (pipeline and graph templates, samples, guided projects). Branch `feat/plugin-content`.
    - [x] `stage` (config model, run, resolver inputs and outputs, catalog entry, palette group). Branch
      `feat/plugin-stages`.
    - [x] `environment` (for `modelwright-rl` and `modelwright-robotics`): spec, registry, options, rollout. Branch
      `feat/plugin-environments`.
    - [x] `execution_backend` and `storage_backend`. Branch `feat/plugin-backends`.
    - [x] Registries for `connector` and `metric` (ISS-0460). Branch `feat/plugin-connectors-metrics`.
    - [x] The viewers of §6: picture grid, looping clips, sound players, charts, table, 3D points, episode replay.
      Branch `feat/plugin-viewers`.
  - [x] Install first-party plugins from the Plugins screen (ISS-0643). Branch `feat/plugin-install`.
  - [x] Step 2: a pilot move: ONNX export is `plugins/modelwright-onnx`, with the "install this plugin" state for a
    missing plugin (`core/platform/first_party.py`, `provides`). Branch `feat/plugin-onnx`.
  - [x] Step 3, `graph`: `plugins/modelwright-graph`. Branch `feat/plugin-graph`.
  - [x] Step 3, `3d`: `plugins/modelwright-3d`. Branch `feat/plugin-3d`.
  - [x] Step 3, `timeseries`: `plugins/modelwright-timeseries`. Branch `feat/plugin-timeseries`.
  - [x] Step 3, `audio`: `plugins/modelwright-audio`. Branch `feat/plugin-audio`.
  - [x] Step 3, `video`: `plugins/modelwright-video`. Branch `feat/plugin-video`.
  - [x] Step 3, `vision`: `plugins/modelwright-vision`. Branch `feat/plugin-vision`.
  - [x] Step 3, `generative`: `plugins/modelwright-generative`, which `audio` and `video` require. Branch `feat/plugin-generative`.
  - [x] Step 3, `llm`: `plugins/modelwright-llm`, the last domain. Branch `feat/plugin-llm`.
  - [x] Step 3, `scrapers`: `plugins/modelwright-scrapers`. Branch `feat/plugin-scrapers`.
  - [x] Step 3, `hubs`: `plugins/modelwright-hubs`. Branch `feat/plugin-hubs`.
  - [x] Step 3, `labeling`: `plugins/modelwright-labeling`. Branch `feat/plugin-labeling`.
  - [x] Step 3, `datagen`: `plugins/modelwright-datagen`, the last of data. Branch `feat/plugin-datagen`.
  - [x] Step 3, `cloud`: `plugins/modelwright-cloud`, the first of compute. Branch `feat/plugin-cloud`.
  - [x] Step 3, `distributed`: `plugins/modelwright-distributed` (Ray, Kubernetes pods). Branch `feat/plugin-distributed`.
  - [x] Step 3, `mlflow`: `plugins/modelwright-mlflow` (kind `tracker`). Branch `feat/plugin-mlflow`.
  - [x] Step 3, `serving-pro`: `plugins/modelwright-serving-pro` (vLLM, kind `serving_runtime`). Branch `feat/plugin-serving-pro`.
  - [x] Step 3, `boosting`: `plugins/modelwright-boosting` (XGBoost, LightGBM), the last of compute. Branch `feat/plugin-boosting`.
  - [x] Step 3, `federated`: `plugins/modelwright-federated`, the first of the team features. Branch `feat/plugin-federated`.
  - [x] Step 3, `classroom`: `plugins/modelwright-classroom`. Branch `feat/plugin-classroom`.
  - [x] Step 3, `assistant`: `plugins/modelwright-assistant`. Branch `feat/plugin-assistant`.
  - [x] Step 3, `automations`: `plugins/modelwright-automations`; comments, rollouts and alerts stay in the core (D27 §4.4). Branch `feat/plugin-automations`.
  - [x] One install for most people: the extra `common` in place of a meta-package (D27 §7). Branch `feat/common-plugins`.
- Move out of the core:
  - [x] ONNX export and its runtime (onnx, onnxruntime, onnxscript): one optimization type among several.
  - [x] MLflow tracking (`mlflow`): the run store already keeps runs.
  - [x] The managed clouds (SageMaker, Vertex AI, Azure ML, Hugging Face).
  - [x] GPU rental (RunPod, Lambda).
  - [x] The site scrapers (Wikipedia, arXiv, Gutenberg, Open Library, images), which each need upkeep.
  - [x] The assistant (`assistant`) and generators (`datagen`) that call an outside language model service, so sending data out is installed on purpose.
  - [x] The optional extra `boosting` (`plugins/modelwright-boosting`), so it shows in the UI. Kaggle and OpenML are done (`hubs`), diffusers (`datagen`) and Kubernetes (`distributed`); DeepSpeed stays an environment.
- New plugins:
  - [ ] `modelwright-explain`: SHAP, integrated gradients, counterfactuals and attention maps for the models we train.
  - [ ] `modelwright-timeseries`: seasonal models, forecasting foundation models and backtests over rolling windows.
  - [ ] `modelwright-tabular`: AutoML over boosted trees and CatBoost, and feature selection.
  - [ ] `modelwright-privacy`: differentially private training, anonymisation and membership-inference checks.
  - [ ] `modelwright-llmops`: prompt versions, evaluation suites, judges, tracing and red-teaming.
  - [ ] `modelwright-vector`: retrieval and RAG with a vector store.
  - [x] `modelwright-serving-pro`: fast serving of large language models (vLLM). To do: rollouts, managed clouds.
  - [ ] `modelwright-audio-pro`: speech models such as Whisper, speaker identification and diarisation.
  - [ ] `modelwright-bio`: proteins, molecules and sequence data.
  - [ ] `modelwright-geo`: satellite pictures, map tiles and map labels.

## Frontend
- [x] UI redesign phase 1: macOS-style app shell (sidebar sections Data / Build / Train / Ship, project button, 52 px
  toolbar, light and dark theme tokens, dashboard tabs addressable by URL). Branch `feat/macos-app-shell`. Built vs
  proposed boards are on the "Modelwright UI redesign" canvas.
- [x] UI redesign phase 2a: shared UI components (`components/ui`: StatusDot, ToolbarActions, StatTile, Panel, one status
  tone map), a project Overview page as the project home, the old dashboard header / stats cards / tab strip removed,
  Artifacts name overflow fixed. Branch `feat/ui-shared-components`.
- [x] UI redesign phase 2b (Runs): step timeline on the run detail; steps report `started_at` / `ended_at`. Branch
  `feat/runs-step-timeline`. (Training curves per step were already there: `TrainingCharts`.)
- [x] UI redesign phase 2c: Datasets as a list with a preview of the selected dataset (files, first records), upload in
  the toolbar and by drop; Settings as a preferences window (section list, actions in the toolbar, `?section=`). Shared
  `formatBytes`, `FileDetails` and `SourceListRow`. Branch `feat/ui-datasets-settings-projects`.
- [x] UI redesign phase 2d: Projects home with "Start a project" templates from `GET /projects/templates` and a Recent
  table. Same branch.
- [x] Settings catalog (ISS-0060): Settings shows the configuration that takes effect, from `GET /settings/catalog`;
  no settings data in the frontend. Branch `feat/settings-catalog`.
- [x] Editable runtime settings: make chosen settings (pipeline workers, upload limit, scraper rate limits) editable
  from the Settings screen, validated and applied by the backend, added to the catalog as each is wired.
  `PATCH /settings/runtime` (admin, audited) for `PIPELINE_WORKERS`, `MAX_UPLOAD_MB` and the new
  `SCRAPER_MAX_REQUESTS_PER_SECOND`; saved in `var/config/runtime_settings.json`. Branch `feat/editable-runtime-settings`.
- [x] API contracts for every proposed screen, written before the screens (d21): planned endpoints with models and
  examples in `api/planned/`, answering 501 until implemented. Branch `feat/api-contracts`.
- [x] Implement the planned endpoints screen by screen (d21); each implementation removes its `planned(...)` call. Verified 2026-12-23: no `planned(...)` route is left (no route answers 501), and every frontend API call has a route (`tests/api/test_frontend_calls_have_routes.py`, ISS-0566). Branch `fix/frontend-dead-cancel`.
- [x] UI redesign phase 3a: Pipeline Canvas as a workspace (stage palette · canvas · inspector; Run, import, export,
  save and clear in the toolbar; canvas follows dark mode; the broken custom zoom buttons, minimap and floating Run
  button removed). Branch `feat/canvas-workspace-layout`.
- [x] UI redesign phase 3b: Model Studio document actions (New, Open, Export, Save, Train) in the toolbar. Branch
  `feat/studio-toolbar`.
- [x] UI redesign phase 4: screens that need new backend features (training recipe, checkpoints, sweeps, evaluation
  report, lineage, compute, batch inference, export). Verified 2026-12-23: all eight screens exist (`pages/Recipes`,
  `Runs/Checkpoints`, `Sweeps`, `Evaluation`, `Runs/Lineage`, `Compute`, `BatchInference`, `Models/Export`) on
  implemented routes. Branch `fix/frontend-dead-cancel`.
- [x] Code-split the bundle (ISS-0010). Branch `chore/frontend-hygiene`.
- [x] Fix the lint errors that predate the current work (ISS-0009). Branch `chore/frontend-hygiene`.

## Modality and task generalization (docs/architecture/modality-generalization.md)
- [x] Step 1: extract the neutral runtime and serving into `core/engines/ml` (`lm` and `model_studio` no longer import each other).
- [x] `core/engines/ml`, `core/finetuning`, `core/preprocessing`, `core/tokenization`, `core/optimization` removed (configs moved beside their code): text files now in `core/engines/ml/modalities/text`, `optimize.py` in `core/engines/ml/optimization`, aliases dropped.
- [x] `ml/optimization` and `ml/modalities/text/evaluate` no longer import each other: optimization asks the Modality registry (`swap_conv1d` and the latency probe moved to `modalities/text/models.py`).
- [x] Step 2: `Modality`, `Task` and `Backend` registries with text only (`ml/registry.py`, `ml/modalities/__init__.py`, `ml/tasks`, `ml/backends.py`).
- [x] Step 3a: tabular and image readers, `DataSpec`, `DataError` and the split moved from `model_studio/trainer.py` to `ml/modalities/{data,tabular,image}`; both modalities registered, `load_dataset` dispatches through the registry.
- [x] Step 3b: classification, regression, forecasting and GAN are registered tasks (`ml/tasks`, metric code in `ml/tasks/metrics.py`); the graph backend registers itself from `model_studio/__init__.py`; `model_studio/optimize.py` shares `dir_size` with the neutral optimizer.
- [x] Step 4b: `learning_task` field in the training config and catalog (options from the task registry, checked against the modality); the new `featurize` stage (config, job, handler, resolver, catalog, palette, frontend map).
- [x] Step 5 (first modality): time series = windows (`ml/modalities/timeseries/windows.py`) read by the tabular reader and trained by a graph as regression; task `forecasting`.
- [x] Audio modality: WAV class folders featurized into log-mel spectrogram images (`ml/modalities/audio`), read by the image reader and trained by a graph as classification.
- [x] Video modality: `ml/modalities/video` samples evenly spaced frames per clip (PyAV) into an image folder that image graphs train on (frame-level classification; a clip's prediction is the majority or mean over its frames); `frames_per_clip` and `frame_size` in the featurize stage.
- [x] Video: a clip-level train/validation split (the featurize stage writes `video.json`; the image reader groups frames by clip; training and evaluation hold out whole clips) and clip-level prediction on the server (`/predict` `clips`: the mean of the frames' class probabilities). Branch `feat/video-clip-split`.
- [x] Video: a temporal model. Components Conv3d, BatchNorm3d, MaxPool3d and AdaptiveAvgPool3d (time and space sizes as separate integers); template `small_3d_cnn`; a [B, C, T, H, W] graph input reads featurized frames as clips (`image/data.load_clips`, spec kind `video_clips`); evaluation and `/predict` `clips` take whole clips. Branch `feat/video-temporal`.
- [x] Image and audio featurizers for the `featurize` stage (image: resize, grayscale and seeded augmented copies in `ml/modalities/image/featurize.py`, pixel ops shared with the data-pipeline steps in `image/transforms.py`; audio: log-mel spectrogram images in `ml/modalities/audio/modality.py`).
- [x] Raw-audio codec for `/predict`: the featurize stage writes `audio.json`, the model's spec carries it, and the graph server turns base64 WAV clips into the same spectrograms (`audio_mel.py` in the image). Branch `feat/audio-predict`.
- [x] The "Keyword spotting" pipeline template: featurize (audio) → graph → train → evaluate → serve. Branch `feat/keyword-spotting-template`.
- [ ] Audio follow-up: formats other than WAV.
- [x] LSTM/TCN components in the Model Studio library (TCN block `pack.temporal.TCNBlock`; LSTM/GRU/RNN were already there), and forecasting metrics (MASE, sMAPE in `ml/tasks/metrics.py`, reported by graph evaluation for window models). Branch `feat/forecasting`.
- [x] Multi-step forecast horizons: featurize `horizon_steps` writes `target__h1..hN`; the tabular reader and graph trainer take several target columns as multi-output regression. Branch `feat/forecasting`.
- [x] A forecasting starter template (window -> TCN -> head) in `model_studio/templates.py` (`tcn_forecaster`, sized from the featurized windows by `instantiate.py`); the new-model wizard lists "forecasting" for time series, and the "Time-series forecaster" pipeline template (featurize -> graph -> train -> evaluate) and the "Time series" project start are enabled. Branch `feat/forecasting-template`.
- [x] Model Studio's `evaluate` and `optimize` moved to `ml/evaluation/graph_model.py` and `ml/optimization/graph_model.py` (engines layer, no Model Studio imports; no behaviour change). Branch `feat/custom-components-in-graphs`.
- [x] `core/engines/ml/inference/batch.py` uses `read_table` and `IMAGE_SUFFIXES` from `ml/modalities/{tabular,image}/data.py` (`read_table` now also reads TSV and upper-case suffixes).

## Architecture (docs/architecture/migration-map.md)
- [x] Import contracts in CI (`backend/.importlinter`), shared SQL foundation in `core/platform/database`, WebSocket manager in the engine.
- [x] `.importlinter` has no ignored imports (stage handlers in `core/features/stages`, configs moved down).
- [x] Step A complete: no package cycles in `core/`, 10 import contracts, no ignored imports.
- [x] Step B: `core/` grouped into layer folders (`platform`, `tenancy`, `engines`, `pipeline`, `features`); contracts 1 to 5 name whole layers; `step_resources` moved to `pipeline`.
- [x] A README for every core package and layer folder (hand-written purpose + generated facts, `scripts/module_readmes.py`, checked in CI) and `.github/CODEOWNERS` by team.

## Compute nodes and workers (D23)

- [x] Phase 0: close the project data isolation holes (ISS-0416): platform files refused, every path input screened, project output folders, a step-time project check for every route (#224, f607bd7).
- [x] Project check for the other readers of literal paths (data pipeline sources, evaluation reports, labeling suggestions, Model Studio checkpoints) and project folders for deployment build contexts (ISS-0416). Branch `fix/project-check-remaining-readers`.
- [x] Phase 1: worker flags (`--gpus`, `--machine-id`, `--pools`), node agent with the process launcher, node and compute unit models (ISS-0417; #227).
- [x] Phase 2: plan API and Workers editor, Add compute dialog, step requirements and pool routing, auto resolver, reachability check, editable `ORCHESTRATION_BACKEND` (ISS-0417; #230).
- [x] Phase 3: fair share between projects, default quotas, reservations, two-project concurrency test (ISS-0417; #232).
- [x] Phase 4: Docker runtime and engine environments (ISS-0417; #233).
- [x] Phase 5a, 5b: gang scheduling and multi-node DDP and FSDP placed by the platform (ISS-0417; #234).
- [x] Phase 5c: DeepSpeed ZeRO-1/2 for the vision-language trainer (ISS-0534). [ ] The text and graph trainers, ZeRO-3 and DeepSpeed checkpoints.
- [x] Phase 6: the PySpark preprocessing engine, local and on a configured cluster (ISS-0417; #236).
- [x] Phase 7: the kubernetes launcher and the Lambda and RunPod cloud targets (ISS-0417, ISS-0453; branch `feat/compute-kubernetes-launcher`).
- [ ] Prove the Lambda and RunPod targets with real accounts, and the kubernetes runtime on a GPU cluster (ISS-0453).
- [x] Worker package: the wheel is published with each release and installed on ssh machines (ISS-0415, #333). [ ] A worker-only extra.
- [x] `modelwright-worker/`: the `mw-worker` command and its wheel in each release (branch `feat/worker-package`). [ ] Register Machine and ssh provisioning still install the backend wheel and start the runner; switch them to `mw-worker init` and `start`.
- [x] Server and worker architecture document and the documentation site (`docs/architecture/server-and-workers.md`, `mkdocs.yml`, `.github/workflows/docs.yml`; branch `docs/server-worker-architecture`). [ ] Material for MkDocs reaches its end of life on 2027-05-05: move the site to Zensical, its successor, which reads `mkdocs.yml`.
- [x] Documentation of the complete system: fourteen pages with one figure each, and a menu for the site (`docs/system/`, `mkdocs.yml`; branch `docs/complete-system`).


## Vision-language models from scraped images (gap check 2026-12-21)

Scraping text and training a small LLM works today (text scrapers, tokenizer, scratch `language_modeling`, DDP or
FSDP). Scraping images and training a VLM does not: every scraper collects text, no image-text modality or dataset
format exists, and the only training backend is `hf-transformers` for text. Large runs depend on D23 (GPU units,
multi-node, PySpark).

- [x] Design document for image-text data and VLM training (`docs/design/d24-vision-language-models.md`): phases 1 to 6 below follow its §7, one PR each.
- [x] Image-caption datasets from the Hugging Face Hub: `caption_column` on the Hub import writes an `image_text`
  dataset (D24 phase 1, ISS-0519).
- [x] Image scraper (`ImageScraper` in `core/engines/data_collection/sources.py`, through `PoliteHttpClient`, ISS-0523):
  Wikimedia Commons or listed pages, captions from figcaption or alt text, robots.txt and licence handling, size and
  type limits, content and perceptual deduplication, a fail-closed safety filter, a test with a fake HTTP client.
  Verified live on 2026-12-22 against Commons and the real `nsfw` classifier (ISS-0526, ISS-0527).
- [x] Image-text modality and dataset format (`core/engines/ml/modalities/image_text/`): reader, featurize stage and
  explorer preview and its siblings video-text, audio-text and image-annotation (D24 phase 2, ISS-0520).
- [x] Multimodal examples (D24 phase 7, ISS-0528): a `multimodal` dataset of typed parts (image, audio, text) and a
  target, with a featurizer reusing the paired modalities' cleaners, an explorer view, VLM training on rows of one image
  plus text (per-row prompt) and per-prompt evaluation. Not yet: training on audio parts (needs an audio-capable model),
  video parts, batch inference with a per-row prompt.
- [x] VLM task `image_captioning` and the `hf-vlm` backend: LoRA fine-tune of a pretrained VLM through the Training stage
  (`core/engines/ml/modalities/image_text/trainer.py`; D24 phase 3, ISS-0521). Caption metrics (BLEU, CIDEr) come with
  the evaluation in phase 4.
- [x] The VLM trainer on a real pretrained model on a GPU (2026-12-22, ISS-0521): `HuggingFaceTB/SmolVLM-256M-Instruct`, LoRA r=8 plus projector (9.5M of 259M parameters), bf16 on one RTX A6000, 240 synthetic shape-and-colour images, 120 steps in 276 s: validation loss 0.0001 and 6 of 6 sample captions exact. CI runs a tiny model on the CPU. A real photo dataset is still untried. Several GPUs: see the next item.
- [x] Serving and evaluation (ISS-0522): `/caption` model server route, BLEU-4/CIDEr evaluation, batch inference over images and a Try-it panel with image and prompt. The Docker image was built and a real SmolVLM model captioned and scored through it on 2026-12-22 (ISS-0525).
- [x] Several GPUs for one VLM run (ISS-0524): DDP over the GPUs of one node, proved on two RTX A6000 (GPUs 1 and 2) with the same SmolVLM run: same quality, no speedup at this size. Needs `NCCL_P2P_DISABLE=1` on this host.
- [x] Store a model on the Hugging Face Hub (Release) and use `hf://` models in Evaluation, Batch inference, Optimization and Deployment (ISS-0537). [x] Pushing a dataset (Publish dataset stage). [ ] A live run against huggingface.co.
- [x] FSDP, DeepSpeed and multi-node for a VLM (ISS-0533, ISS-0534). [x] PySpark cleaning of caption text (ISS-0545) and FSDP/DeepSpeed checkpoints and resume (ISS-0533, ISS-0544). [ ] A multi-machine GPU run and ZeRO-3.
- [ ] Small LLM at larger scale: multi-node training, DeepSpeed and PySpark corpus cleaning (D23 phases 5 and 6).

## Data generation (D25, ISS-0535)
- [x] Design document `docs/design/d25-data-generation.md`.
- [x] Phase 1: Data generators resource and screen (`/data-generators`: list, create, edit, preview, generate), `generator` source step in data pipelines, procedural generators (tabular, time series, image, text templates), verifiers `validity`, `dedup`, `balance`, provenance (`variant` and an optional mark column), train-only default (`feat/data-generators`).
- [x] Phase 1 UI leftovers: the dataset header and list say "generated by <generator>" with a link back and the synthetic share, an unsaved-changes guard in the generator editor, and Generators in the command palette (it was already in the "Go to" pages). (`feat/data-generator-ui-leftovers`)
- [x] A synthetic filter in the dataset explorer: the build records synthetic rows in `.synthetic.json`, and the Samples tab filters rows and images by Original / Synthetic (ISS-0563).
- [x] Phase 2: LLM text generation (OpenAI-compatible, Anthropic), cost cap and estimate, response cache, text verifiers, decontamination (`feat/data-generation-llm`).
- [x] Phase 2: few-shot examples sampled from a project dataset and a paraphrase task (rewrites of a dataset's texts) of `text.llm`. (`feat/data-generation-text-leftovers`)
- [ ] Phase 2 leftovers: platform-model backend (a stored or deployed Modelwright model).
- [x] Language verifier for generated text: `language`, kind `data_verifier` of the `modelwright-web-text` plugin.
- [x] Phase 3: fidelity verifier, TSTR utility evaluation, spot-check grid and exclusion list (`feat/data-generation-reports`).
- [x] Phase 3 text fidelity: verifier `text_fidelity` (TF-IDF nearest real text, held-out real texts as the yardstick, length and vocabulary, copies dropped). (`feat/data-generation-text-leftovers`)
- [ ] Phase 3 leftovers: fidelity for text with embeddings instead of TF-IDF, utility for image and text-only datasets beyond TF-IDF.
- [x] Phase 3 UI leftovers: utility of two runs side by side in the Runs tab, an excluded-rows count with "Clear" in the editor.
- [x] Phase 4a: tables learned from a real table: Gaussian copula and TVAE (`feat/data-generation-heavy`).
- [x] Phase 4b: images from prompts (`image.diffusion`, SD-Turbo by default, the `diffusion` extra).
- [x] Phase 4b: captions from a vision-language model: the `caption_images` data-pipeline step (SmolVLM-256M by default) and the `image_text` output format.
- [x] CTGAN for the fitted-table generator, written on PyTorch and scikit-learn (the `ctgan` package is BUSL-1.1).
- [x] TTS: kind `audio.speech` with SpeechT5 and audio datasets (D25 §8.17).
- [ ] Phase 4b leftovers: diffusion on a GPU compute unit (D23) and from a local model folder; an ASR round-trip check for speech.

## Starter library and generative model templates (gap check 2026-12-27)

What the platform has on `main` against a proposed library of 39 generative templates and separate training strategies.

| Area | On `main` (2026-12-27) | Missing |
|---|---|---|
| Text | GPT, Llama-style, MoE, Mamba, encoder-decoder | Titans/test-time training, RWKV/xLSTM, diffusion LM, speculative decoding |
| Image | GAN, VAE, diffusion and flow-matching training | Latent diffusion, MeanFlow/consistency, VQ tokenizer models, text conditioning |
| Video | Classification only | All 8 generation templates |
| Audio | Keyword classification; synthetic speech data | All 8 templates, including speech recognition |
| Multimodal | Image captioning, image + question | All 4 generation templates |
| Fine-tuning | Full, LoRA, QLoRA, prefix and prompt tuning, step-by-step unfreezing | QLoRA for preference training and vision-language models |
| RL and preferences | DPO, IPO, SimPO, ORPO, KTO, reward model, PPO, GRPO, Dr. GRPO, GSPO, RLOO; RLAIF data steps | Preference tuning of image and video models |
| Distillation | Logits, features and self, for graphs that classify or predict numbers | Language models, sequence-level, multi-teacher |
| Efficiency | Gradient checkpointing (language models), mixed precision, accumulation, EMA, DDP, FSDP, Muon | Tensor/pipeline parallelism |
| Generation metrics | Perplexity, BLEU, CIDEr | FID, CLIP score, FVD, FAD |

Roadmap, in order. Every template says what hardware it needs (CPU, small GPU, large GPU).

1. Current plan:
   - [x] Looped Transformer, latent attention + MoE, differential Transformer, Mamba hybrid and DiT templates. Branch
     `feat/starter-library`.
   - [x] Preference and reinforcement learning on the fine-tuning stage: DPO and its variants, reward model, PPO, GRPO;
     RLAIF as a data-pipeline step in which a model judges pairs of answers.
   - [x] Starter library: a sample project for each type of data (text, text pairs, preferences, image, image-text,
     video, video-text, graph, audio, series, table) with generated data, a model and a pipeline; a data pipeline for
     the types its steps read (text, table, image).
   - [ ] Data-pipeline sources for clips, captioned media, audio folders and graphs, so those samples get one too.
2. - [x] Distillation (logits, features, self-distillation) for graphs that classify or predict numbers.
   - [ ] Distillation of language models, encoder-decoders and image generators (their training programs have no teacher).
   - [x] The Muon optimizer, for every trainer with an optimizer choice.
   - [x] Lighter fine-tuning of language models: QLoRA, prefix and prompt tuning, step-by-step unfreezing, gradient
     checkpointing.
   - [ ] QLoRA on a GPU (tested on the CPU so far), and for preference training and vision-language models.
3. - [ ] Elastic looped DiT (ELT, arXiv 2604.09168) and MeanFlow (with representation autoencoders: arXiv 2511.13019);
     looped language-model training recipes (arXiv 2610.00673, 2610.23036).
   - [ ] Text-conditioned pictures: a VQ or VAE tokenizer, then latent diffusion on its codes with a caption as input.
4. - [x] Graph networks: the `records` program reads graphs (JSONL records or a folder of graph files), with GAT, GIN and a
     graph Transformer, and answers per node or per graph.
   - [ ] FID, precision/recall and CLIP score for generated images. Link prediction; numbers on links; large graphs (the
     layers use a full N x N matrix).
5. - [x] A tiny video DiT with flow matching (`video_dit`).
   - [ ] FVD for generated clips; a neural audio codec with an autoregressive Transformer (FAD).
6. - [ ] Later: Titans and test-time training, RWKV and xLSTM, a diffusion language model, speculative decoding. Tensor,
     pipeline and expert parallelism wait for hardware to test them on.

The 20 generation templates of the proposal (requested 2026-12-27), after the guided projects, distillation and Muon. Each is
a small model with generated data that runs on a CPU, or says that it needs a GPU. Grouped by the code they share:

- [x] V02 video diffusion Transformer: the template `video_dit` and the guided project "Deep-sea film".
- [x] V01 video latent diffusion: the templates `video_vae` and `latent_video_dit`, and the pipeline `video_generation`.
- [x] V08 looped video generator: the template `looped_video_dit` (`pack.diffusion.LoopedDiT@1`).
- [x] V06 video enhancement: the template `video_enhancer`, the pipeline `video_enhancement` and the sample "Sharp jellyfish".
- [x] V07 conditional video editing: the template `video_editor`, the pipeline `video_editing` and the sample "Jellyfish edits".
- [x] V03 autoregressive video: the templates `video_tokenizer` and `video_token_writer`, and the pipeline `autoregressive_video`.
- [x] V04 masked video generation: the template and pipeline `masked_video_generator` / `masked_video_generation`.
- [x] V05 video world model: the template and pipeline `video_world_model`, on generated clips of a rover and its actions.
- [x] A03 audio diffusion / flow matching: the template `audio_dit` and the pipeline `audio_generation`.
- [x] A08 sound effects from a text: the template and pipeline `sound_effects`.
- [x] A05 text to music: the template `music_writer` and the pipeline `text_to_music`.
- [x] A01 neural codec with an autoregressive Transformer: the templates `neural_codec` and `sound_token_writer`, and the
  pipeline `autoregressive_sound`.
- [x] A02 text to speech: the template `speech_writer` and the pipeline `text_to_speech`.
- [x] A07 speech to speech: the template `speech_translator` and the pipeline `speech_to_speech`.
- [ ] Early stopping and the best weights for the training programs (generators, language models): the setting is only read
  for supervised graphs today, so a small dataset is learnt by heart when the epochs are too many.
- [x] A04 symbolic music: the template `score_writer` and the pipeline `symbolic_music`.
  - [ ] Play the tunes it writes (notes to sound), and read MIDI files.
- [x] A06 speech recognition: the templates `speech_recognizer` (encoder-decoder) and `speech_ctc`, each with a pipeline.
- [x] M01 unified autoregressive: the templates `picture_tokenizer` and `unified_writer`, and the pipeline
  `unified_autoregressive`.
- [x] M02 unified diffusion: the template `unified_flow` (MMDiT-style joint attention) and the pipeline
  `unified_diffusion`.
- [x] M03 joint audio and video: the template `joint_av_writer` and the pipeline `joint_audio_video`, with two tokenizers.
- [x] M04 multimodal masked generator: the template `multimodal_filler` and the pipeline `multimodal_masked`.
  - [ ] Serve the multimodal token models (a caption, a picture or a clip with its sound from the server), and use a
    key/value cache when they write.

### Three plugins after M01-M04, in this order: `modelwright-rl`, `modelwright-robotics`, `modelwright-sciml`

Today reinforcement learning exists for language models only (PPO, GRPO and others in the Fine-tuning stage). There is
nothing for robots or scientific machine learning.

**0. Core, which all three need**

- [x] Plugins can register training programs and environments (new plugin kinds; plugin API 2.0).
- [x] A dataset type for episodes (observation, action, reward, done): the kinds `episodes` and `demonstrations` of the
  Datasets screen, with a replay (`core/engines/datasets/episode_sets.py`). Branch `feat/episodes-dataset`.
- [x] An evaluation report for policies (average return, success rate and episode length per condition), listed on the
  Evaluation screen and compared with the policy before it in the same environment. Branch `feat/policy-reports`.

**1. `modelwright-rl`**

- [x] Environments: Gymnasium, and small built-in ones (a gridworld, the rover world) with settings that vary them.
  Branch `feat/rl-environments` (`plugins/modelwright-rl`).
- [x] Data generation: run a random, scripted or trained policy and save its episodes as a dataset (the "Record
  episodes" stage). Branches `feat/rl-environments` and `feat/rl-sac-offline`.
- [x] Algorithms: DQN, PPO and SAC, then offline ones on saved episodes (behaviour cloning, CQL or IQL). Policies are
  Model Studio graphs. DQN, PPO and SAC ("Train policy"), behaviour cloning and CQL for discrete actions ("Learn from
  episodes"). Branches `feat/rl-policies`, `feat/rl-sac-offline` and `feat/rl-cql`.
- [x] Evaluation of one policy across environments and seeds, with variations it never trained on, and replay videos:
  the "Evaluate policy" stage (unseen seeds, a list of variations, a replay of an episode). Branch `feat/rl-policies`.
- [x] Pipelines, ready samples and a guided project. Three pipelines with samples in the gallery's "Agents" group
  (Rover driver, Grid escape, Copy the expert; branch `feat/rl-sac-offline`) and the guided project Rover rescue
  (branch `feat/rl-guided-project`).

**2. `modelwright-robotics`** (robot learning in general, on the environments, episodes and evaluation of `modelwright-rl`)

- [x] Demonstrations as data: several cameras, joint states, actions and an instruction; import of the LeRobot format.
  The block pusher arm (two cameras, instructions), "Record demonstrations" and "Import LeRobot dataset" (formats 2.0,
  2.1, 3.0). Branch `feat/robotics-demonstrations` (`plugins/modelwright-robotics`).
- [x] Imitation learning: behaviour cloning, action chunking (ACT), Diffusion Policy and a flow-matching policy.
  "Learn from demonstrations" (our own networks, `networks.py`; ACT without its CVAE). Branch
  `feat/robotics-imitation`.
- [x] Vision-language-action (VLA): a small model of our own (method "Small VLA" of Learn from demonstrations).
  Branch `feat/robotics-vla`.
- [x] Fine-tuning of open VLAs: SmolVLA, in our own code with the published weights ("Fine-tune SmolVLA", for a GPU).
  Branch `feat/robotics-smolvla`.
- [x] World models: predict and plan. "Learn world model" (a small recurrent model of our own that imagines states,
  rewards and pictures, and plans with the cross-entropy method). It is not built on the video world model (V05): that
  one writes picture tokens one by one, far too slow to try hundreds of futures at every step. Branch
  `feat/robotics-world-model`.
- [x] Evaluation in simulation: success rate per task, with new object positions, lighting and instructions.
  "Evaluate robot policy" (conditions seen, positions, lighting, phrasings). Branch `feat/robotics-imitation`.
- [x] Pipelines, ready samples (first: a simulated arm that pushes a block) and a guided project. The "Robots"
  gallery group (Push the block, Action chunks, Diffusion Policy, Vision language action) and the guided project
  "Robot apprentice". Branch `feat/robotics-content`.
- Not planned: control of real robots, which needs safety work of its own.

**3. `modelwright-sciml`**

- [x] A training program whose loss uses derivatives of the model's output, and a safe way to type in an equation:
  `physics_informed` (`pinn.py`; any Model Studio graph) and `expressions.py`. Branch `feat/sciml-plugin`, as the rest.
- [x] Physics-informed networks: solve an equation, or find its unknown coefficients from data ("Solve an equation").
- [x] Neural operators: FNO and DeepONet ("Learn a simulator").
- [x] Learned dynamics: neural ODEs, Hamiltonian networks and SINDy ("Learn the laws of motion").
- [x] Data from small built-in solvers: heat, waves, Burgers and pendulums ("Simulate physics").
- [x] Evaluation: error against the solver, how well the equation holds, long-run stability and speed-up ("Evaluate
  physics model", and the evaluator the Evaluation step uses).
- [x] Pipelines, ready samples (first: heat flow in a plate) and a guided project. The "Physics" gallery group and
  "Mystery metal".
- [ ] Later: systems of several unknowns in typed equations, shapes other than boxes, and learning from measured data
  that was not simulated here.

Guided projects after "Hidden planets" and "Safe wells", one PR each, with attention and Transformer blocks written by us
instead of torch's. They include engine work the roadmap needs:

- [x] Diffusion and flow matching: the guided project "Galaxy painter". Training saves the generated pictures and the run page shows them.
- [x] Decoder-only, encoder-decoder and mixture-of-experts Transformers: our own attention instead of the layers that wrapped
  `nn.MultiheadAttention` and `nn.Transformer*`.
- [x] The guided project "Ship's log" uses them: an encoder-decoder turns logbook entries into weather records.
- [x] Image captioning: the guided project "Street eyes". The seq2seq program reads pictures, or several sources, as well
  as text.
- [x] Video classification: the guided project "Storm watch", with a small video Transformer template.
- [x] Graph neural network: the guided project "Lights out" (roadmap item 4).
- [x] Video generation: the guided project "Deep-sea film", with a small video diffusion Transformer (template V02).
- [x] Live video question answering: the guided project "Forest camera". The seq2seq program reads clips and answers; the
  deployed model takes the last frames of a camera with a question.
- [x] Icons for Model Studio components and templates, pipeline stages and templates, and data-pipeline steps, named by the
  backend catalogs.
