# D27: What the core contains and what plugins contain

Purpose: decide which parts of Modelwright stay in the core package and which become plugins, which plugin kinds the
core must offer for that, and in what order the parts move, before any code moves.

Status: design (2026-12-28), agreed with the user the same day. Nothing has moved yet. The work starts after the
multimodal templates M01 to M04 (`TODO.md`, starter library); the plugins `modelwright-rl`, `modelwright-robotics` and
`modelwright-sciml` are built as plugins from the start. Open questions are in §9; the defaults below apply until they
are answered.

It builds on [D18](d18-api-and-plugins.md) §6 (the plugin system, its manifest and permissions),
[D07](d07-module-architecture.md) and `core/README.md` (the layers `platform < tenancy < engines < pipeline <
features`), and docs/architecture/modality-generalization.md (the registries of data types, tasks and backends).

---

## 1. The rule

**The core runs the whole loop (data, training, evaluation, deployment) for tables, text and pictures on one machine,
and holds the extension points. A domain, a vendor, a heavy dependency or a feature only teams need is a plugin.**

A domain plugin brings everything of its area: data types, Model Studio components, training programs, templates,
pipelines, samples and guided projects. Installing it adds a whole area to every screen; nothing in the core names it.

A part belongs in the core when most users need it on their first day, or when other parts are built on it.

## 2. What exists

| Piece | State |
|---|---|
| Plugin system | `core/features/plugins`: manifest (`plugin.json` or an entry point in the group `modelwright.plugins`), plugin API 1.0, permissions an admin approves, failure isolation, the Plugins screen |
| Kinds with a registry | `component`, `deployment_target`, `data_framework`, `data_step`, `processing_engine`, `data_verifier` (before 2.0); every D27 §5 kind since plugin API 2.0 |
| First-party plugins | `plugins/modelwright-polars`, `modelwright-spark`, `modelwright-web-text`, installed with the backend's `plugin-<name>` extras and the image's `PLUGINS` build argument |
| Registries in the core | data types (`ml/modalities`), tasks (`ml/tasks`), training backends (`ml/backends.py`), training programs (`ml/training/programs.py`, `PROGRAMS`), processing engines, cloud targets, compute providers |
| Optional extras (`boosting` and `kubernetes` are plugins since) | `boosting`, `kubernetes`, `deepspeed`, `cloud-storage`, `diffusers`, `hubs`: installable, but invisible in the UI when missing |

The registries are the reason the move is possible: most areas already register themselves by name. What is missing is
a way for a plugin to fill them.

## 3. `modelwright-core`

| Area | Contents |
|---|---|
| Platform | Settings, database and migrations, run store, local artifact storage, logging |
| Projects and access | Projects, users, API tokens, single sign-on, roles, audit log, secrets |
| Pipeline engine | Orchestrator, scheduler, pause and stop, input wiring, stage catalog, local workers |
| Data | Uploads, dataset versions, data pipelines on pandas, Hugging Face Hub import |
| Model Studio | Graph format (MGIR), validator, code generation, the basic components (layers, convolutions, attention and Transformer blocks, normalisation, activations, losses) |
| Training | The training loop, checkpoints, sweeps, recipes; the supervised, records, language-model and encoder-decoder programs; fine-tuning with full weights and LoRA |
| Data types | Tables, text, pictures |
| Evaluation | Metrics, reports, comparisons |
| Optimization | int8 quantization, pruning, bf16 |
| Deployment | The local Docker model server, batch inference, basic monitoring |
| Extension points | The plugin system with the kinds of §5, the API, the SDK, the Plugins screen |
| Starters | A few samples and guided projects on tables, text and pictures |
| Interface | Shell, Builder, Model Studio, Runs, Datasets, Models, Deployments, Settings, Plugins, and the viewers of §6 |

## 4. Plugins

Names drop the `modelwright-` prefix here.

### 4.1 Domains

| Plugin | Contents (today in) |
|---|---|
| `generative` | Diffusion, flow matching, VAE, GAN, tokenizers and token generators, generation in a latent space, the components they need (DiT blocks, timestep embedding, VAE parts, finite scalar quantizer, normalizing flows), starter graphs, four pipelines with samples, and a guided project (done: `plugins/modelwright-generative`). The core keeps the loop that runs training programs, the names of the programs the training form has settings for, and loading trained generators |
| `vision` | Labelled boxes, captioning graphs, fine-tuning of vision-language models, and a guided project (done: `plugins/modelwright-vision`). Pictures with captions as a data type stay in the core, because the generative templates and the Spark, audio and video plugins read them; so do evaluating and serving a trained vision-language model |
| `video` | Video, video with text, the templates V01 to V08, clip classifiers, questions about clips, and three guided projects (done: `plugins/modelwright-video`). Reading clips (`modalities/video/frames.py`) stays in the core, which serves trained models. The sizes and parts it shares with other generators are in `generative` (`templates_shared.py`) |
| `audio` | Sound, recordings with text, the templates A01 to A08, speech recognition, and clips written with their sound (done: `plugins/modelwright-audio`). Reading and writing sound (`modalities/audio/{mel,sound,files}.py`) and the CTC loss stay in the core, which serves trained models |
| `graph` | Graph networks (done: `plugins/modelwright-graph`) |
| `3d` | Point clouds (done: `plugins/modelwright-3d`) |
| `timeseries` | Forecasting (done: `plugins/modelwright-timeseries`); backtests are still to build |
| `llm` | DPO, PPO, GRPO and the other preference and reward methods, QLoRA, AI judges and the data steps that make answer pairs, three pipelines with samples (done: `plugins/modelwright-llm`). The settings of the methods stay in the core, because saved pipelines hold them; so do SFT and the other strategies. Distillation of language models is still to build (today's distillation is for Model Studio graphs and stays in the core) |
| `rl`, `robotics`, `sciml` | New, as planned in `TODO.md` |

The generative plugin is what `video` and `audio` build on: both require it (§9).

### 4.2 Data

| Plugin | Contents |
|---|---|
| `polars`, `spark`, `web-text` | Already plugins |
| `scrapers` | Wikipedia, arXiv, Gutenberg, Open Library and the image scraper (done: `plugins/modelwright-scrapers`). The polite HTTP client, the collector, the web crawler, the Hugging Face Hub source and the settings of the step stay in the core |
| `datagen` | The generators that use a model: CTGAN and other learned tables, language-model texts, diffusion images, speech (done: `plugins/modelwright-datagen`). The generator framework, the rule-based kinds, the verifiers and the screen stay in the core: data pipelines and other plugins use them |
| `labeling` | The labeling tool (done: `plugins/modelwright-labeling`). The routes, the tables and their store stay in the core, so tasks are kept without the plugin and a dataset a task reads is not deleted |
| `hubs` | Kaggle and OpenML (done: `plugins/modelwright-hubs`). The Hugging Face Hub, torchvision and connected storage stay in the core |

### 4.3 Compute and deployment

| Plugin | Contents |
|---|---|
| `cloud` | The managed endpoints (SageMaker, Vertex AI, Azure ML, Hugging Face) and GPU rental (RunPod, Lambda) (done: `plugins/modelwright-cloud`). The interfaces, the settings, SSH machines and the records of deployments and machines stay in the core, so what a provider still bills for stays listed. The S3, GCS and Azure artifact stores stay too: Compose and every multi-machine setup keep their artifacts in one |
| `distributed` | Steps on a Ray cluster and workers as Kubernetes pods (done: `plugins/modelwright-distributed`). The Redis workers, nodes, units and their process and Docker runtimes stay in the core: Compose and the Compute screen are built on them. DeepSpeed stays too: it is one strategy of the core's distributed training, runs in its own environment (the `deepspeed` extra) and the training form already names it |
| `onnx` | ONNX export and its runtime (onnx, onnxruntime, onnxscript) |
| `mlflow` | A copy of every finished run in MLflow (done: `plugins/modelwright-mlflow`). The core depended on MLflow without using it; the run history stays the record |
| `serving-pro` | vLLM for large language models (done: `plugins/modelwright-serving-pro`, D26 §6.5). TGI is not planned: vLLM covers the same models and API |
| `boosting` | XGBoost and LightGBM as Model Studio estimators (done: `plugins/modelwright-boosting`); it replaces the extra `boosting` |

### 4.4 Teams and other features

`federated` is done (`plugins/modelwright-federated`): the simulated sites and the job runner. The routes, the tables with
their store, and the settings with their limits stay in the core, so jobs are kept without the plugin.

`classroom` is done (`plugins/modelwright-classroom`), in the same way: the tables with their store stay in the core.

`assistant` is done (`plugins/modelwright-assistant`): the model clients, the system prompt and the tools. The routes, the
conversations, the settings and what it may read of the platform stay in the core. What it reads goes to an outside model
unless a local one is set, so it is installed on purpose: Compose does not install it by default.

`automations` is done (`plugins/modelwright-automations`): triggers, conditions, actions and templates. The tables, the loop
that calls the plugin once a minute and what automations need of the platform stay in the core.

The rest of what was planned as `teams` stays in the core. Comments, mentions and notifications are read by Home, Model
Studio, projects and bundles, and need no package. Monitoring and alerts belong to every deployment. A staged rollout
splits live traffic and rolls back by itself when a guardrail fails: a plugin that is switched off in the middle would leave the split
without its guard.

The new ideas are listed in `TODO.md` (`explain`, `privacy`, `llmops`, `vector`, `bio`, `geo`).

## 5. Plugin kinds the core must add

| Kind | What a plugin registers | Needed by |
|---|---|---|
| `modality` | A data type: reader, featurize step, form fields, icon | every domain plugin |
| `training_program` | An entry of `PROGRAMS` | generative, rl, sciml |
| `stage` | A pipeline stage: config model, handler, inputs and outputs for the artifact resolver, catalog entry | rl, robotics |
| `training_backend` | An entry of `BACKENDS`: a way to build and train models (plugin API 2.1) | vision |
| `finetuning` | A method or a strategy of the Fine-tuning step (plugin API 2.3) | llm |
| `scraper` | A source of the Data collection step (plugin API 2.4) | scrapers |
| `feature` | The work behind a screen whose routes, tables and contracts are in the core: its service and jobs (plugin API 2.5, `core/platform/features.py`) | labeling, team features |
| `generator` | A kind of data generator (plugin API 2.6) | datagen |
| `deployment_target`, `compute_provider` | A managed endpoint the Deployment step can use; a provider that rents GPU machines (plugin API 2.7) | cloud |
| `optimization` | An optimization type | onnx |
| `execution_backend` | A way to run steps (local and Redis workers are built in) | distributed |
| `compute_runtime` | How a node runs its workers (process and Docker are built in; plugin API 2.8) | distributed |
| `tracker` | A tool that finished runs are copied to (plugin API 2.9, `core/platform/trackers.py`) | mlflow |
| `serving_runtime` | A model server the Deployment step can use (the FastAPI ones are built in; plugin API 2.10, `ml/serving/runtimes.py`) | serving-pro |
| `storage_backend` | An artifact store (local and the S3, GCS and Azure ones are built in) | outside plugins |
| `environment` | An environment for policies | rl, robotics |
| `evaluator` | Metrics and a report for a kind of model | audio, rl, sciml |
| `content` | Samples, templates, pipelines and guided projects | all |
| `connector`, `metric` | A dataset hub; an evaluation metric (in the manifest before 2.0, registries since, ISS-0460) | hubs, explain |

Built so far (plugin API 2.12, whose `register_pipeline_component` and `register_value_type` under kind `pipeline_component` add the parts of an assembled run (D29: source, preprocessing, model, loss, metric, decode); 2.11 added the Evaluation step's judge model, `core/features/plugins/context.py`): `modality`, `training_program`, `training_backend`, `finetuning`, `scraper`, `feature`, `generator`, `deployment_target`, `compute_provider`, `compute_runtime`, `tracker`, `serving_runtime`, `optimization`,
`evaluator`, `content`, `stage`, `environment`, `execution_backend`, `storage_backend`, `connector`, `metric` and `pipeline_component`:
every kind a manifest can name has a registry. A kind from a newer platform still marks a plugin incompatible.

Every kind keeps the rule of the existing ones: ids are prefixed or checked for clashes, and a plugin that fails to
load is shown with its error and does not stop the server.

## 6. The interface

Forms already come from the backend (the stage catalog), so a plugin's stages and options need no frontend code.
Plugins do **not** ship JavaScript at first: code from a plugin running in the browser could read every page and act as
the user.

Displays come from a fixed set of **viewers** in the core, which a plugin chooses by name in what it returns: a grid of
pictures, looping clips, sound players, charts, a table, a 3D point view and an episode replay (frames with actions and
rewards). A new kind of display is added to the core when a plugin needs it.

Built (`core/pipeline/engine/viewers.py`, `pages/Runs/RunsView/RunViews.jsx`): a plugin stage's result may hold
`views`, each a `viewer` (`image_grid`, `clips`, `sounds`, `chart`, `table`, `points`, `episode`) with its data. The
stage handler checks them (pydantic models with size limits; every file a path relative to the step's output folder,
inside it, written, of a type the viewer shows) and the run snapshot keeps them. `GET /pipelines/executions/{id}/views`
lists them with file URLs, and `.../views/{node}/files/{path}` serves only the files a view names. The Runs screen
draws them below the run's pictures; a viewer this platform does not have shows a note instead.

## 7. Compatibility

- **Ids stay.** Stage ids, component ids (`core.*`, `pack.*`), program names and template ids do not change when their
  code moves, so saved pipelines, graphs and models open as before.
- **A missing plugin is named.** A pipeline, graph, model or sample that needs a plugin which is not installed says
  which one, on its page and in the API's error, instead of failing with an unknown id.
- **One install for most people.** The backend's extra `common` installs the common plugins (generative, vision, audio,
  video, graph, llm, scrapers, hubs, datagen, onnx), and `scripts/start_backend.sh` uses it; without it the core alone is
  installed. It is an extra and not a package `modelwright`: the platform is installed from this repository, that name is
  taken on PyPI, and it is the import name of the SDK. The Docker image keeps its `PLUGINS` build argument.
- **The plugin API version** goes to 2.0 with the new kinds. Plugins written for 1.0 keep loading.

## 8. Order

1. **The new plugin kinds** of §5 and the viewers of §6, in the core, each with a test plugin.
2. **A pilot move:** `onnx` (one optimization type, few imports) or `scrapers` (one registry). It shows what a move costs
   and fixes the process: code, tests, import contracts, module READMEs, the catalog's "install this plugin" state.
   **Done (2026-12-29):** `onnx`. The method keeps its id. The core keeps what reads an exported model
   (`graph_runtime.OnnxModule`, the server image), and `convert_graph_model` runs any conversion with the same
   checks and comparison. What a move takes: the plugin's folder; an entry in `FIRST_PARTY`
   (`core/platform/first_party.py`) whose `provides` names the moved ids, from which the form, the export screen and a
   run's error say which plugin to install; the packages moved from the backend's dependencies to a `plugin-<name>`
   extra, which CI, the audit and the image's `PLUGINS` list name; tests with and without the plugin.
   **`graph` is done (2026-12-29)** and settled what the other domains need: a first-party plugin may register the
   components its `provides` names under their old `pack.*` ids; `Modality.read_records` lets a data type read a folder
   for the `records` program, so the core no longer imports it; a project made from a plugin's template starts with the
   plugin's sample; and every process that reads a graph loads the plugins first (pipeline workers, and the processes of
   a run on several GPUs through `distributed.PROCESS_SETUP`). The drawings of guided projects stay in the core (§6).
3. **The domains**, from the most separate to the most entangled: graph, 3d, timeseries, audio, video, vision,
   generative, llm (all done, 2026-12-29). Then data, compute and team features.
4. **`rl`, `robotics` and `sciml`** are new and are built as plugins from the start, after step 1.

Each move is one pull request with its tests, and the platform works between any two of them.

## 9. Open questions

1. **Plugins that depend on plugins** (`video` on `generative`): through package dependencies only, or also declared in
   the manifest so the Plugins screen can explain it? Decided
   (2026-12-29): both. The package dependency installs it, by hand and from the Plugins screen. The manifest's `requires`
   (plugin API 2.2) lists plugin ids: those load first, a plugin without one of them is shown as failed with the reason,
   and a plugin that another one uses cannot be switched off before it.
   Where only one template needs the other plugin (Joint audio and video in `audio` trains the tokenizer of `video`),
   neither: the plugin loads without the other, and using that template names what to install (`provides`, kind
   `graph_template`).
2. **Repository layout:** the plugins stay in this repository's `plugins/` folder, tested by the same CI. Default: yes,
   until someone outside the project writes one.
3. **Where tests live:** with the plugin's code. The core's CI runs the tests of the plugins in the
   extra `common`. Default: yes.
4. **Releases:** one version for the core and the first-party plugins, or a version each. Default: one version while
   they live in one repository.
