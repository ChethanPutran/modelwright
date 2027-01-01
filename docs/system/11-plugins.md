# Plugins

The core does the common work and stays small. Plugins add data types, models, training methods, screens and services, and
28 of them ship with the platform.

## In short

- **A plain install has no plugins.** The start script and Compose add a common set, and an administrator adds others on the
  Plugins screen.
- **Only the plugins that ship with the platform can be installed from the screen,** because plugin code runs inside the API
  process.
- **A broken plugin does not stop the platform.** It is switched off and shown with its error.
- **The platform tells you what is missing.** Use something a plugin provides, and the message names the plugin.

```mermaid
flowchart TB
  subgraph plugin["A plugin package"]
    M["plugin.json<br/>name, kinds, version"]
    C["register(context)<br/>its code"]
  end
  M -->|"read first, without running code"| REG["Plugin registry"]
  REG -->|"when enabled"| C
  C -->|"adds to"| R["Registries of the core<br/>components, stages, data types,<br/>scrapers, targets"]
  R --> UI["Forms, palettes and<br/>galleries in the web app"]
```

## The plugins

### Kinds of data and models

| Plugin | Adds |
|---|---|
| Audio | Speech recognition and speech, sound effects, music |
| Video | Models that recognise, make, edit and continue clips |
| Vision | Vision-language models, captioning, labelled boxes |
| Generative models | Diffusion, flow matching, autoencoders, GANs and token models for pictures |
| Graph networks | Data of nodes and links, such as power grids or molecules |
| Point clouds | 3D shapes stored as points |
| Time series | Windows over measured values, and a forecaster |
| Boosting | XGBoost and LightGBM |
| Language-model tuning | Learning from preferences and rewards, and QLoRA |

### Fields of work

| Plugin | Adds |
|---|---|
| Reinforcement learning | Environments, recorded episodes, policies and their evaluation |
| Robot learning | A simulated arm, demonstrations, imitation learning and a small vision-language-action model |
| Scientific machine learning | Physics simulations, physics-informed networks and learned simulators |
| Federated learning | One model over several simulated sites that share only their updates |
| Classroom | Assignments, student progress and submissions |

### Data

| Plugin | Adds |
|---|---|
| Site scrapers | Wikipedia, arXiv, Project Gutenberg, Open Library, captioned images |
| Dataset hubs | Kaggle and OpenML |
| Labeling | The labeling tool |
| Data generation | Generators that use a model |
| Web text | Steps for web archives: extract text, detect language, tokenize |
| Polars, Apache Spark | Other engines for data steps. Spark needs Java 17 |

### Running, serving and connecting

| Plugin | Adds | Needs |
|---|---|---|
| Distributed | Steps on a Ray cluster, workers as Kubernetes pods | The cluster |
| Clouds | Managed endpoints, and rented GPU machines from Lambda Cloud and RunPod | An account there |
| Fast serving | vLLM with the OpenAI API | An NVIDIA GPU |
| ONNX | Export and serving of ONNX files | |
| MLflow | A copy of each finished run in MLflow | |
| Automations | Rules that start work | |
| Assistant | A chat that explains failures and drafts steps | A Claude key or your own model server |

## What the plugins change

| Counted in the running application | No plugins | All 28 |
|---|---|---|
| Pipeline stages | 14 | 29 |
| Model Studio components | 94 | 115 |
| Model Studio starter graphs | 19 | 54 |
| Data-pipeline steps | 29 | 35 |
| Pipeline templates | 7 | 51 |
| Sample projects | 4 | 47 |

## Installing one

| Where the platform runs | How |
|---|---|
| Any running server | **Plugins**, then **Install**. The workers that share the server's folder load it with their next step |
| From the source folder | `cd backend && uv sync --inexact --extra cpu --extra plugin-onnx` |
| The common set | `uv sync --extra cpu --extra common` |
| Docker | Name them in `PLUGINS` when building. Compose has a default list |

Set `PLUGINS_INSTALL=false` to turn off installing from the screen.

## Writing one

A plugin is a Python package with a manifest, `plugin.json`, and a function `register(context)`. The manifest says what it
adds and which version of the plugin interface it was written for. The context has one method for each of the 27 kinds of
thing a plugin can add:

| Area | Kinds |
|---|---|
| Data | connector, scraper, generator, data verifier, data step, data framework, processing engine, modality |
| Models and training | component, pipeline component, training program, training backend, fine-tuning, environment, optimization |
| Judging | metric, evaluator |
| Running and serving | stage, execution backend, storage backend, compute provider, compute runtime, deployment target, serving runtime, tracker |
| Screens and examples | feature, content |

If `register` fails, everything the plugin added so far is taken back. To write one, copy a plugin close to your idea:
`plugins/modelwright-polars` is a small one, and `plugins/modelwright-onnx` shows how to move a part of the core out.

!!! warning "A plugin has the server's rights"
    Plugin code can read what the API process can read, including settings and files. Install only code you trust.

## Where the code is

| Part | Code |
|---|---|
| Loading and the manifest | `core/features/plugins/registry.py`, `manifest.py` |
| What a plugin can add | `core/features/plugins/context.py` |
| The list of 28 | `core/platform/first_party.py` |
| The plugins | `plugins/`, each with a README |
| Design | [D27](../design/d27-core-and-plugins.md), [user guide](../USER_GUIDE.md#plugins) |
