# Pipelines and runs

A pipeline is a graph of steps. When you press **Run**, the server checks the graph, starts each step once its inputs
exist, and records everything the step did.

## In short

- **Steps find their inputs themselves.** An empty input means "the nearest earlier step that made this kind of thing".
- **Everything is checked before anything runs:** the graph, the settings and whether each needed input can exist.
- **A run can be paused, resumed or stopped,** as a whole, per step, and per scraper during data collection.
- **A failed run can continue.** A retry reuses the finished steps whose files are still there.
- **Every output keeps its origin,** so you can ask what a model was made from and what a changed dataset affects.

```mermaid
flowchart LR
  MG["Model Graph<br/>the drawn network"] -->|"model_graph"| T["Training"]
  D["Dataset<br/>house prices"] -->|"data"| T
  T -->|"model"| E["Evaluation"]
  T -->|"data"| E
  E -->|"criteria_passed"| G{"Run only if<br/>passed"}
  G -->|"yes"| R["Release<br/>registers a version"]
  G -->|"no"| S["Skipped"]
```

## The stages

These 14 stages are in every install. `GET /api/v1/pipelines/stages` serves their forms, and plugins add more: with all
of them installed the list has 29.

| Stage | Takes | Gives | What it does |
|---|---|---|---|
| Data collection | A topic and sources | Raw data | Runs several scrapers side by side |
| Preprocessing | Raw data | Clean data | Cleans text and removes duplicates |
| Tokenization | Clean data | A tokenizer | Trains a BPE, WordPiece or unigram tokenizer |
| Featurize | Raw data | Clean data | Turns tables, images and other data into what a trainer reads |
| Data Pipeline | A saved data pipeline | Clean data | Builds a new dataset version |
| Model Graph | A graph from Model Studio | The graph | Hands one revision of a drawn model to Training |
| Training | Data, and a tokenizer or graph | A model | Trains from scratch or from pretrained weights |
| Fine-tuning | A model and data | A fine-tuned model | Full, LoRA, prompt or prefix tuning |
| Evaluation | A model and data | A report | Measures quality and checks pass criteria |
| Optimization | A model | A smaller model | Int8 quantization, pruning or half precision |
| Deployment | A model | An endpoint | Starts model servers |
| Batch Inference | A model and data | Predictions | Writes one prediction per row |
| Release | A model | The same model | Registers it as a numbered version |
| Publish dataset | Data | Nothing | Uploads a dataset |

## How a step gets its inputs

An input field holds one of three things (`core/pipeline/engine/artifact_resolver.py`):

| The field holds | The step receives |
|---|---|
| Nothing | The output of the nearest earlier step that makes the right kind: data, tokenizer, model, graph |
| `@stage:<step>:<output>` | That output of that step |
| A path or a model name | Exactly that. A path must lie in the platform's runtime folder or a folder the operator allowed |

A plain chain therefore needs no wiring, and a graph with two trainings can still say which model it means.

## Conditions

A step can carry **Run only if**, such as `train.target_met` or `evaluate.metrics.accuracy >= 0.9`. When the condition is
false, the step and everything that needs it are skipped and the run still succeeds.

An Evaluation step with pass criteria fails the run when they are not met. To register only good models without failing
the run, turn **Fail on criteria** off and give the Release step the condition `evaluate.criteria_passed`.

## Repeating steps

A **repeat** runs a group of steps in rounds until a condition holds, such as `evaluate.metrics.accuracy >= 0.95`, for
at most a set number of rounds. To the rest of the pipeline the group is one step: what follows waits for the whole of
it. On a saved pipeline, **Repeat…** in the canvas toolbar chooses the steps and the condition; its steps
are marked `↻` on the canvas, and show their latest round while a run goes. The pipeline keeps it beside its steps:

```json
"repeats": [{
  "id": "improve", "name": "Improve", "steps": ["train", "evaluate"],
  "until": "evaluate.metrics.accuracy >= 0.95", "max_rounds": 5,
  "best": {"value": "evaluate.metrics.accuracy", "mode": "max", "patience": 2},
  "carry": [{"source": "train", "kind": "model", "target": "train"}],
  "fail_when_unmet": false
}]
```

The first round is the steps themselves; each later one appears in the run as new steps, such as `Train (round 2)`, with
its own results, logs and files. `carry` takes an output of one round into the next (`field` names the setting when a
step takes several of that kind). The steps after the group read the last round, or the best one when `best` is set. A
pause or stop of the repeat applies to all its rounds. Retrying a run starts the repeat again from round 1. The Python
SDK has `Pipeline.add_repeat`.

To have people label between rounds, put a **Wait for labels** step in the group. It holds the run until a labeling
task has every item labeled, or a set number more than the last version saved from it, writes that dataset version and
hands it to the next step. It takes no worker, worker slot, memory or quota while it waits. Pause and stop work on it;
a server restart ends the run, and the labels stay.

## The life of a run

1. **Check.** The graph must be valid and each needed input must come from an earlier step or a setting.
2. **Record.** The run gets a number in its project, and the database keeps the submitted graph, the code version and the
   environment.
3. **Start steps.** The engine starts every step whose inputs are ready, as memory and the project's quota allow.
4. **Report.** Progress, metrics and log lines reach the screen while the step works.
5. **Finish.** Each step's outputs are hashed and linked to its inputs, and you get a notification.

Steps run inside the API process by default, or on workers. What happens on other machines is described in
[Servers and workers](../architecture/server-and-workers.md).

### When a step fails

| Cause | What the platform does |
|---|---|
| An ordinary error | Tries again, up to three times by default, waiting longer each time. Data jobs, releases and dataset uploads are not repeated by themselves |
| Out of memory, or a CUDA error | Stops at once, because a second try would fail the same way |
| You stopped it | Does not try again |
| Its worker died | On shared workers, another worker takes the step over |
| The API process stopped | The run is marked interrupted. Start it again with **Retry** |
| All tries failed | The step fails and steps that need it do not run. The run page shows the error, the last log lines and the last metrics |

**Retry** on a failed run starts a new run that reuses finished steps. A training step can also resume from one of its
checkpoints, and a run can be repeated with its recorded seeds.

### Pause and stop

A running step looks for these signals at safe points, for example between training batches. A paused step waits there and
keeps its memory. A stop is final. Work that has no safe point, such as fitting a support-vector machine, ends first.

## Lineage

Before a step runs, its input files are hashed. The database then links every output to the inputs and the step that made
it. From that the platform answers four questions:

- What was this dataset, model or deployment made from?
- What would change if I changed this dataset?
- Is this model out of date, because something it came from is newer?
- Would that change break the step, for example by removing a column it reads?

## Where the code is

| Part | Code |
|---|---|
| Stage forms and options | `core/pipeline/engine/stage_catalog.py` |
| What each stage does | `core/features/stages/`, one module per stage |
| Running the graph | `core/pipeline/engine/orchestrator.py`, `executor.py`, `scheduler.py` |
| Inputs, conditions, retries | `artifact_resolver.py`, `gates.py`, `repeat.py`, `retry_handler.py`, `rerun.py` in the same folder |
| Pause and stop | `core/pipeline/engine/control.py` |
| Design | [D15](../design/d15-scheduling-and-recovery.md), [D22](../design/d22-versioning-and-connections.md) |

## Limits

- A step on a worker that reports no progress for 6 hours is stopped (`SHARED_MEMORY_STALL_TIMEOUT_SECONDS`). A step
  running in the API process has no such limit.
