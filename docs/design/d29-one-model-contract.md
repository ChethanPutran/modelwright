# D29: One pipeline and one set of interfaces for any model

Purpose: one pipeline (preprocess, data, model, train, evaluate, deploy) that is not written for any kind of model or
data. An LLM, a vision-language model and a graph model differ only in the components plugged into it. A new kind of
model or data is added as components, without changing the platform.

Status: agreed (2027-01-02). Steps 1 to 9 of §8 are built (`backend/tests/characterization/`, `ml/runtime/values.py`,
`ml/training/loop_parts.py`; Model Studio graphs, vision-language models, GANs and language models train on the generic loop; a run
can be assembled from components). Tracked as ISS-0729 and in `TODO.md`.

It builds on docs/architecture/modality-generalization.md (the registries of data types, tasks and backends) and
[D27](d27-core-and-plugins.md) §5 (the plugin kinds).

---

## 1. Where things stand

The pipeline stages are shared today. Inside them the code branches by kind of model.

| Piece | Today |
|---|---|
| Language models | `ml/modalities/text/trainer.py`, on the Hugging Face `Trainer` |
| Model Studio graphs | `model_studio/trainer.py`, its own loop |
| Training programs (records, sequence to sequence, CTC, plugins') | `ml/training/programs.py`, a generic loop |
| Vision-language models | the vision plugin's `trainer.py`, its own loop |
| GAN | its own loop, two optimizers |
| scikit-learn graphs | `model_studio/estimator_trainer.py`, fitted |
| Choosing a trainer | `if`/`elif` in `features/stages/training.py` |
| Distributed training | one module, `ml/training/parallel.py` |
| Evaluation | `if`/`elif` over model format; plugins add an `Evaluator` |
| Serving | five server templates |

Two things exist to build on. The generic loop over `TrainingProgram` already handles optimizer, schedule, mixed
precision, accumulation, weight averaging, pause and stop, resume and distributed runs. Model Studio already checks
shapes and number types between its components.

## 2. What the platform promises

> Any problem where a model learns from examples or from feedback, provided someone has written the parts for it. Add
> one component and it works with everything whose types match, without a new trainer.

It does **not** promise that any combination works, or works well:

- A combination whose types do not match is refused before the run, with the reason.
- One that matches can still learn nothing (too little data, a poor loss). Only evaluation shows that.
- One that matches can still run out of memory, and not every training scheme runs under DDP, FSDP or DeepSpeed.
- Search, planning and retrieval often have nothing to train, and are outside this design.

## 3. One pipeline

```
preprocess ─▶ data ─▶ model ─▶ train ─▶ evaluate ─▶ deploy
```

| Stage | LLM | VLM | Graph (node labels) |
|---|---|---|---|
| Preprocess | tokenize, shift targets | resize, tokenize | normalize, build links |
| Data gives | `text` | `image`, `text` | node `array`, `links`, class `ids` |
| Model takes, gives | `ids`, word scores | `array` and `ids`, word scores | `array` and `links`, class scores |
| Train | cross-entropy | cross-entropy, LoRA | cross-entropy |
| Evaluate | perplexity | BLEU, CIDEr | accuracy |
| Deploy | `text` to `text` | `image` to `text` | `array` and `links` to class names |

**No stage asks what kind of model it has.** One cross-entropy component, taking scores, target `ids` and an optional
`mask`, serves all three columns.

## 4. Value types

Components connect through typed values. A type describes the information, not the model.

| Type | What it is | Meaning it records |
|---|---|---|
| `ids` | whole numbers, in a sequence or list | what they refer to: a vocabulary (which tokenizer) or class names |
| `array` | numbers with named axes | the axis names, and how it was normalized |
| `links` | pairs saying which item connects to which | which items they connect |
| `mask` | which positions count | what it masks |

`text`, `image`, `audio`, `video` and `table` are raw types that exist before preprocessing. A plugin can register a new
type.

Rules:

1. **A type knows how to batch itself.** Sequences are padded, images stacked, graphs joined with their links
   renumbered. The trainer never needs to know which it has.
2. **Meaning is checked as well as shape.** Class `ids` cannot be used as words, and `ids` from one tokenizer cannot
   feed a model trained with another.
3. **Preprocessing is saved with the model.** Deployment runs the same steps on a request, then a decoding step turns
   the model's output into words, class names or numbers.

Built (`ml/runtime/values.py`): a `ValueType` records axes and sizes, what `ids` refer to, the vocabulary or class
names, normalization, what `links` connect and what a `mask` covers. `mismatch` and `check_connections` are the check:
a field the taker leaves empty accepts anything, one it states must be given the same. `batch` pads, stacks, or joins
linked items and renumbers the links (one set of linked items a batch). The plugin API gains the registration with the
component interfaces (step 8).

## 5. Components

Every component declares what it **takes** and what it **gives**, as named types. That declaration is all another
component knows about it.

| Component | Job |
|---|---|
| `Source` | produces examples, split into training and validation |
| `Preprocess` | turns values into other values; may learn a state (a vocabulary, a mean) that is saved |
| `Model` | takes values and gives values; is built, saved and loaded |
| `Scheme` | how the model learns: which weights change, what one update does |
| `Loss` | compares what the model gives with the target |
| `Metric` | scores the model on held-out examples |
| `Decode` | turns the model's output into an answer |

```python
class Component(Protocol):
    takes: Mapping[str, ValueType]
    gives: Mapping[str, ValueType]
    def state_dict(self) -> dict: ...            # empty by default; restored on resume and saved with the model
    def load_state_dict(self, state) -> None: ...

class Source(Component, Protocol):
    def batches(self, split, model) -> Iterator[Values]: ...

class Scheme(Component, Protocol):
    def prepare(self, model, ctx) -> nn.Module: ...              # e.g. wrap in LoRA
    def update(self, model, batch, loss, optimizer, ctx) -> Metrics: ...
```

- **A source may look at the model.** A dataset ignores it. A reinforcement learning environment uses it to act, and
  active learning uses it to choose what to label. This is cheap to allow now and hard to add after the trainers move.
  Those sources are built later; the `rl` plugin works as it does until then.
- **A scheme owns the update.** One step and one optimizer is the default. Distillation adds a teacher. A GAN
  alternates two updates. scikit-learn's scheme is "fit once", so it needs no trainer of its own.
- **Where a run happens** (one process, DDP, FSDP, DeepSpeed) is a run setting, not a component. A scheme says which
  of these it supports.

Built for the loop (`ml/training/loop_parts.py`): a `Source` (`batches(model)`), a `Scheme` (`prepare`, `loss`,
`update`, `optimizer`, `after_step`; the GAN's scheme overrides `update` to alternate its two optimizers), early stopping, a target metric and the best
weights. A program opts in with `data_source` or `learning_scheme` methods.

The graph trainer is a program on the loop (`GraphProgram` in `model_studio/trainer.py`), with distillation as its
scheme. `ml/training/conduct.py` lets a moved trainer keep its reports, checkpoint and result as they were. The
vision-language trainer counts one optimizer step as one epoch of the loop, so evaluation every few steps and step
checkpoint folders are its conduct, and its warm-up schedule is its scheme.

### Data is streamed

Today every trainer holds its training data in memory (ISS-0414) and prepares batches in the main process. A source
**must** work without that:

- **Bounded memory.** A source reads as it goes and never needs the whole dataset in memory or a full local copy.
  Memory depends on the batch size and buffers, not on the size of the data.
- **Shards.** Data is read in shards. Each process of a distributed run, and each loading worker, gets its own, with no
  example read twice in an epoch and every process given the same number of batches.
- **Shuffling** is by the order of the shards and a buffer of examples, both fixed by the data seed.
- **Background loading** in worker processes, with pinned memory on a GPU, so the GPU does not wait for data.
- **Resume** continues at the same place in the data: a source keeps its position in `state_dict`.
- **Preprocessing** that learns a state (a vocabulary, a mean) learns it in a pass over the stream, before training.
- **Validation split** is decided per example from the data seed, without reading everything first.

A source that cannot do this (scikit-learn's "fit once" needs all its data) says so, and the run is refused before it
starts when the data will not fit.

Built (step 12), for assembled runs (`ml/training/stream.py`): a source with `shards(path)` and `read(shard)` is
streamed. The shards are shuffled by the seed and the epoch, then the examples through a buffer (`shuffle_buffer`). The
validation examples are picked by a hash of the seed and the example's place. A thread reads and preprocesses ahead of
the model. A checkpoint of a run stopped inside an epoch records the batches learnt from, and the resume continues
there with the same result. Each process takes its own run of the
epoch's shard order, all the same number of examples, and opens only the shards that run lies in, however uneven they
are (a single shard is still read up to the run). There is one reader
thread per process, not several loading worker processes. Measured on a CPU with a synthetic source of 1 MiB examples: with the allocator's
default settings, memory during training stayed about 0.5 GiB and the peak was 0.9, 1.6 and 1.7 GiB for 2, 16 and 32 GiB
of data; with `MALLOC_MMAP_THRESHOLD_=131072` the peak was 0.7 GiB for 2 GiB and 1.06 GiB for both 16 and 32 GiB.

The language trainer keeps its order of examples and no longer holds the corpus: it reads the texts on each pass and
packs the token ids into a file that is mapped into memory (`modalities/text/token_blocks.py`). So, unlike the sources
above, it does keep a local copy: four bytes a token on disk while the run lasts. Measured on a CPU, loading a corpus
added about 61 MiB for both 100 MB and 400 MB of text. A streamed path (`s3://`, `hf://`) is no longer cut at 200,000
records for it.

This is built once, for every trainer. It changes the order of examples, so the characterization tests (§9) move a
trainer with its data still in memory and in the old order; streaming is switched on afterwards, as its own change.

The graph and GAN trainers keep their order too. Above 2 GiB of decoded pictures, clips or sounds they read each one
when a batch needs it (`ml/modalities/lazy.py`), with no local copy. A table over 2 GiB (`ml/modalities/tabular/large.py`)
is read in chunks into a float32 file that is mapped into memory, and its statistics and standardizing go a chunk at a
time, so this keeps a local copy of four bytes a value. The drift reference of such a table is built from 200,000 of its
rows. Targets stay in memory, and a JSON array, which cannot be read in parts, is still read whole. The vision-language
trainer holds the list of pairs and reads pictures per batch.

## 6. One of each

- **One check.** Before a run, every connection is checked by type, axes and meaning. Pipeline validation, the training
  stage and the UI's option lists use the same check.
- **One trainer.** It takes batches from the source, gives them to the scheme, and handles checkpoints, early stopping,
  progress, pause and stop. It grows out of today's generic loop.
- **One evaluator.** It runs the model on held-out examples and applies the chosen metrics. Validation during training
  uses the same code, so the two agree.
- **One server.** It reads the saved components and runs preprocess, model, decode. `/predict` answers every kind;
  `/generate`, `/fill-mask` and `/caption` keep their request bodies. What it runs lives in `ml/runtime/`, imports
  nothing from `backend`, and loads only what its model needs (a scikit-learn image has no PyTorch).

A `TrainingProgram` written today keeps working: it is a source, a model, a scheme and a metric in one class.

Built (step 8): the engines layer holds the registry and the check (`ml/components.py`), and `ml/training/assembled.py`
turns a choice of source, preprocessing, model, loss and metrics into a program of the loop. A component is a class with
`takes` and `gives` set on the instance, so they can name what was fitted; values are passed by name. The saved folder
has `model.safetensors` and `pipeline.json` (the components, their settings, what they learnt and the value types),
which the evaluator and the server will read (steps 9 and 10). The Training step's model family **Custom components**
chooses them; the other families are whole programs and are chosen as before. Not built: a component's own `Scheme`, and a source that looks at the model.

Built (step 9), for assembled runs: `ml/training/assembled.score` is the one place that turns examples into a loss and
metrics; training's validation and `ml/evaluation/assembled_model.py` both call it, so they agree. The evaluator reads
every example the source gives for the dataset. The language, graph and vision-language evaluations are still their own
code, picked by the format of the saved model.

Built (step 10), for assembled runs: `ml/runtime/pipeline_runtime.py` rebuilds preprocess, model and decode from the
saved folder and answers `/predict` with records. A record carries the source values that the model reads, followed back
through the preprocessing, so the target is not sent and preprocessing that only reads it is left out. `decode` is a
component kind; without one the answer is class probabilities, or the model's values as lists. The image gets the
runtime and the module of each component the server runs (`ml/serving/pipeline_context.py`). Those names are looked up
in the deploying process's registry, never imported from the model's folder, and a served module may import only
installed libraries and `ml/runtime/parts` and `values` (imports inside its `register` function do not count); `ComponentSpec.requirements` names the libraries the image
installs.

Built (one server): every model server is now one `server.py` and one app (`ml/runtime/serving_app.py`: `/health`,
`/info`, metrics). The routes of each saved format are a module of `ml/runtime/` (`served_text`, `served_graph`,
`served_estimator`, `served_vlm`, `served_pipeline`), copied into the image as `served.py`, so each image still holds only
what its model needs. The text templates that were Python in strings are now ordinary modules that lint, type check and
test like the rest. A plugin's serving runtime keeps its own server. The language, graph, estimator and vision-language
formats are not yet built from components: the server is one, but what it loads is still decided by the saved format.

Built (one evaluator): the built-in evaluations share one interface (`ml/evaluation/formats.py`): a format says which
saved folders it takes, evaluates them from one request and sums up the result, and the Evaluation step treats every
answer alike. The graph, vision-language and language formats keep their own measuring code behind it: their saved
folders do not name components, so they cannot yet be rebuilt from parts as assembled models are.
[D31](d31-models-from-components.md) has since described them by components, with one loader each; their measuring code
stays their own, by decision (D31 §5).

## 7. Definition of done

After the moves, a made-up file format and a new model are added **as a plugin only**, then trained, evaluated and
deployed. If any core file has to change, the design has failed.

Met (step 11): `backend/tests/plugins/rings/` is a single-file folder plugin with a made-up file of tree ring widths (a
different number for each tree), its preprocessing and a new network. `tests/plugins/test_plugin_proof.py` installs it,
runs the Training and Evaluation steps' handlers, builds the server's files and asks the server for predictions. Writing
it found one core fault, fixed with step 10 before that was merged: the serving check refused a single-file plugin
because its `register` function imports the platform. Writing it also showed that a model could not size
itself from the data (ISS-0733); a model component now has `size(types)` for that.

## 8. Order

Each step is one pull request, and the platform works after each one.

| Step | Move |
|---|---|
| 1 | Characterization tests for each trainer (§9) |
| 2 | Value types with meaning, and the check |
| 3 | The loop takes a source, a scheme and early stopping, target metric and best weights |
| 4 | Graph trainer onto the loop |
| 5 | Vision-language trainer (evaluation every N steps, step checkpoints, LoRA) |
| 6 | GAN |
| 7 | Language trainer, off the Hugging Face `Trainer` |
| 8 | Training stage builds the run from components |
| 9 | Evaluator |
| 10 | Server |
| 11 | The plugin of §7 |
| 12 | Streaming sources (§5), and check on a dataset larger than memory |

The repeat step (§11) is separate from this order.

## 9. Proving nothing changes, and nothing gets slower

Most current tests check that a run succeeds, not what it produced. Before a trainer moves, a test is written and
passes on the old code. On CPU, with a tiny model and a fixed seed, it records the losses and metrics, the files and
result keys, the saved weights, a stop and resume, and a resume from a checkpoint the old code wrote. The move is done
when that test and the existing ones pass unedited. Records are written with `MW_RECORD_GOLDEN=1`, only for a deliberate
change of behaviour.

Step 7 may not match exactly: the Hugging Face `Trainer` shuffles and schedules in its own way and has its own
checkpoint layout. Old checkpoints must still resume, or be refused with a reason. If the differences cannot be
removed, that is decided then, with the numbers.

Step 7, as built (`modalities/text/lm_program.py`): the recorded runs match, including a resume from a checkpoint the
`Trainer` wrote, so the language trainer was replaced. It uses accelerate's seeded data loader and transformers'
schedules, and keeps the `Trainer`'s checkpoint files. What differs: `training_args.bin` is no longer written; FSDP and
DeepSpeed checkpoints of the `Trainer` are refused with a reason; a loss that stops being a number fails the run instead
of being skipped; a run without `distributed` uses one GPU, where the `Trainer` split a batch over every GPU it found;
and a masked model's accumulated losses are averaged (ISS-0732). The first GPU comparison found the loop building a
key/value cache on every pass, which the `Trainer` turned off (ISS-0736, fixed).

**Speed rule.** A moved trainer is not noticeably slower and does not use more memory than the old one: within 5 % in
steps per second and peak memory, measured on a GPU with the same model, data and settings. The loop must not make the
GPU wait on every batch (today's reads the loss back each time, which is fixed before a trainer moves onto it), and a
component may replace a generic default with its own faster one, such as a model's generation that reuses the KV cache.

Measured 2027-01-02 on one RTX A6000, each moved trainer against the code before its move, same data and settings.
The graph, GAN and language trainers ran three times each; the vision-language trainer is the median of five later runs
of each, because its first runs varied by more than 60 % with other load on the machine. Negative is faster or smaller.

| Trainer | Time | Peak GPU memory | Peak host memory |
|---|---|---|---|
| Graph | -2 % | same | +1 % |
| GAN | -7 % | same | +6 % |
| Vision-language | -3 % | -2 % allocated, same reserved | same |
| Language, after ISS-0736 | within 1 % | same | same |

The one figure over the limit is the GAN's host memory: about 80 MB more, taken at the first training step and at saving.
It does not grow with the number of epochs.

## 10. Compatibility

- Saved model folders, run records, stage configs and API request bodies do not change.
- Existing checkpoints still resume.
- The plugin API gains the component interfaces; today's registrations keep working.

## 11. Later: a repeat step

**Built (engine and API), 2027-01-02** (`core/pipeline/engine/repeat.py`). A repeat is not a step of its own: the
pipeline document lists `repeats`, each naming the steps of one group, so the graph and every step in it stay as they
are. Later rounds are added to the run as ordinary steps, which gives them records, controls, quotas and worker
placement without a second way to run a step. Differences from the text below: a retry of a run starts the repeat again
from round 1 (pause and resume continue where they were). A round is held while people label by a **Wait for labels**
step (`core/features/stages/data_jobs.py`): it watches a labeling task until every item is labeled, or until more items
are labeled than the last version saved from it had, then writes the next dataset version for the steps after it. It
waits in the API process with no worker, worker slot, memory reservation or quota; a server restart ends the run, and
the labels stay. In the builder it is a toolbar dialog of a saved pipeline (`builder/RepeatDialog.jsx`), with the
form served by `GET /pipelines/stages`; the canvas marks the group's steps and does not draw a box round them.

A pipeline cannot loop: a circle between steps is rejected, and that stays. To run, have people label the mistakes,
retrain and try again, a **repeat** step holds a group of steps and runs the group in rounds. To the rest of the
pipeline it is one step, so the graph stays loop-free.

```
data ─▶ ┌ repeat until evaluate.metrics.accuracy >= 0.95, at most 5 rounds ──────────────┐ ─▶ deploy
        │  train ─▶ evaluate ─▶ predict on new data ─▶ label the mistakes ─▶ add to data │
        └────────────────────────────────────────────────────────────────────────────────┘
```

| Setting | Meaning |
|---|---|
| Steps | the group that runs each round, itself a loop-free graph |
| `until` | a condition written as `run_if` is (`<step>.<output> <op> <value>`), checked after each round |
| Maximum rounds | required, so a condition that is never met still ends |
| Carried over | which outputs of one round are inputs of the next, such as the model to keep training and the grown dataset; in the first round they come from outside the group |
| Stop when not improving | optional: end after N rounds without a better value |

- **Records.** Each round keeps its own step results, logs and files, so rounds can be compared and no round
  overwrites another.
- **Outcome.** The step gives the outputs of the last round, or of the best one when a value to compare is set. Running
  out of rounds without meeting `until` is reported as such; whether that fails the run is a setting.
- **Controls.** Pause, resume and stop apply to the whole step. A resumed run continues at the step of the round where
  it stopped.
- **Waiting for people.** A labelling step pauses the round until the labels are in. It must not hold a worker or
  memory while it waits.
- **Not in the first version:** a repeat inside a repeat, and one round per item of a list (sweeps already cover trying
  several settings).

It does not depend on the component interfaces and can be built at any time after this document is agreed. It differs
from a source that looks at the model (§5): that repeats inside one training step, this repeats whole steps.

## 12. Open for review

- Who swaps components: developers through code and plugins first, then choices in the UI once several trainers use
  the interfaces (proposed).
- Whether the language trainer is replaced (proposed, last) or stays as a second engine behind the interfaces.
- The names and number of the value types in §4.
- When to build the repeat step (proposed: after step 12).
