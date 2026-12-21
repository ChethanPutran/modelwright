# D22: Versioning, recipes over pipelines, and how the screens connect

Purpose: define what is versioned (pipeline structure, per-step configuration, artifacts), how a recipe configures a whole pipeline, how artifacts declare what they depend on so a change can be classified as breaking, compatible or irrelevant, and how the recipe, data pipeline, run, model, evaluation, deployment and monitoring screens hang off the Pipeline Canvas.

Status: built 2026-12-20 (ISS-0359); the "Build status" section lists what exists and where. The text below is the design as decided, and §4.3 and §8 mark what was built differently. It extends [D16](d16-storage-and-experiments.md) (storage, lineage) and [D21](d21-screen-api-contracts.md) (screen contracts), and reads [01-audit.md](01-audit.md) for what exists. Difficulty labels follow the [README](README.md).

---

## 1. The problem

Today the pieces are linked by convention, not by a model:

- A **pipeline** is saved per project with numbered revisions (`core/features/workspace`). Its steps hold their own settings, typed by hand on the canvas.
- A **recipe** (`core/features/training/recipes.py`) is a versioned set of *training* settings with a dataset and a model binding. It is not part of the pipeline: `RecipeController.run` builds a throw-away two-node pipeline (`train` and optionally `evaluate`) and runs that. The canvas cannot use a recipe, so the same training setup is configured twice.
- A **run** records input content hashes, the environment, and (for recipe runs) the recipe and revision. It does not record the pipeline revision or a per-step configuration hash.
- **Artifacts** (dataset versions, models, reports) carry lineage backwards: `lineage_edges` holds one input to output pair per completed step and `GET /pipelines/lineage` walks it up and down. Nothing says what an artifact *requires* of its inputs, so no change is ever classified: a new feature column and a new normalization look the same.
- A model is registered with lineage to its run, a stage and metrics from its newest evaluation. Deployment, monitoring and batch inference point at a model but not at the data contract it was trained on.

Consequences: a pipeline that is created once cannot be re-run with a changing configuration without editing it; two runs cannot be compared down to "which step changed"; nobody is told that a new dataset version breaks a deployed model, or that it only changes it.

## 2. Four kinds of thing

| Kind | What it is | Changes | Versioned as |
|---|---|---|---|
| **Structure** | The pipeline graph: which steps exist and how they are wired | Rarely | Pipeline revision (exists) |
| **Configuration** | The settings of every step | Constantly | Recipe revision (extended, §4) |
| **Run** | One execution: structure revision + configuration revision + input artifact versions | Never (immutable) | Run record (extended, §5) |
| **Artifact** | What a run produced: dataset version, tokenizer, model, evaluation report, optimized model, deployment | Never (immutable) | Artifact version with provenance and contract (§6) |

A change to *structure* makes a new pipeline revision. A change to *configuration* makes a new recipe revision. Neither changes an existing run or artifact. "Versioning at each step" does not mean a separate version object per step: each step's resolved configuration gets a hash (§5), and each artifact records the hash of the step that made it and the hashes of its inputs.

## 3. What is reused

| Existing | Used for |
|---|---|
| Pipeline definitions with revisions and conflict check (`core/features/workspace`) | Structure versions |
| `RecipeStore` with revisions and `add_run` | The base of the pipeline recipe |
| `ArtifactResolver` and `@stage:<id>:<name>` references | Wiring, unchanged |
| `lineage_edges` and `GET /pipelines/lineage` | The dependency graph (extended with a version on each end) |
| Run record (input hashes, environment, checks) | Extended with the revisions and step hashes |
| Dataset `produced_by`, registry lineage, `data_pipelines` build provenance | Provenance of artifacts |
| Sweeps (`core/features/sweeps`) | Already overlay trial parameters on a recipe: they keep working on top of the new merge (§4.3) |

## 4. A recipe configures a whole pipeline

### 4.1 Shape

A recipe is bound to a pipeline (by id and the revision it was written for) and holds settings per node:

```
recipe rc_…  (revision 7)
  pipeline: pl_… @ revision 3
  nodes:
    collect:    {…}          # a stage's settings, keys of that stage's catalog fields
    preprocess: {…}
    tokenize:   {…}
    train:      {…, stop_when: {metric: eval_perplexity, op: "<=", value: 20}, budget: {max_steps: 20000}}
    evaluate:   {…}
  bindings: {dataset: …, model_graph: …}   # as today
```

The pipeline says *what runs*, the recipe says *how*. The settings are validated against each stage's config model, which stays the single source of defaults and limits (`AGENTS.md`).

### 4.2 Binding a pipeline to a recipe

Any stage's settings, and the training stage first, can come from a recipe. The pipeline stores a **binding** `{recipe, revision}` where `revision` is a number or `latest`.

Decision: how a binding resolves.

| Option | For | Against |
|---|---|---|
| Always `latest` | Iterating is one click; the pipeline never changes | Two runs of one pipeline can differ without anyone touching it |
| Always pinned | Reproducible | Every recipe edit needs the pipeline updated |
| **`latest` while editing and for manual runs; pinned (snapshotted) for anything unattended** | Iteration stays easy; schedules, sweeps and automations are reproducible | Two modes to explain |

**Decided:** the third. A manual Run uses `latest`. Automations, sweeps and deployments pin the revision when they are created. Either way, **every run records the exact recipe revision it used** (§5), so `latest` is a convenience at start time, never lost history.

### 4.3 Resolution order (at run start, not at save)

For each step the job builder computes its configuration as, lowest to highest:

1. the stage config model's defaults;
2. the recipe's settings for that node (revision resolved now);
3. values set explicitly on the canvas node;
4. a sweep trial's parameters (when the run is a trial).

**As built (phase 2, training step):** the canvas step names a recipe with `recipe` and `recipe_revision` (`latest` or a number) in its own settings, and `RecipeController.resolve_stage` applies it in `PipelineController` before the run is built, so every launcher shares it. For the keys a recipe holds, the recipe replaces the step's values (a canvas value does not shadow it; a per-key override on the step is open, §10). Revisions are stored in full so one can be pinned. The resolved revision is written back into the stored document, so a re-run repeats it, and the run records `recipe_binding` with `requested` and the revision used. Any stage can take a recipe: the recipe's `stages` map holds an entry per stage type and, as `stage@node_id`, per step; the step's entry wins over the type's, and a sweep trial's `recipe_overrides` win over both.

**The Training step holds no hyperparameters (2026-12-21, ISS-0490):** the builder shows a Training step's input data,
its model and its recipe only; the catalog lists them as the stage's `stepFields`, and its hyperparameters
(`advancedFields`) stay in the catalog because the recipe form and its validation are built from them. Saving a
pipeline (`POST`/`PUT /pipelines/definitions`) moves the non-default hyperparameters of a Training step that names no
recipe into a new recipe of the project, named `<pipeline> · <step>`, and points the step at its latest revision
(`core/features/training/step_recipe.py`); values the recipe would refuse stay on the step. A run of a document that
was never saved still takes the step's own values.

Inputs wired from upstream steps (`dataset_path`, `tokenizer_path`, a model) are not settings: they win over any recipe binding of the same name, as the resolver does today. Resolution happens in one function used by the canvas run, recipe Run, sweeps and the API, so they cannot drift. A deleted recipe, a revision that no longer exists, or settings that no longer validate fail that step with a readable message naming the node and field (like `ArtifactResolutionError`).

### 4.4 A recipe whose pipeline changes

A recipe is written for a pipeline revision. When the pipeline gets a new revision the recipe is **checked**, not rewritten:

- a node that no longer exists: its settings are reported as orphaned;
- a new node: it runs on stage defaults and is reported as "no settings in the recipe";
- a node whose step type changed: reported as incompatible.

The recipe screen shows the report and offers "update to revision N" (keeps matching nodes, drops orphans, lists new ones). Nothing runs on a recipe that fails the check unless the user chooses to.

### 4.5 Sweeps, Automations and manual Run are launchers

Today a sweep turns the recipe into a synthetic one-node training pipeline (`RecipeController.pipeline_json`, `core/features/sweeps/runner.py`), and fails when the recipe is saved again because recipes keep only their newest settings. After this design all three start the same thing: *run pipeline P at revision R with recipe C at revision V, plus an overlay or a trigger*.

- A **manual Run** overlays nothing and binds `latest` (§4.2).
- A **sweep** is a set of runs of one pipeline and one pinned recipe revision, each with a parameter overlay (resolution step 4, §4.3). Because recipe revisions are stored in full, editing the recipe no longer fails the sweep: it keeps running on its pinned revision. The synthetic pipeline goes away; a sweep over a recipe bound to no pipeline still works through the recipe's default train(+evaluate) pipeline, which is itself stored as a pipeline.
- An **automation** starts a run of a pipeline with a pinned recipe revision on a schedule, a new dataset version or a drift alert (§7).

The recipe stores every revision (a `revisions` list with its settings, bindings and the pipeline revision it was written for), not only the newest.

### 4.6 Train until the targets are met

Two layers, because the pipeline engine is a one-pass dependency graph with no loops:

- **Inside the training step:** `stop_when` (metric, comparison, threshold) and a mandatory budget (`max_steps`, epochs or time). The trainer already evaluates periodically and has early stopping; a target check on each evaluation stops the run with the reason `target_met`, or `budget_exhausted`. The step's output carries `target_met: bool`. Built 2026-12-20 for language-model training (flat fields `target_metric`, `target_op`, `target_value` in `TrainingConfig`, checked on each evaluation in `text/trainer.py`; `engines/ml/training/targets.py`); the result carries `target_met` and `stop_reason` (`target_met`, `early_stopping`, `budget_exhausted`, `stopped`, `completed`). Graph models have no target yet. Both settings live in the training config model and so in the recipe.
- **Above the engine (later):** "keep running until met" across runs is a controller like sweeps: it launches runs of the same pipeline with the recipe's current revision and stops when one meets the target or a run budget is spent.

### 4.7 Gate and release

Steps can declare `run_if: <expression over an upstream output>`, for example `train.target_met`. A skipped step is recorded as skipped, not failed. A **Release** step (or the registry action it wraps) publishes the model as a registered version when its gate holds, with the recipe revision, dataset version and metrics in its provenance. A new dataset version can start a run of the pipeline through Automations (to be checked: whether its trigger vocabulary already includes dataset versions).

**Evaluation pass criteria and gating on them** (built 2026-12-21, ISS-0502, ISS-0503):

- The Evaluation step takes `criteria`, a comma-separated list of `<metric> <op> <number>` (`accuracy >= 0.9, macro_f1 >= 0.85`; `engines/ml/evaluation/criteria.py`). The config refuses unreadable criteria. The step records `criteria` (one row per criterion with the measured value) and `criteria_passed` in its result and report. A metric the evaluation did not compute fails its criterion. With `fail_on_criteria` (the default) a miss fails the step, so its dependants do not run; without it the step completes and a later step gates on `evaluate.criteria_passed`.
- Classification evaluation computes accuracy, macro and weighted F1, macro precision and macro recall (`tasks/metrics.classification_scores`), and the graph trainer records the same scores as `val_*` each epoch, so they are also training targets (§4.6) and chart series.
- Each catalog stage lists `conditionOutputs` (result paths a `run_if` can read, with a label and type). The canvas inspector shows `run_if` with the step's settings, suggests the outputs of the step's ancestors (nearest first, named by step name when it is one unique word, else by id), and suggests metric names in the criteria box (the field's `suggestions`). The other advanced settings are in a folded "Advanced" section.
- A stage marked `gatesLaterSteps` (Evaluation) may precede a step it hands no data: the arrow only orders the two (a saved pipeline's plain edge), so Train → Evaluate → Release works with Release's `run_if: evaluate.criteria_passed`; Release still takes its model from its nearest ancestor that produced one.

## 5. Run record and per-step fingerprints

Every run, and every step of it, records:

| Field | Meaning |
|---|---|
| `pipeline_revision` | Structure used |
| `recipe_binding` | `{recipe, revision requested, revision resolved}` |
| `step.config_hash` | sha256 of the step's final resolved configuration (§4.3), canonical JSON, secrets excluded |
| `step.inputs` | for each input: artifact URI, version and content hash (already partly recorded) |
| `step.fingerprint` | sha256 of `config_hash` + the inputs' content hashes + the code version of the handler |

The fingerprint answers "would this step produce the same thing": two steps with equal fingerprints are candidates for reuse (caching is out of scope here but becomes possible). Comparing two runs diffs the configuration hashes node by node and names the first step where they differ and the steps downstream that therefore differ. **Difficulty:** straightforward; the data is already assembled in `job_builder` and the artifact resolver.

## 6. Artifacts: versions, contracts and compatibility

### 6.1 What an artifact records

Each artifact version stores, besides its content hash and the producing run, step and fingerprint:

- its **dependencies**: the artifact versions it consumed, as the lineage edges already say, now with versions at both ends;
- its **contract**: the properties a *consumer* depends on (§6.2);
- its **requirements**: the contract versions of the inputs it was built against, that is, what it would need to keep seeing to stay valid.

### 6.2 Contracts per artifact type

| Artifact | Contract (what consumers depend on) | Requirements (what it needs) |
|---|---|---|
| Table dataset | Column names, order, dtypes, target column, label set | none |
| Image dataset | Image size, channels, class list | none |
| Text dataset | Field names, language | none |
| Tokenizer | Vocabulary hash, special tokens, max length | none |
| Normalization | Statistics (mean, std, scaler parameters) | the feature contract it was fit on |
| Model | Input signature (features or shape, tokenizer hash) and output signature (classes, task) | dataset or featurizer contract, tokenizer contract, normalization it was trained with |
| Evaluation report | Metric names, the dataset version | the model and dataset versions |
| Deployment | The model version it serves | the model's input signature |

### 6.3 Featurizers and fitted artifacts

Tokenization is specific to the text data type, and so are image resizing, spectrograms and windowing. The platform already has `featurize` (dispatching on the modality registry) for the others; tokenization sits beside it as a separate stage. It also differs from a row transform in that it is **fitted**: it learns a vocabulary and must travel with the model. Normalization statistics and scalers are the same kind of thing.

Decision: a **featurizer** is a step of `featurize`, chosen by data type, that may produce a **fitted artifact** with a contract (§6.2).

- Text: `tokenize` (vocabulary hash, special tokens, max length). Table: `normalize` and `encode` (statistics, category maps). Image, audio, video, time series: their existing options, which are stateless or whose parameters are recorded (an ImageNet normalisation, a window length).
- A fitted featurizer runs **after the split and fits on the train rows only**, so validation data cannot leak into a vocabulary or a statistic.
- The fitted artifact is stored with the model and applied at serving (§6.4).
- A pretrained or fine-tuned model takes its tokenizer from the model: no tokenize step is needed, and the training stage already refuses scratch training without one.
- Compatibility: the `tokenization` stage stays as an alias of "featurize, text" so saved pipelines and templates load unchanged.

### 6.4 Classifying a change

When a new version of an artifact appears (a dataset rebuilt, a tokenizer retrained), compare its contract and hash with those recorded by each dependant:

| Result | Meaning | Example | Effect |
|---|---|---|---|
| **Breaking** | A required part of the contract changed | Feature count or order, target, vocab, image size, channels | The dependant is marked `invalid`; evaluating, deploying or batch-running the pair is refused with the reason |
| **Compatible, different** | Contract holds, content changed | New rows; cleaning; augmentation; normalization added upstream | The dependant is marked `stale` (still usable); re-evaluation is suggested |
| **Unchanged** | Same content hash | A rebuild that produced identical data | Nothing |

Normalization is the delicate case in the request. A model trained on raw features and later fed normalized ones is wrong even though the shape is the same. So **normalization parameters are an artifact stored with the model** and applied at serving: a model keeps working on its own normalization, and adding normalization to the *next* dataset version produces a new, compatible-but-different dataset and, if the model is retrained, a model with the new statistics. A model whose normalization requirement is absent from its record is treated as "unknown" and flagged rather than assumed safe. **Difficulty:** substantial engineering; tabular and tokenizer contracts first, other modalities extend the same shape through the modality registry.

### 6.5 The dependency view

From §6.1 and the existing `lineage_edges`: `GET /pipelines/lineage` gains versions and statuses (`current`, `stale`, `invalid`). The same data answers "what breaks if I change this" (walk down) and "what was this built from" (walk up). The screens below read it; none keep their own copy.

## 7. How the screens connect to the Pipeline Canvas

The canvas owns structure. Every other screen is a view on a pipeline, a run or an artifact, found through the objects above.

| Screen | Relation to the canvas |
|---|---|
| **Data pipelines** | A canvas data stage points to a data pipeline. Its built dataset version (with `produced_by` and a table or image contract) is the upstream artifact of preprocessing or training |
| **Recipes** | A recipe is bound to a pipeline revision and configures its nodes (§4). The canvas offers "Run with recipe" and a recipe picker on a stage; the recipe screen shows the pipeline it configures and the §4.4 check |
| **Runs** | Each run lists pipeline revision, recipe revision, step hashes and produced artifacts. Comparing two runs shows which step's configuration changed first |
| **Sweeps** | A sweep is a set of runs of one pipeline with one recipe and parameter overlays (§4.3) |
| **Datasets** | Versions with contract and dependants; "N models depend on this version" and the change classification before replacing a version |
| **Models and registry** | Lineage up through the run to dataset and tokenizer versions; status `current / stale / invalid`; release and promotion run on the evaluation attached to the version |
| **Evaluation** | An evaluation targets a model version and a dataset version and is stored against both; a stale model shows its last evaluation as old |
| **Deployments** | A deployment points at a model version and shows its status; an `invalid` model cannot be deployed |
| **Monitoring** | Compares live data with the training dataset's contract and statistics; on drift or an `invalid` dependency it offers a run of the same pipeline with the current recipe |
| **Automations** | Starts runs of a pipeline with a pinned recipe revision on a schedule, a new dataset version or a drift alert |
| **Batch inference** | Same input check as deployment: the dataset must satisfy the model's input signature |

Navigation follows the same objects: from any artifact, "open pipeline" jumps to the pipeline revision and node that produced it, and from the canvas, a node links to its latest artifacts.

### 7.1 The data pipeline is a canvas stage

Structure is defined only on the canvas. A **Data** stage points at a data pipeline (D11) and builds a dataset version with provenance and a contract (§6.2); training, featurizing and evaluation consume that version through the artifact resolver like any other dataset. The standalone Data Pipeline screen stays as the editor that stage opens. A run of the canvas pipeline builds the dataset, so a changed data pipeline revision is part of the run record (§5). Built 2026-12-20: the `data_pipeline` stage (palette row "Data pipeline", one field `pipeline_id`) is filled at run start by `PipelineController._with_data_pipelines` with the data pipeline's latest saved revision and document, so the step's settings and `config_hash` record the revision; its `output_path` is offered as `data` and `clean_data` to later steps (`artifact_resolver.NODE_OUTPUTS`). Pinning an older revision, the dataset-version contract on the output and the pipeline page (§7.2) are not built.

### 7.2 A pipeline page

Each pipeline gets one page that gathers what belongs to it: its structure and revisions, the recipes bound to it, its runs, sweeps and automations, and the artifacts it produced with their status. Recipes and Sweeps stay in the sidebar's Train section as cross-pipeline lists, but each row names its pipeline and opens it there.

## 8. API sketch

Contracts are written first in `api/planned/` (D21), then implemented.

- `GET/PUT /pipelines/definitions/{id}/recipe-binding`: the binding (§4.2).
- `GET /recipes/{id}/check?pipeline_revision=`: the §4.4 report.
- `POST /pipelines/definitions/{id}/runs` with `{recipe, revision?}`: a canvas run with a recipe (resolution §4.3).
- `GET /pipelines/executions/{id}`: gains `pipeline_revision`, `recipe_binding`, `steps[].config_hash`, `steps[].fingerprint`. The Runs screen shows `recipe_binding` under the run's heading (recipe name, the revision used, `latest` or pinned, whether a newer revision exists, a link to the recipe) with a button that re-runs the pipeline with the same revision (`POST .../rerun` with `reuse_completed_steps: false`; the rerun keeps the binding) (ISS-0507). Its link opens that revision in the recipe editor, read only, with a revision picker and Restore, which saves it as the newest revision (`GET /recipes/{id}?revision=N`, ISS-0509).
- `GET /pipelines/runs/compare?a=&b=`: node-by-node configuration diff.
- `GET /pipelines/lineage`: gains versions and statuses; `GET /artifacts/{uri}/impact?candidate=`: the §6.4 classification of a candidate new version against the dependants.

### Build status (2026-12-20, ISS-0359)

Built: the run record (§5); a canvas training step takes a recipe, chosen from a picker (§4.3); the recipe check (`GET /recipes/{id}/check?pipeline_id=`, `recipe_check.py`, §4.4); sweeps keep the revision they started on and record it as pinned (§4.5); hashes, contracts and statuses on lineage edges, the impact view, `GET /pipelines/lineage/status`, the run diff, and the Lineage and Compare screens showing them (§6); evaluation, inference and deployment refuse an `invalid` model (local mode); the text featurizer fits a tokenizer on the train split (§6.3); `stop_when` for language models (§4.6); `run_if` gates (`gates.py`, §4.7); the Release step; the `target_not_met` automation trigger with a run budget; the data pipeline as a canvas stage (§7.1); `stop_when` for graph models (`val_loss`, `val_accuracy`, and since ISS-0503 macro/weighted F1, macro precision and recall, RMSE, MAE, R²); evaluation pass criteria, `run_if` suggestions and order-only arrows from an evaluation (§4.7); the invalid-model refusal on shared-memory workers (an executor `preflight` hook); every saved data pipeline revision kept and pinned on the canvas stage (`revision`, migration 0028); status badge on the Models screen and a dependants note on the Datasets screen; the `drift` automation trigger; the pipeline page (`/pipelines/:id`, `GET /pipelines/definitions/{id}/overview`, `workspace/pipeline_page.py`: revisions, recipes, runs, sweeps of those recipes, automations, artifacts of the newest run with status; opened from the saved pipelines dialog and the command palette, §7.2); sweeps over a saved pipeline (`pipeline_id` on a sweep, migration 0029: each trial runs the saved pipeline at the revision the sweep started on, the training step pins the recipe revision and carries the trial's values as `recipe_overrides`, which beat the recipe for those keys); tabular normalisation as a fitted featurizer (`tabular/featurize.py` writes `normalization.json`, fitted on the train split; a graph training step reads it through `normalization_path`, else fits its own); recipe-owned settings shown locked in the canvas inspector; recipes and sweeps link to the pipelines that use them; per-stage recipes (`stages: {stage: settings}` beside the training `settings`, validated against each stage's catalog fields by `validate_stage_settings`; a step of any stage that names a recipe takes the recipe's entry for its type through the same `resolve_stage`; every stage's catalog has the `recipe` and `recipe_revision` fields; the recipe screen has an "Other stages" panel; the check and tidy cover them. No stored-recipe migration is needed: a recipe without `stages` reads as `{}` and keeps its hash, because `stages` joins the hash only when it holds something); recipe entries for one step (`stage@node_id` beats the entry for the stage type); the `dependency_changed` automation trigger (a deployed model's inputs went stale or invalid; it fires once for each set of changed inputs); a status badge on the Deployments screen; removing an arrow from a saved pipeline's canvas (select it, press Delete); the recipe screen's check against a saved pipeline with "remove unsupported settings" (`POST /recipes/{id}/tidy`, a new revision), which is what "update" means while a recipe holds training settings only.

Not built: nothing from this design is open. The `metric` automation trigger stays disabled for its own reasons (ISS-0180).

## 9. Phases

1. **Complete the run record** (§5): pipeline revision, recipe binding, per-step config hashes and fingerprints. Small, and everything else reads it. Straightforward.
2. **One resolution function and the recipe on the canvas** (§4.1 to §4.3): per-node recipes with stored revisions, the binding, recipe Run on the same function, then the training stage first and the other stages after.
3. **Versioned lineage, dependency view and run diff** (§6.1, §6.5).
4. **Contracts, classification and featurizers** (§6.2 to §6.4): tabular and tokenizer first; tokenization and normalization as featurizers; normalization stored with the model; `invalid` pairs refused by evaluate, deploy and batch.
5. **Data pipeline as a canvas stage** (§7.1) and the pipeline page (§7.2).
6. **Sweeps and Automations as launchers** (§4.5), with triggers for a new dataset version and drift.
7. **Targets, gates and release** (§4.6, §4.7) and the monitoring-to-retrain loop.

## 10. Risks and open questions

- **Hash stability.** A configuration hash must ignore irrelevant differences (key order, defaults filled in) and secrets. Canonical JSON of the *resolved* config handles the first two; credential fields are excluded by the same mask the job listing uses.
- **Contract coverage.** A contract is only as good as what is recorded. An artifact with no contract is `unknown`, shown as such, never silently compatible.
- **Back-fill.** Existing runs and artifacts have no hashes or contracts. They are shown as "recorded before versioning" and join the graph by lineage only.
- **Recipe schema.** Today's recipe holds training settings only; the per-node shape needs a migration of stored recipes (their settings become the `train` node's, their binding unchanged) and the form from the stage catalog must render each node's stage fields.
- **Cost of checking.** Impact checks run on a new artifact version, not continuously, and read stored contracts only (no data scan).
- **Open for decision:** a per-key override on the canvas step that beats the recipe (today the recipe wins; the canvas should show recipe-owned fields as locked); whether `run_if` is a restricted expression or a fixed set of comparisons (recommended: fixed comparisons first).
