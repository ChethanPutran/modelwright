# D25: Data generation (synthetic data to train on) and its verification

Purpose: decide how a user generates custom training data in the platform, per modality, with which tools, and how the generated data is verified, before any code.

Status: design (2026-12-22). Revised the same day: a Data generators screen and a `generator` source step, no canvas stage (§7); backend (§8) and frontend (§9) designed in detail. Phase 1 built (2026-12-22, branch `feat/data-generators`); where it differs from this design, §8.10 says how. Phase 2 built (2026-12-22, branch `feat/data-generation-llm`; differences in §8.11). Phase 3 built (2026-12-22, branch `feat/data-generation-reports`; §8.12 is the design as built, with the differences listed at its end). Phase 4a (fitted tabular generators) built (2026-12-22, branch `feat/data-generation-heavy`; §8.13). Phase 4b: diffusion images built (2026-12-23, branch `feat/diffusion-images`; §8.15) and captions from a vision-language model (2026-12-23, branch `feat/caption-images`; §8.16) and speech from text (2026-12-23, branch `feat/speech-generator`; §8.17). Text leftovers of phases 2 and 3 (examples from a dataset, paraphrase, text fidelity) built (2026-12-28, branch `feat/data-generation-text-leftovers`; §8.18). Since 2026-12-29 the kinds that use a model (`tabular.fitted`, `text.llm`, `image.diffusion`, `audio.speech`) are the plugin `plugins/modelwright-datagen` (D27 §4.2). Open questions are in §11; the defaults below apply until they are answered.

It builds on [D11 §6](d11-data-pipeline-architecture.md) (synthetic data in the data pipeline), [modality-generalization](../architecture/modality-generalization.md) (registries), [D17](d17-security-and-isolation.md) (secrets, isolation), [D23](d23-compute-nodes-and-workers.md) (GPU jobs) and [D24](d24-vision-language-models.md) (typed datasets).

---

## 1. Scope

In: creating a dataset from nothing (or from a few seeds), tagging every row as synthetic, filtering it, measuring how good it is, and feeding it to the existing preprocessing and training stages.

Out (for now): simulators (BlenderProc, CARLA) and privacy guarantees (differential privacy); both are noted in §10.

## 2. What exists

| Piece | State |
|---|---|
| `synthesize` data-pipeline step (`features/data_pipelines/steps/synthetic.py`) | Augmentation only: seeded noisy copies of existing table rows, texts, images. Needs real data first |
| Provenance of synthetic rows, leakage guard | Designed in D11 §6, not built |
| Datasets, explorer, typed modalities, `featurize`, scrapers with `checkpoint()` | Built; a generated dataset is an ordinary dataset |
| Model serving (`/generate`) and batch inference | Built; a platform model can act as a generator |

## 3. Model: generator, verifier chain, provenance

```
generator (registry, per modality)  ->  verifier chain (ordered steps)  ->  dataset + report
   seed, config, n                       drop / repair / flag, counted        rows tagged synthetic
```

1. **Generator.** A class in a registry (same shape as `SCRAPER_CLASSES` and `MODALITIES`): a pydantic config (single source of defaults and limits), a `seed`, `generate(n)` yielding records in the target modality's dataset format, `checkpoint()` calls so pause and stop work, and progress through `RunHooks`. Unbuilt ones are registered `available=False` ("coming soon").
2. **Verifier.** `verify(records, context) -> VerifyResult(kept, dropped_by_reason, flags, metrics)`. Verifiers live in a registry beside the generators (§8.2) and run as the generator's chain, in previews and runs. A verifier never mutates silently: every drop has a reason and a count.
3. **Provenance.** Each row carries `synthetic = {generator, version, seed, prompt_id, model}` (a column, or a sidecar `provenance.jsonl` for typed folders). The explorer shows the synthetic share, and its Samples tab filters rows and images to the original or the synthetic ones: the build writes `.synthetic.json` beside the content (positions of synthetic rows in the table, synthetic image files; `engines/datasets/variants.py`), read by `GET /datasets/{id}/rows` and `/samples` with `variant=synthetic|original` (ISS-0563).
4. **Split safety.** Default: synthetic rows go to **train only**; validation and test stay real. Evaluation reports metrics on real rows and, separately, on synthetic ones. Training on a dataset whose validation split holds synthetic rows is allowed but warned about.

## 4. Generators by modality

| Modality | Generator | Needs | Cost |
|---|---|---|---|
| tabular | `sklearn.datasets.make_classification` / `make_regression` (known ground truth) | scikit-learn (installed) | CPU, seconds |
| tabular | Schema-driven: columns with distributions, categories, formulas, constraints (numpy, Faker or Mimesis for names, dates, addresses) | optional `faker` | CPU |
| tabular | Fitted synthesiser from a real table: Gaussian copula, CTGAN, TVAE | written here on PyTorch and scikit-learn (`ctgan`, `rdt` and `sdv` are BUSL-1.1) | CPU/GPU, phase 4 |
| text | Template and grammar expansion (slots, lists) for structured text | none | CPU |
| text | LLM generation from a taxonomy, seed prompts or few-shot examples (Self-Instruct and Evol-Instruct style); classification data with a label per row; instruction/response pairs | an LLM backend (§5) | API cost or GPU |
| text | Paraphrase and back-translation of real rows | LLM or translation model | GPU/API |
| image | Procedural: shapes, rendered text, noise and background compositing (Pillow, numpy); labels known by construction | Pillow | CPU |
| image | Diffusion from prompts (`diffusers`) | GPU, large model download | GPU, phase 4 |
| image_text | A caption per procedural or diffusion image; a captioning model on real images | VLM (D24) | GPU |
| timeseries | Trend, seasonality, noise, regime switches, ARMA (numpy, statsmodels optional) | none | CPU |
| audio | Tones and noise mixed with real clips; TTS for speech (phase 4) | optional TTS | CPU/GPU |
| graph | `networkx` generators | optional `networkx` | CPU |
| multimodal | Compose generators above per part, one record per example | per part | mixed |

Procedural generators have exact labels, so they are the safe first slice and good test fixtures.

## 5. LLM backends (text generation)

> As built in phase 2: the OpenAI-compatible and Anthropic backends; the platform-model backend is listed as coming soon. See §8.11.

One interface `LLMClient.complete(messages, params) -> str` with three implementations:

1. **OpenAI-compatible HTTP** (`base_url`, model, key): vLLM, Ollama, llama.cpp server, many hosted APIs.
2. **Anthropic API.**
3. **A model deployed or stored in Modelwright** (batch inference stage): no external dependency, keeps data local.

Rules: keys only from `backend/.env` or project secrets (D17), never in pipeline JSON or logs; a request-rate limit, retry with backoff, a **hard cost/token cap per run** that stops the run and keeps rows so far; responses are cached by (prompt hash, params, seed) so a resumed run does not pay twice; the generator model and its licence go into provenance. Outputs of some hosted models may not be used to train competing models: the stage shows the generator's terms as a warning, the same way the Hub importer shows licence `assessment()`.

Prompting: seed taxonomy (topic x style x difficulty x label) expanded to a prompt grid for diversity; few-shot examples sampled from the user's real rows; a requested JSON schema per row, parsed and validated.

## 6. Verification

Four levels, cheapest first. A verifier chain is a list of steps; the report is saved with the dataset.

| Level | Question | Checks |
|---|---|---|
| 1 Validity | Does each row parse and fit? | Schema and type, ranges and constraints (tabular, time series); valid JSON and required fields, length bounds, language ID (text); decodes, size, format (image); duration, sample rate (audio); refusals and boilerplate ("As an AI...") filter (text) |
| 2 Diversity | Is it varied and balanced? | Exact and near-duplicates (hash; MinHash for text; perceptual hash for images); label balance; coverage of the seed taxonomy; n-gram and embedding spread |
| 3 Fidelity (when real data exists) | Does it look like the real data? | Per-column KS and chi-square tests, correlation drift (tabular); spectrum and autocorrelation (time series); embedding distance to real rows (text, image); nearest-neighbour distance to real rows to catch copying and privacy leaks |
| 4 Utility | Does training on it help? | **Train on synthetic, test on real** (TSTR); compare real-only against real+synthetic on a held-out real set, as two runs shown side by side in Runs. This is the deciding check |

Model-based checks (optional): LLM-as-judge scoring on a rubric (cost-capped, sampled), CLIP score of image against prompt, classifier confidence filter, ASR round trip (WER) for speech. Judges disagree with humans, so the UI also shows a random spot-check grid and lets the user mark rows bad; marked rows feed an exclusion list.

**Decontamination:** drop generated rows that overlap the eval or test set (n-gram overlap for text, hash for images), and keep eval-set text out of prompts. Provenance lets leakage checks find the rest.

Known risks the report names: model collapse (training on the output of the same model), label noise from LLM-labelled rows, mode collapse (low diversity), generator licence terms.

## 7. Decision: a Data generators screen, used by data pipelines as a source

Generation is a **saved, named resource** with its own screen in the Data section, next to Datasets, Data pipelines and Sources. It is not a stage of the pipeline canvas.

- The screen lists the project's generators, creates and configures them, previews a few rows and runs them. A run writes a dataset version.
- A data pipeline uses a generator through a **`generator` source step**. The step names the generator; it does not copy its settings.
- The canvas needs nothing new: it already runs a data pipeline through the `data_pipeline` stage, and a generated dataset is an ordinary dataset to `preprocessing`, `featurize` and `training`.

## 8. Backend design

### 8.1 Packages and layers

| Package | Layer | Holds | May import |
|---|---|---|---|
| `core/engines/data_generation/` | engines | Generator kinds, verifiers, LLM clients, provenance, report. Pure code, no store, no HTTP | `core/platform`, `core/engines/*` |
| `core/features/data_generators/` | features | The saved resource, the service, the run (`build.py`), previews, the step-catalog adapter | engines, `core/pipeline`, `core/features/data_pipelines`, `core/features/workspace` |
| `core/features/stages/data_generation.py` | features | The job handler | as above |
| `controllers/data_generator_controller.py` | controllers | Starts a run on the orchestrator | features |
| `api/planned/data_generators.py` then `api/schemas/data_generators.py`, `api/routes/data_generators.py` | api | Contract (d21), then the real routes | controllers, features |

`python3 scripts/module_readmes.py` creates the two package READMEs. The engines package cannot import `data_pipelines.rows.Row` (features layer), so it yields its own `GeneratedRecord`, and the features layer converts it to a `Row`.

```
core/engines/data_generation/
  config.py        limits and defaults: MAX_ROWS_PER_RUN, PREVIEW_ROWS (20), MAX_PREVIEW_ROWS (200), batch size
  records.py       GeneratedRecord(fields: dict, media: list[MediaFile]), GenerationContext(seed, checkpoint, report, work_dir)
  kinds/
    base.py        GeneratorKind, KindSettings, GeneratorError, registry GENERATOR_KINDS
    tabular.py     tabular.classification, tabular.regression (sklearn make_*), tabular.schema (column specs)
    timeseries.py  timeseries.components (trend, seasonality, noise, regimes)
    image.py       image.shapes (procedural shapes and rendered text, labels by construction)
    text.py        text.template (phase 1); text.llm, text.paraphrase (phase 2, available=False until then)
  verifiers/
    base.py        Verifier, VerifierSettings, VerifyResult, registry VERIFIERS
    validity.py    schema, ranges, required fields, decode check
    dedup.py       exact hash; MinHash for text and perceptual hash for images (phase 2)
    balance.py     label balance: report, or cap the share of the largest class
  provenance.py    the `_synthetic` column and its JSON
  report.py        GenerationReport (counts, drops by reason, label distribution, cost, fidelity in phase 3)
  llm/             phase 2: LLMClient, openai_compatible.py, anthropic.py, platform_model.py, response cache
```

### 8.2 Engine interfaces

```python
class GeneratorKind(Protocol):
    id: str                          # "tabular.classification"
    name: str                        # "Classification table"
    modality: str                    # a MODALITIES key
    description: str
    settings: type[KindSettings]     # pydantic; fields carry label and control type in json_schema_extra, limits as ge/le
    output: Literal["table", "image_folder", "text", "timeseries"]
    available: bool                  # False: listed as "coming soon", refused when saved or run
    def columns(self, settings) -> list[ColumnSpec]: ...                        # known before generating; feeds the pipeline's column lists
    def estimate(self, settings, rows: int) -> Estimate: ...                    # seconds; tokens and cost for LLM kinds
    def generate(self, settings, rows: int, ctx: GenerationContext) -> Iterator[GeneratedRecord]: ...

class Verifier(Protocol):
    id: str; name: str
    modalities: set[str]             # where it applies
    settings: type[VerifierSettings]
    default_for: set[str]            # modalities whose new generators get it in their chain
    def check(self, records: list[GeneratedRecord], settings, ctx) -> VerifyResult: ...

@dataclass
class VerifyResult:
    kept: list[GeneratedRecord]
    dropped: dict[str, int]          # reason -> count ("duplicate", "out_of_range:age", ...)
    flags: dict[str, int]            # kept but marked
    metrics: dict[str, float]
```

- `generate` yields in batches and calls `ctx.checkpoint()` between batches, so pause waits and stop raises; records written so far are kept.
- Randomness comes from `numpy.random.default_rng(seed)` only. The same kind, settings, seed and row count give the same rows (a test proves it).
- Verifiers run batch by batch, except dedup, which keeps a set of hashes across batches.

### 8.3 The saved generator

Generators are stored in the existing `WorkspaceStore` as definitions of a new kind `generator` (beside `training` and `data`). That gives project scoping, revisions on every save and optimistic concurrency (`RevisionConflictError`) with no new table. The id prefix is `dg_`.

The document saved per revision:

```json
{
  "modality": "tabular",
  "kind": "tabular.classification",
  "settings": {"n_features": 8, "n_informative": 4, "n_classes": 3, "class_sep": 1.0, "label_column": "label"},
  "seed": 42,
  "verifiers": [
    {"id": "validity", "settings": {}},
    {"id": "dedup", "settings": {"mode": "exact"}},
    {"id": "balance", "settings": {"max_class_share": 0.6}}
  ],
  "output": {"dataset_name": "churn-synthetic", "format": "csv", "default_rows": 10000}
}
```

`service.validate(document)` checks the kind exists and is available, parses `settings` with the kind's model and each verifier's settings with its model, and refuses verifiers that do not apply to the modality. Errors name the field (`GeneratorError(message, field)`), as data-pipeline steps do. LLM keys are never in the document: an LLM kind's settings hold a secret **name**, resolved at run time through the project's `SecretStore.resolve(...)`.

### 8.4 Runs

> As built, a run is a data-pipeline build, not a new job type: see §8.10.

- New `JobType.DATA_GENERATION` and `NodeType.DATA_GENERATION`, `DataGenerationJob` with `DataGenerationRunConfig(project_id, generator_id, revision, rows, dataset_name, cost_cap)`, `JobFactory.create_data_generation_job`, a handler registered in `handlers/registry.py`, and an entry in the scheduler's `DEFAULT_MEMORY_GB`. Like `DATASET_IMPORT` (ISS-0200), it is a one-step run started from a data screen and is not offered in the canvas stage catalog.
- `DataGeneratorController.add_job` mirrors `DataPipelineController.add_job`: register the job, then `orchestrator.execute_job(..., pipeline_id=generator_id)`. Passing the generator id as `pipeline_id` lets the runs list filter executions by generator without a new table.
- `build.py` runs: load the pinned revision → generate in batches → run the verifier chain → add `_synthetic` → write rows to a new dataset folder → `DatasetStore.register(...)` as a new version of the dataset named in `output.dataset_name` → write `generation_report.json` beside it → return `{dataset_id, version, rows_generated, rows_kept, dropped, cost}` as the step result.
- Progress goes through `_run_with_progress`: `rows_kept / rows` with a message such as "Generated 4,000 of 10,000 (3,712 kept)". Pause, resume and stop are the existing run controls (`/pipelines/executions/...`). On stop, the dataset is still registered with the rows kept so far, and the report says "stopped".

### 8.5 Previews

`POST /data-generators/{id}/previews` takes the **document as edited** (saved or not), so the user can try settings before saving. It reuses the data-pipeline preview machinery:
- the run happens in a spawned child process with the same hard time limit (`preview_worker.py` pattern, ISS-0159);
- results and sample files are kept in the existing `data_previews` table (`PreviewStore`), with `pipeline_id` set to the generator id and `node_id` set to `"generator"`;
- the response uses the same `DataSample`, `DatasetField` and `PipelineDiagnostic` shapes as data-pipeline previews, so the frontend reuses their preview pane.

### 8.6 The `generator` source step

> As built: the step lives in `steps/generator.py`, `revision` 0 (not null) means latest, and a new Combine rows step mixes generated and real rows: see §8.10.

A new `StepDef` in `data_pipelines/steps/sources.py`, category `source`:

| Setting | Type | Meaning |
|---|---|---|
| `generator_id` | select | A generator of this project |
| `revision` | int or null | Pinned revision. The UI fills in the current revision when a generator is picked; null means latest |
| `mode` | `generate` / `latest_dataset` | Generate new rows at build time, or read the newest dataset version the generator wrote (no new cost) |
| `rows` | int, `ge=1`, `le=MAX_ROWS_PER_RUN` | Rows to generate in `generate` mode |

- A preview generates `RunContext.sample_rows` rows (capped at `MAX_PREVIEW_ROWS`). A build generates `rows`.
- The step's output columns come from `kind.columns(settings)`, so `POST /data-pipelines/columns` works before any preview.
- The cache key is (generator id, revision, mode, rows, seed).
- **Dependents:** `controllers/dependents.py` learns that a data pipeline names a generator by `generator_id`. Deleting a generator that a data pipeline uses is refused with 409 and the pipeline names, unless forced.
- **Split safety:** the `split` step gets `synthetic_rows: "train" | "any"` (default `train`). Rows whose `_synthetic` is set go to train only, and a warning is shown when the chosen fractions cannot be met.

### 8.7 HTTP API (`/api/v1/data-generators`)

| Method and path | Body | Returns | Notes |
|---|---|---|---|
| `GET /kinds` | | `list[GeneratorKindSpec]` | `id, name, modality, description, output, fields, advanced_fields, available, disabled_note, limits` (`max_rows`, `preview_rows`) |
| `GET /verifiers` | | `list[VerifierSpec]` | `id, name, modalities, fields, default_for` |
| `GET /` `?modality=` | | `list[DataGeneratorSummary]` | `id, name, modality, kind, kind_name, revision, updated_at, updated_by, last_run` (`execution_id, status, rows_kept, rows_generated, finished_at, dataset_id`) |
| `POST /` | `{name, document}` | `DataGenerator` (201) | Validated; `document` may be filled from a kind's defaults by the client |
| `GET /{id}` | | `DataGenerator` | `id, name, revision, document, created_at, updated_at, used_by` (data pipelines naming it) |
| `PUT /{id}` | `{name, document, base_revision}` | `DataGenerator` | 409 if `base_revision` is not current |
| `DELETE /{id}` `?force=` | | 204 | 409 naming dependents unless forced; datasets already written are kept |
| `GET /{id}/revisions` | | `list[RevisionSummary]` | For the revision picker and the step's "newer revision" hint |
| `POST /{id}/previews` | `{document?, rows}` | `GeneratorPreview` | `preview_id, samples, schema, stats, funnel` (`generated, kept, dropped{reason: n}`), `diagnostics, estimate` |
| `GET /{id}/previews/{preview_id}/files/{name}` | | file | Image samples |
| `POST /{id}/runs` | `{rows, revision?, dataset_name?, cost_cap?}` | `JobAccepted` (202) | `revision` defaults to the current one |
| `GET /{id}/runs` | | `list[GeneratorRun]` | `execution_id, revision, status, progress, rows_requested, rows_generated, rows_kept, dropped, cost, dataset_id, dataset_version, started_at, finished_at` |
| `GET /{id}/runs/{execution_id}/report` | | `GenerationReport` | The saved `generation_report.json` |

Errors follow `data_pipelines.py`: 400 `{message, field}` for a bad document, 404 for an unknown generator or preview, 409 for a revision conflict or dependents, 422 when a preview times out.

**Auth:** reads need the read role. Create, edit, delete, preview and run need the write role through `auth.action_for` on the `/data-generators` prefix. Preview needs write too, because an LLM preview costs money. Every query filters by `auth.current_project`.

**Contract first (d21):** phase 1 starts with `api/planned/data_generators.py`, where each model has an `EXAMPLE` and the routes answer 501. The frontend is built against the examples. Implementing the routes moves the models to `api/schemas/data_generators.py`.

### 8.8 Provenance

> As built, there is no `_synthetic` column: see §8.10.

Each generated row gets a `_synthetic` field: `{"generator_id", "revision", "kind", "seed", "run": execution_id, "index"}`, plus `prompt_id` and `model` for LLM kinds. For tables it is a JSON column. For image folders it is a column in `manifest.csv` or `manifest.jsonl`. The dataset explorer counts it to show a synthetic share. Evaluation can exclude these rows or report on them separately (phase 3).

### 8.9 Backend tests

- `tests/data_generation/`: each kind is reproducible by seed and matches `columns()`; each verifier counts drops by reason; settings limits refuse bad values with the field name; pause waits and stop keeps the rows so far (fake `checkpoint`).
- `tests/data_generators/`: CRUD, revisions and 409 on conflict; project isolation; preview with an unsaved document; a run registers a dataset version and a report; delete refused while a data pipeline uses the generator.
- `tests/data_pipelines/`: the `generator` step in preview and build; the `latest_dataset` mode; split keeps `_synthetic` rows in train.
- API contract test: every route's response validates against its `EXAMPLE`.

### 8.10 As built in phase 1 (differences from §8.1 to §8.8)

- **Runs are data-pipeline builds.** No `JobType.DATA_GENERATION`, handler or controller was added. `DataGeneratorService.run_document()` makes a two-node data-pipeline document (`generator` → `write_dataset`) and the route starts it with `DataPipelineController.add_job(..., title="Generate <name>")`. `pipeline_id` is the generator id, so `produced_by.pipeline_id` of the dataset names the generator and the Runs tab filters the run history by it. Pause, resume, stop, progress, the memory reservation and dataset registration are those of a data-pipeline build.
- **Packages.** `core/engines/data_generation/` holds `config.py`, `records.py`, `document.py` (the generator document and its parser), `run.py` (generate, then the verifier chain, with a funnel), `kinds/` and `verifiers/checks.py` (`validity`, `dedup`, `balance` in one module). No `provenance.py` or `report.py`: the funnel and verifier metrics are step `metrics`. `core/features/data_generators/` holds `catalog.py` and `service.py`. The step and its lookup are in `core/features/data_pipelines/steps/generator.py` and `generator_refs.py`.
- **Generators reach the run before it starts.** `RunContext.generators` holds the pinned revisions (key `<id>@<revision>`, 0 = latest), looked up by `generator_refs.lookup_generators` for previews, column queries and builds, so the step needs no store access. `RunContext.work_dir` is where image kinds write their files: a temporary folder for previews, `<dataset>/.generated` for builds (removed after writing).
- **Provenance.** Generated rows get `variant="synthetic"`, which the split step reads, and an optional 0/1 column named by `output.mark_column`. A per-row JSON column was not added: the tabular trainer drops only the target and would train on it. The run's funnel and verifier metrics are kept in the step's `metrics` (`node_stats` in `dataset.json`); `GET /data-generators/{id}/runs/{execution_id}/report` reads them back.
- **Combine rows.** Several inputs to a step are merged by row id (an intersection), which cannot mix real and generated rows. The new `combine` step (`StepDef.appends_inputs`) appends its inputs and renames repeated ids to `<id>~in<k>`.
- **Split.** `synthetic_rows: "train" | "any"` (default `train`) sends synthetic rows to train only when real rows are also present; Synthesize-step copies are synthetic too.
- **Not built in phase 1:** the `api/planned` contract step (the real routes were written directly), the Datasets-list "Generator" badge and the explorer's synthetic share (§9.7), the unsaved-changes guard on leaving the editor, and a command-palette entry. They are TODO items.

### 8.11 As built in phase 2 (LLM text)

- **Kind `text.llm`** (`kinds/llm_text.py`, `calls_model=True`): settings for the backend, model, `base_url`, `api_key`, task (`classification` or `instruction`), description, labels (`label: meaning`), topics, styles, few-shot examples written in the generator, rows per request, max tokens, temperature, JSON mode, concurrency, requests per minute, timeout, prices per million tokens and `max_cost`. Prompts walk a seeded grid of topic × style × label; the label of a row comes from its grid cell, not from the model. Few-shot examples are the ones in the document; sampling them from a project dataset is a TODO item.
- **Backends** (`engines/data_generation/llm/`): `LLMClient.complete(system, user, max_tokens, json_schema) -> Completion` (text, token counts, stop reason). `openai_compatible.py` uses httpx (retries on 408, 409, 429 and 5xx with backoff, no redirects, `response_format` JSON). `anthropic_api.py` uses the Anthropic SDK (structured output with the row schema, low effort, server-side refusal fallback; default model `claude-opus-5-6`, which needs 30-day data retention). The platform-model backend (a stored or deployed Modelwright model) is shown as coming soon.
- **Network policy.** `base_url` must be public HTTPS, or start with a prefix listed in the new setting `DATA_GENERATION_LLM_URLS` (for example a vLLM or Ollama server on the local network). `llm/endpoint.py` checks it with the scrapers' public-address rule.
- **Keys.** `api_key` accepts only `secret://NAME`, read from the secret store under stage `data_pipeline` (D17). Builds read it with `with_secrets`; previews read it in the API process and pass the value to the preview child, which has no store access. Keys never enter the document, logs or the cache.
- **Cost.** `Budget` reserves the worst case of a request (prompt estimate plus `max_tokens`) before sending it and settles the real usage after, so concurrent requests cannot overrun `max_cost`; at the cap the run stops and keeps its rows (`generation.stopped = "cost_cap"`). `GET /data-generators/{id}/estimate?rows=` returns requests, input tokens, the worst-case output tokens and cost; the run request takes `cost_cap`, which replaces the generator's cap for that run. The cost is in the step metrics (`generation`), the report and the Runs list.
- **Response cache.** Answers are stored under `var/cache/data_generation/<project>/`, keyed by a hash of the backend, model, prompt, parameters, seed and request index, so a resumed or repeated run with the same seed does not pay twice; a changed seed asks again.
- **Errors.** A failing first request fails the run with the provider's message (wrong key, unknown model); later failures and unreadable answers are counted in `generation` and the run goes on.
- **Previews** of a kind that calls a model are capped at `DEFAULT_PREVIEW_ROWS` (20) rows and `PREVIEW_MODEL_TIME_LIMIT_SECONDS` (180 s). Asking a pipeline for its columns does not call the model.
- **Text verifiers** (`verifiers/text_checks.py`): `refusal` (refusals and boilerplate), `near_dedup` (MinHash with LSH bands), `decontaminate` (word n-gram overlap with a project dataset, so evaluation rows do not leak into training data). Length is checked by `validity`. The `language` verifier (fastText's 176-language model, the same one as the Detect language data step) comes with the `modelwright-web-text` plugin, as kind `data_verifier` (D18): it drops texts not in the languages listed or below a confidence.
- **Terms.** The kind carries a warning about provider terms on training competing models; the editor shows it above the settings.

### 8.12 Phase 3: fidelity, utility, spot checks (as built)

Three checks that answer "does it look real?", "does it help?" and "is this row any good?". They work on tables (tabular and time-series kinds, and the text kinds' table output); images get them in a later phase.

**Fidelity verifier** (`verifiers/fidelity.py`, id `fidelity`, modalities tabular and timeseries). Settings: `dataset_id` (a project dataset, `optionsFrom: datasets`), `columns` (comma list; empty = every column both have), `drop_copies` (default on), `max_reference_rows` (default 50,000; a seeded sample of the real rows). It compares the kept rows with the real rows and records in its metrics:

- per column: numeric columns get the two-sample Kolmogorov-Smirnov statistic and p-value and both means and standard deviations; other columns get the total variation distance of the category shares, the chi-square p-value and categories that appear on one side only;
- `score`: 1 minus the mean per-column distance (KS statistic or total variation), 0 to 1, higher is closer;
- correlation drift: the mean absolute difference of the numeric columns' Pearson correlation matrices, and the pair that moved most;
- distance to the closest real row (DCR): numeric columns scaled by the real rows' spread and categories one-hot, on up to 2,000 sampled rows each side. The median for synthetic rows is compared with the median for a held-out fifth of the real rows. `closer_share` is the share of synthetic rows closer to a real row than the 5th percentile of the held-out real rows, a copying and privacy signal;
- `copies`: synthetic rows equal to a real row on the compared columns (by row key, below). With `drop_copies` they are dropped as `fidelity:copy_of_real`.

The step loads reference rows as it loads decontamination texts: `GenerationContext.reference_rows[dataset_id]` holds dicts, loaded before the run for verifiers whose `Verifier.reference == "rows"`.

**Row keys and the exclusion list.** `row_key(fields)` is a short SHA-256 of the row's fields with values canonicalised (numbers to 9 significant digits, missing values empty, text as is), with names sorted. The mark column and the writer's `image`/`file`/`split` columns are left out. The same row has the same key whether it comes from a generator or is read back from CSV, JSONL or Parquet. The generator document gains `exclusions: list[str]` (at most 10,000 keys). `run.generate` drops generated rows whose key is listed as `excluded:marked_bad` before the verifier chain, so a seeded generator stops producing them.

**Spot checks.** `GET /data-generators/{id}/runs/{execution_id}/sample?n=24&seed=` returns a seeded random sample of the run's dataset rows with their keys and whether each is already excluded (tables only). `POST /data-generators/{id}/exclusions` with `{keys, base_revision}` adds keys to the latest revision and saves a new revision (a conflict when someone saved in between), or removes them with `{remove: true}`. Exclusions change future runs only; the written dataset is not rewritten.

**Utility (train on synthetic, test on real).** `POST /data-generators/{id}/runs/{execution_id}/utility` with `{dataset_id, target, task: auto|classification|regression, test_share: 0.3}`. It holds out a seeded share of the real dataset as the test set and trains the same model three times: on the synthetic rows, on the remaining real rows, and on both. Results come back side by side: accuracy and macro F1 for classification, R² and MAE for regression, with train and test row counts.

- **Model:** features are the columns both datasets have, except the target. Text columns (strings averaging more than 30 characters) get TF-IDF, other strings one-hot, numbers scaling. Then logistic or ridge regression with a text column, otherwise histogram gradient boosting.
- **Size limit:** at most 50,000 rows per side, so it runs in seconds in a worker thread, not as a job.
- **Storage:** the result is saved as `var/data_generation/reports/<project>/<generator>/<execution>.json`, and the run's report returns it as `utility`.
- **Errors:** too few rows (fewer than 20 test rows, or one class only) and a target missing on either side are errors naming the field.

**Report.** `GenerationReport` gains `utility` (null until evaluated) and `exclusions` (the generator's count). The fidelity metrics are already in `verifier_metrics.fidelity`.

**Frontend.** The Report tab gets:

- a fidelity section (score tile, a per-column table sorted worst first, correlation drift, DCR medians and copies);
- a utility section (real dataset and target pickers with the target pre-filled from the dataset's target or the generator's label, an Evaluate button, three bars per metric);
- a spot-check grid (24 rows as cards; mark bad; "Exclude marked rows" and "Another sample").

The editor shows the exclusion count with "Clear". The verifier chain shows `fidelity` like other verifiers, with the dataset picker of phase 2.

**As built, differences from the text above:**

- Code: `keys.py` (row keys), `fidelity.py` (the metrics, pure pandas), `verifiers/fidelity.py` (the verifier), `utility.py` (TSTR). `Verifier.reference` (`"texts"` or `"rows"`) tells the generator step what to load; decontamination uses `"texts"`.
- Routes: `GET .../runs/{id}/sample`, `POST .../exclusions`, `POST .../runs/{id}/utility`; the report adds `utility` and `exclusions`. Utility results are saved under `var/data_generation/reports/<project>/<generator>/<execution>.json`.
- Image datasets get none of the three (the Report tab hides utility and spot checks for them); `fidelity` applies to tabular and time-series generators only. Text generators have no fidelity check yet.
- The utility model uses at most 50,000 rows per side; the closest-row distances use up to 2,000 sampled rows on each side against up to 10,000 real rows.
- Exclusions are keys of rows as written (numbers to 9 significant digits), so a row regenerated with another seed is a different row.
- Not built: a real-vs-real+synthetic comparison *between two runs* in the Runs tab (the utility panel compares the three models of one run), and the exclusion count with "Clear" in the editor header (the Report tab shows the count; clearing is `POST .../exclusions` with `remove`).

**Tests:** fidelity metrics on known distributions (same distribution scores high, shifted scores low, copies found); row keys equal across CSV, JSONL and Parquet round trips; exclusions dropped in a run; utility on a separable synthetic set beats chance and returns the three models; the routes (sample, exclusions with conflict, utility, report).

### 8.13 Phase 4a: tables learned from a real table (as built)

Phase 4 is split: 4a is the fitted tabular generator below; 4b (diffusion images, TTS, VLM captions as GPU units) waits for a choice of models, licences and dependencies.

**Kind `tabular.fitted`** (`kinds/fitted_table.py`). Settings: `dataset_id` (a project table, `optionsFrom: datasets`), `method`, `columns` (empty = all), and for the TVAE `epochs`, `batch_size`, `hidden_dim`, `latent_dim`, `learning_rate`; `max_train_rows` (default 50,000, a seeded sample above that). Two new flags on `GeneratorKind`: `reference = "rows"` (the generator step loads the table into `GenerationContext.reference_rows` before the run, as it does for fidelity and decontamination) and `fits_model` (previews stay at 20 rows and get the longer time limit, but there is no cost, secret or estimate UI: `calls_model` stays for paid model calls).

**Methods** (`tabular_synthesis.py`, numpy, scipy and the installed PyTorch; no new dependency):

- **Gaussian copula:** every numeric column keeps its own distribution (sampled by quantile from the real values); categories take a random point inside their share of the unit interval; one correlation matrix of the normal scores (kept positive definite) carries the dependence between columns. Seconds on CPU.
- **TVAE:** numeric columns standardised, categories one-hot, a small encoder and decoder (`hidden_dim`, `latent_dim`), squared error plus cross-entropy per category block plus the KL term; rows come from decoding draws of the prior and categories are sampled from the decoder's probabilities. Runs on the GPU when torch finds one. It checks pause and stop each epoch and reports progress.
- **Column typing** (`plan_columns`): numeric when 95% of values parse as numbers, except whole numbers with at most 10 distinct values (flags, ratings), which are categories; a non-numeric column with more than 200 distinct values, or almost every value different, or long texts is an id or free text and is skipped (listed in the report). Whole-number columns come back as integers, values stay inside the real min and max, and the real share of missing values is kept (the default `validity` verifier then drops those rows and counts them).
- **CTGAN** (`ctgan.py`, Xu et al. 2019; built 2026-12-23, branch `feat/ctgan`): each numeric column is fitted with a Bayesian Gaussian mixture (at most 10 modes, a Dirichlet-process prior, modes under 0.5% weight dropped) and a value becomes the one-hot of a mode drawn from its posterior plus its offset from that mode in units of 4 standard deviations; categories are one-hot. Each step conditions the generator on a category picked by log frequency (so rare ones are learned) and gives the discriminator real rows with that category (training-by-sampling); the generator (two residual blocks, tanh for offsets, Gumbel-softmax for one-hots) also pays a cross-entropy for not producing the asked-for category, and the discriminator judges `pac` = 10 rows together (PacGAN) with the Wasserstein loss and a gradient penalty. Adam at 2e-4, betas (0.5, 0.9). New rows are drawn under conditions with the real category frequencies. It shares Epochs, Batch size, Hidden units (both networks) and Latent size (the noise) with the TVAE; it records the generator and discriminator losses. On the test table of a value whose mode depends on the category, 150 epochs learn every category's mode, a 5% one included; against the `ctgan` package at the same sizes it reaches a similar correlation on the TVAE test table (0.39 against 0.44 after 300 epochs).
- A preview fits on at most 3,000 rows and 15 epochs.

**Provenance and checks.** Rows are `variant="synthetic"` as for every kind. The fit's details (method, rows learned, columns, skipped columns, epochs, loss, device) are in `metrics.generation.fitted`, shown in the preview and the report. A fitted generator can resemble real rows, so the kind's description points to the `fidelity` verifier (phase 3), which compares with the same table and drops copies.

**Differences from §4.** The Gaussian copula, TVAE and CTGAN are written here instead of using `ctgan` or `sdv`: those packages and their `rdt` dependency are under the Business Source License 1.1, which restricts production use. Column lookups for a pipeline read a sample of the table, so a skipped id column is recognised by its share of distinct values.

### 8.14 UI leftovers of phases 1 and 3 (as built)

- **Producer record.** A build writes `produced_by.kind` (`data_generator` for a generator run, `data_pipeline` otherwise) and `produced_by.synthetic_rows` (rows with `variant = "synthetic"`). Datasets built before this have neither (shown as before: "built by", no share).
- **Datasets.** The list subtitle and the explorer header read "generated by <name>" with a link to `/data-generators/<id>` and, when the build recorded any, "N synthetic (P%)"; the statistics lineage line uses the same words.
- **Editor.** Leaving with unsaved edits asks first (`hooks/useUnsavedGuard.js`: `beforeunload` plus a capture-phase click check on in-app links, because the app uses `BrowserRouter`, which has no blocker; Back and Forward are not intercepted). An "Excluded rows" section shows the count with a Clear button (`POST /exclusions` with `remove` and no keys, which saves a new revision).
- **Runs tab.** Two finished runs can be compared: the reports' utility results side by side with the change per model; the runs must have been scored on the same dataset, target and metric.
- **Not done:** a synthetic filter in the explorer (rows keep no `variant` once written; only the mark column does).


### 8.15 Phase 4b: images from prompts (as built)

**Kind `image.diffusion`** (`kinds/diffusion.py`). A text-to-image diffusion model (`diffusers`, `AutoPipelineForText2Image`) draws each image from one class's prompt; the class's label is the image's label, and classes take turns so they come out balanced. Settings: `model` (a Hugging Face Hub repository `org/name`; default `stabilityai/sd-turbo`), `prompts` (rows of label and prompt), `negative_prompt` (used only with guidance above 1), `steps` (default 1), `guidance_scale` (default 0, as Turbo models need), `image_size` (a multiple of 8, default 512), `batch_size` (default 4) and `label_column`. Images are written as `<label>/<index>.png` in the work folder, as for procedural shapes.

- **Model and licence.** SD-Turbo is the default: one step, about 512 px. SDXL-Turbo works by naming it. Both are under the Stability AI Community Licence, so the kind carries a `warning` asking the user to check the licence before training a product on the images.
- **Dependency.** `diffusers` comes with the `datagen` plugin (first the backend's `diffusion` extra); without it the kind is listed as unavailable with that note. CI installs the extra.
- **Device.** The pipeline runs on the GPU in half precision when torch finds one, else on the CPU in full precision (slow). The device is in the run's metrics. The model is loaded once per run and not kept between runs, so a worker does not hold GPU memory while idle. The run checks pause and stop between batches and reports progress per batch; the seed fixes the images (a CPU generator seeded with the run's seed plus the batch offset).
- **Previews.** `calls_model` is set, so a preview draws at most 20 images and gets the longer time limit. There is no cost estimate: the cost is GPU time, not money.
- **Tests** load a tiny random Stable Diffusion pipeline saved to a folder (no download) through the same `load_pipeline`, and drive the batching, labels and seeds with a fake pipeline (`GenerationContext.model_loader`).

**Differences from §4.** The model is a Hub repository only: a local folder would need the stage-input path check, which generation settings do not have yet. Generation runs where the generator step runs; scheduling it on a GPU compute unit (D23) is a follow-up.

### 8.16 Phase 4b: captions from a vision-language model (as built)

Captions are a data-pipeline step, not a generator kind: a generator makes rows from nothing, while captioning adds a
column to images that exist (generated, scraped or uploaded). Images from any image generator, image folder or the
scraper can then go through one pipeline: image source or generator step → `caption_images` → `write_dataset` with the
`image_text` format.

- **Step `caption_images`** (`data_pipelines/steps/caption.py`, image rows): `model` (a Hub repository, default
  `HuggingFaceTB/SmolVLM-256M-Instruct`, or an absolute model folder checked like any stage input), `prompt` (the
  VLM trainer's default question), `column` (`caption`), `keep_existing` (rows with a caption keep it), `max_new_tokens`
  and `batch_size`. It loads the model once per run with `vlm_runtime.load` (GPU when there is one) and captions with
  `vlm_runtime.caption_images`, the code the trained VLM's server uses. It checks pause and stop between batches and
  reports progress. No new dependency: transformers is already installed.
- **Previews** caption the first 4 images and say so, and a pipeline with a step that has `StepDef.runs_model` gets the
  longer preview time limit (180 s), as generators that call a model do.
- **Output format `image_text`** (`write_dataset`): `images/<name>` plus `manifest.jsonl` with `image`, `caption` and the
  row's other values; the dataset store recognises it as an `image_text` dataset (D24 §3). It refuses rows without an
  image or a caption, naming the Caption images step. A generator's own output stays an image folder or a table.

### 8.17 Phase 4b: speech from text (as built)

**Kind `audio.speech`** (`kinds/speech.py`, modality audio, output `audio_folder`). A text-to-speech model reads each
class's sentences aloud: classes take turns so they come out balanced, the class's label is the clip's label and the
sentence is its transcript. Settings: `sentences` (rows of label and text), `voices` (CMU ARCTIC speakers `slt`, `clb`,
`bdl`, `rms`, `jmk`, `awb`, `ksp`; clips cycle through them), `model` (default `microsoft/speecht5_tts`), `vocoder`
(default `microsoft/speecht5_hifigan`), `text_column` (`transcript`) and `label_column`. Each clip is a 16 kHz mono
16-bit WAV written with the standard library; the row carries `label`, `transcript` and `voice`.

- **Model and licence.** SpeechT5 (MIT) with the HiFi-GAN vocoder (MIT) and the CMU ARCTIC x-vectors
  (`Matthijs/cmu-arctic-xvectors`, MIT), read with `numpy.load(allow_pickle=False)`. Each clip takes a random x-vector
  of its voice, seeded by the run, so clips of one voice differ a little. Kokoro-82M was the first choice but its English
  front end needs `misaki[en]`, which pulls in a GPL-3 phonemizer and the system `espeak-ng`; SpeechT5 needs neither and no
  new dependency (transformers and sentencepiece are installed).
- **Device.** GPU when torch finds one, else CPU (about real time for short sentences); the device and the seconds of
  audio are in the run's metrics. Pause and stop are checked between clips; the model is loaded once per run.
- **Rows carry audio.** `Row.audio` is the clip's path, kept by every step that rebuilds rows (as `Row.image` is). The
  preview copies each clip next to the sample (`audio_file`) and the preview pane plays it. The verifiers `validity`
  and `dedup` see the clip; dedup hashes its bytes.
- **Output formats.** `audio_folder`: `<label>/<name>.wav` plus `manifest.csv` (the `audio` modality's layout and the
  dataset store's `audio_folder` kind). `audio_text`: `audio/<name>.wav` plus `manifest.jsonl` with `audio` and
  `transcript` (D24 §3's audio-text layout). Both refuse rows without a clip; `audio_text` also refuses rows without a
  transcript. Tables written from speech rows get an `audio` column with the copied file's path.
- **Tests** build a tiny random SpeechT5 and vocoder offline (a character sentencepiece tokenizer, no download) through
  the same `load_speech_model`, and drive labels, voices and seeds with a fake model.

**Differences from §4.** No ASR round-trip check yet (§3's model-based checks); the model is a Hub repository only, as
for diffusion.

### 8.18 Text leftovers of phases 2 and 3 (as built)

- **Examples from a dataset.** `text.llm` has `examples_dataset_id`. The step loads that dataset before the run (the kind declares `reference = "rows"` and `reference_field = "examples_dataset_id"`, so the generic reference loading in the generator step names the field). A seeded sample of at most 2,000 rows joins the settings' own examples; rows are read by the Text and Label columns (classification) or the Prompt and Response columns (instruction). With a dataset behind it, a classification request shows examples of its cell's label when the pool has enough of them. Runs without a dataset pick examples exactly as before.
- **Paraphrase** is a third `task` of `text.llm` rather than a kind of its own: it shares every connection, cost and cache setting, and a separate kind would have duplicated them. Each request takes `rows_per_request // copies_per_row` source texts (a seeded order over at most 2,000 rows of the dataset), numbers them, and asks for `copies_per_row` rewrites of each as `{"source": n, "text": "..."}`; a row keeps the label of its source and a source number outside the request is a rejected row. Topics are not used.
- **Text fidelity** is the verifier `text_fidelity` (modality text): TF-IDF word and bigram vectors fitted on the real texts (no download), the cosine similarity of each generated text to its nearest real text, the same for real texts held out of the comparison (the yardstick: a generator as good as the real data is no closer than they are), length and the share of generated words the real texts use. It drops exact copies (ignoring case and spacing) and, with `max_similarity`, texts at least that similar. The report shows it in a panel under the table fidelity panel. Embedding distance is still open.

## 9. Frontend design

### 9.1 Navigation and routes

- `navigation/sections.js`, Data section: add `{ id: 'data-generators', label: 'Generators', icon: 'generators', path: '/data-generators' }` after Sources (Datasets, Data Pipeline, Sources, **Generators**, Labeling). Add a `generators` icon in `components/ui/designIcons`.
- `App.jsx`: routes `/data-generators` (list) and `/data-generators/:id` (editor). `navigation/objectRoutes.js` adds the back-link pattern `/data-generators/:id` → `/data-generators`, labelled "Generators".
- The command palette gets "New data generator".

### 9.2 Files

```
frontend/src/pages/DataGenerators/
  api.js                  every call in §8.7 (apiService.request), as DataPipelines/api.js does
  generatorDocument.js    pure helpers: defaults from a kind spec, default verifier chain, move/add/remove a verifier,
                          dirty check; unit-tested
  index.jsx               list screen
  NewGeneratorDialog.jsx  modality, then kind, then name
  Editor.jsx              editor screen (state, save, conflict handling, layout)
  SettingsPanel.jsx       kind settings (SchemaFields), Advanced, seed, output
  VerifierChain.jsx       the ordered verifier list
  PreviewTab.jsx          funnel and samples (reuses DataPipelines/PreviewPane)
  RunsTab.jsx             runs of this generator, with pause/resume/stop
  ReportTab.jsx           report of the selected run
  GenerateDialog.jsx      rows, dataset name, cost cap
```

Kinds, fields, options, defaults, limits and verifiers all come from `GET /data-generators/kinds` and `/verifiers`. The frontend hardcodes no generator field (the backend-driven UI rule).

### 9.3 List screen (`/data-generators`)

```
┌ Generators ─────────────────────────────────────────── [Modality ▾] [Search] [+ New generator] ┐
│ Name               Modality   Kind                     Rev  Last run                   Kept   │
│ churn-synthetic    Tabular    Classification table     r3   ● Done · 10,000 rows · 2h  92%  ⋯ │
│ support-intents    Text       LLM instructions         r7   ◐ Running 41%                —    ⋯ │
│ shapes-demo        Image      Procedural shapes        r1   Never run                  —    ⋯ │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
```

- A `Panel` and `Table`, laid out like `DataPipelines/index.jsx`. Clicking a row opens the editor. The `⋯` menu has Rename, Duplicate (GET, then POST with "copy of"), Generate… and Delete.
- Delete goes through `runGuardedDelete`, so a 409 shows which data pipelines use the generator and offers to force.
- The "Last run" link opens the run page; the dataset link opens `/datasets/:id`. While any run is active, the list polls every 5 s.
- The empty state explains generators and offers "New generator".
- Actions are wrapped in `<Can action="write">`.

### 9.4 New generator dialog

A `FormDialog` with three steps (`Stepper`):
1. **Modality:** `ChoiceCard`s built from the kinds, grouped by `modality`. A modality with no available kind shows "Coming soon".
2. **Kind:** cards with name and description. Unavailable kinds are disabled with their `disabled_note`.
3. **Name:** defaults to `<kind>-<n>`.

Create sends `POST /data-generators` with a document from `generatorDocument.defaults(kindSpec, verifierSpecs)`, then navigates to the editor.

### 9.5 Editor (`/data-generators/:id`)

```
┌ ← Generators   churn-synthetic   Tabular · Classification table · r3   [unsaved]   [Save] [Preview] [Generate…] ┐
├──────────────────────────────────────┬──────────────────────────────────────────────────────────────────────────┤
│ SETTINGS                             │ [Preview] [Runs] [Report]                                                │
│  Features            [ 8   ]         │                                                                          │
│  Informative         [ 4   ]         │  Generated 20 → kept 17   duplicate 2 · out_of_range:age 1               │
│  Classes             [ 3   ]         │  ┌──────────────────────────────────────────────────────────────────┐   │
│  Class separation    [ 1.0 ]         │  │ f0     f1     f2   …  label   _synthetic                         │   │
│  ▸ Advanced                          │  │ 0.41  -1.20   …       1       r3 · seed 42 · #0                  │   │
│  Seed                [ 42 ] [↻]      │  │ …                                                                │   │
│ OUTPUT                               │  └──────────────────────────────────────────────────────────────────┘   │
│  Dataset name   [churn-synthetic]    │  Column stats (histograms, label balance)                                │
│  Format         [CSV ▾]              │  ⚠ diagnostics                                                           │
│  Default rows   [10000]              │  Estimate: 10,000 rows ≈ 3 s                                             │
│ VERIFIERS                 [+ Add ▾]  │                                                                          │
│  1 Validity            ▸  ↑ ↓ ✕      │                                                                          │
│  2 Duplicates (exact)  ▸  ↑ ↓ ✕      │                                                                          │
│  3 Label balance ≤60%  ▸  ↑ ↓ ✕      │                                                                          │
│ USED BY: data pipeline "churn-prep"  │                                                                          │
└──────────────────────────────────────┴──────────────────────────────────────────────────────────────────────────┘
```

- **Left pane (about 340 px):** `SettingsPanel` renders the kind's `fields` with `SchemaFields`, and `advanced_fields` under a collapsed "Advanced". The seed has a re-roll button. `VerifierChain` lists the steps: each row expands to its own `SchemaFields`, can move up or down or be removed, and "Add" offers only verifiers for this modality. "Used by" lists the data pipelines from `used_by`, with links.
- **Preview tab:** "Preview" sends the edited document (`POST .../previews`). The funnel line shows generated → kept, with drop reasons as `Tag`s. Samples and column stats reuse `DataPipelines/PreviewPane` (same response shapes). Images show as a grid through `ApiImage`; text shows as rows with a length column. Diagnostics show as `Callout`s, and the estimate as a line. LLM kinds show tokens and cost.
- **Runs tab:** one row per run: status dot and progress bar, revision, rows requested / generated / kept, dataset version link, cost, started and duration. Pause, Resume and Stop use the existing run-action calls. The tab polls every 3 s while a run is active.
- **Report tab:** pick a run (latest by default). `StatTile`s for generated, kept, dropped and duplicates; `HorizontalBars` of drops by reason; `DistributionBars` of labels; and, in phase 3, the fidelity table, TSTR and the spot-check grid.
- **Save** sends `PUT` with `base_revision`. On 409 an `ActionNotice` says "Changed elsewhere (now rN)" with Reload. Leaving with unsaved edits asks for confirmation.
- **Generate…** is disabled while there are unsaved edits ("Save first: a run uses a saved revision"). `GenerateDialog` asks for rows (default `output.default_rows`, limit `limits.max_rows`), the dataset name, and a cost cap for LLM kinds; it shows the estimate. Submitting switches to the Runs tab.
- Field errors from a 400 (`field`) are shown on the field, as in the data-pipeline inspector.

### 9.6 Data pipeline editor

- The `generator` step appears in the step palette under Source on its own (it comes from `GET /data-pipelines/steps`).
- `DataPipelines/Editor.jsx`: `optionsFor` adds `generator_id` → the project's generators (`name · modality · rN`). When a generator is picked, `revision` is set to its current revision.
- `renderField` for `revision` shows "r3 (latest r5) [Use latest]" and an "Open generator" link.
- The node summary on the graph shows `<generator name> · r3 · 10,000 rows`.

### 9.7 Other screens

- **Datasets list:** a dataset written by a generator shows a `SourceBadge` "Generator: churn-synthetic" that links back.
- **Dataset explorer:** shows "Synthetic: 100%" (or the share) and lets the user filter on `_synthetic`.

### 9.8 Frontend tests

- Vitest: `generatorDocument.js` (defaults from a spec, verifier moves, dirty check), the `sections.js` entry, and `objectRoutes` back-link.
- Component tests: the list renders from an `EXAMPLE` fixture; the editor disables Generate when dirty; a 409 on save shows Reload.
- Playwright (CLAUDE.md UI checks): create a tabular generator, preview, save, generate 1,000 rows, open the dataset, and use the generator in a data pipeline.
- `scripts/eslint_ratchet.py`, `npm test` and `npm run build` pass.

### 9.9 Flows

```
Create:   Generators → New → modality → kind → name → POST /data-generators → editor
Tune:     edit settings → Preview (POST .../previews, unsaved document) → read funnel and samples → Save (PUT, rN+1)
Run:      Generate… → POST .../runs → job DATA_GENERATION → generate → verify → dataset version + report → Runs tab
Use:      Data pipeline → add Source "Generator" → pick generator (pinned rN) → split (synthetic to train) → build
Train:    Pipeline canvas → data_pipeline stage (or the dataset directly) → training
```

## 10. Phases (one pull request each; lettered parts are commits)

1. **Generators screen with procedural kinds.**
   a. Contract in `api/planned/data_generators.py` with examples.
   b. Engine package: tabular (`make_*`, schema-driven), time series and procedural image kinds; `validity`, `dedup`, `balance`; provenance and report.
   c. Feature package, store kind `generator`, routes, previews, the `DATA_GENERATION` job and handler.
   d. Frontend list, new dialog, editor, preview, runs and report tabs.
   e. `generator` source step, dependents guard, split `synthetic_rows`, data-pipeline editor support.
   No new dependency.
2. **LLM text generation.** The three backends, taxonomy and few-shot prompts, secret names, cost cap, response cache; text verifiers (length, language, refusal, near-duplicate, decontamination); cost in the estimate and runs.
3. **Fidelity and utility reports.** KS, correlation, nearest-neighbour; TSTR and the real vs real+synthetic comparison in Runs; spot-check grid and exclusion list. Designed in §8.12.
4. **Heavy generators.** 4a: tables learned from a real table (Gaussian copula, TVAE; §8.13). 4b: diffusion images, TTS, VLM captions as GPU units; CTGAN (written here, §8.13); TTS with SpeechT5 (§8.17).
5. **Later:** simulators as container sources (BlenderProc), differential-privacy synthesisers (research, D11 §6).

## 11. Open questions (defaults in brackets)

1. Which modality first? [tabular, time series and procedural images in phase 1; text with LLMs in phase 2]
2. LLM backend: hosted API, local, or both? [all three behind one interface]
3. Is privacy a goal (synthetic copies of sensitive data), or only data scarcity? [scarcity; privacy only as a nearest-neighbour leak check]
4. May synthetic rows enter validation and test? [no; train only, with an override in the split step]
5. Does the `generator` step pin a revision or follow the latest? [pinned, with a "use latest" button]
