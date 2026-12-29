# D11: Data pipeline architecture

Purpose: define how Data Studio (spec module A) represents, ingests, transforms, validates, versions and feeds datasets of any modality into training.

Status: draft. As implemented 2026-12-18 (`feat/data-stages`): uploads through `/datasets` (`core/engines/datasets/store.py`: streamed to disk under `MAX_UPLOAD_MB`, zips unpacked safely, kind detected as table, text or image folder) with a Datasets page that hands a dataset to the builder (since the UI redesign, a list with a preview of the selected dataset: its files and first records from `GET /datasets/{id}/details`, which reuses the Artifacts tab's `artifact_files.describe`); a `huggingface` collection source reading rows through the Hub's dataset viewer API; a document-level test split in preprocessing (`test.jsonl`, used by evaluation only); preprocessing stats shown under the step in the Runs tab

Related: [01-audit.md](01-audit.md) (current state), [d06-high-level-architecture.md](d06-high-level-architecture.md), [d07-module-architecture.md](d07-module-architecture.md), [d10-visual-editor.md](d10-visual-editor.md) (shared editor framework), [d13-training-execution.md](d13-training-execution.md) (loaders consumed by training), [d16-storage-and-experiments.md](d16-storage-and-experiments.md) (versioning and lineage), [d17-security-and-isolation.md](d17-security-and-isolation.md), [d18-api-and-plugins.md](d18-api-and-plugins.md) (transform and connector plugins).

## 1. Starting point

What exists today (verified in code, see the audit):

| Piece | Where | What it does | Fate |
|---|---|---|---|
| Multi-source collector | `core/engines/data_collection/sources.py` (`SourceScraper`, `SCRAPER_CLASSES`: web, huggingface, and those plugins register, such as `modelwright-scrapers`), `collector.py`, `progress.py` | Concurrent, rate-limited (`PoliteHttpClient`) scraping with per-scraper pause/stop, quotas and a live tracker. Writes JSON documents. | Kept; becomes the **`scrape` connector type** (section 4.4). |
| Legacy scraper | `core/engines/data_collection/web_scraper.py`, `book_scraper.py`, `scraper_factory.py` | Older crawler that sent a browser-like User-Agent; never used by the live stage. | Deleted (ISS-0055). |
| Corpus I/O | `core/engines/ml/modalities/text/corpus.py` | Reads json/jsonl/parquet/csv/txt into a list of dicts, `train.jsonl` / `validation.jsonl` split files, `load_records` loads everything into memory. | Becomes the **text reader** behind the dataset abstraction; in-memory loading replaced by streaming. |
| Text preprocessing | `core/engines/ml/modalities/text/preprocess.py` | clean → filter (length, language, exact and MinHash/LSH near-dup) → enrich → chunk → split by document; writes `train.jsonl`, `validation.jsonl`, `stats.json`. | Decomposed into **text transform nodes** (section 5.3). |
| Upload | `POST /api/v1/preprocessing/upload` | Reads the whole upload into memory, writes it under `DATA_STORAGE_PATH/uploads`, starts preprocessing. | Replaced by resumable upload to the object store (section 4.1). |
| Stage graph | `core/pipeline/engine/` | DAG of stages, artifact auto-wiring by kind (`artifact_resolver.py`: `raw_data`, `clean_data`, `tokenizer`, `model`...), stage schemas served from `stage_catalog.py`. | Generalised into the **data pipeline graph** (section 5) and the workflow graph. |

Artifacts are currently **file paths** on a shared volume (the shared-memory compose file mounts `./data` and `./models` into the API and every worker for this reason). There is no dataset identity, schema, version or lineage beyond a path string.

## 2. Requirements distilled

1. One dataset abstraction for image, video, audio, text/documents, tabular, time-series, graph and 3D/point-cloud data, including multi-modal samples (image + caption, video + audio + transcript).
2. Datasets are immutable once versioned; every training run records the exact dataset version it read (reproducibility, spec G).
3. Datasets can be far larger than memory and than one machine's disk; loading must stream.
4. Data pipelines are a **separate graph type** from model graphs (spec constraint 5) but share the editor framework.
5. Every capability in spec A: upload, import, external storage, synthetic generation, annotation, cleaning, augmentation, splitting, visualisation, versioning, quality and leakage checks.
6. User-written transforms are arbitrary Python and therefore run in sandboxed workers (d17), never in the API process.

## 3. Dataset data model

### 3.1 Core concepts

```mermaid
classDiagram
  class Dataset {
    id
    project_id
    name
    modality_tags[]
  }
  class DatasetVersion {
    id
    dataset_id
    manifest_digest
    schema_digest
    parent_version_ids[]
    produced_by_run_id
    created_at
    stats_ref
  }
  class Schema {
    fields[]
    sample_key
    label_fields[]
    group_field
    time_field
  }
  class Manifest {
    shards[]
    split_index
  }
  class Blob {
    digest
    uri
    media_type
    size
  }
  Dataset "1" --> "*" DatasetVersion
  DatasetVersion --> Schema
  DatasetVersion --> Manifest
  Manifest --> "*" Blob
```

- **Dataset**: a named, project-scoped identity ("cats-vs-dogs", "sensor-logs").
- **DatasetVersion**: immutable; identified by the digest of its manifest. Rows live in Postgres; manifests and data live in the object store (d16).
- **Schema**: platform logical types, independent of storage. Each field has a logical type, an optional tensor shape (with symbolic dimensions, the same notation MGIR uses, see [d09-graph-ir.md](d09-graph-ir.md)) and a dtype. This is what lets Model Studio check that a dataset's `image` field (`[3, H, W] uint8`) is compatible with a model's input port before anything runs.
- Schema `fields[]` entries carry name, logical type, storage type, shape and dtype; Manifest `shards[]` entries carry URI, format, digest, sample count and byte size; `split_index` maps split names to row sets in the index table.
- **Manifest**: the list of shards (content-addressed files) plus split membership. A version's identity is the hash of the manifest, which in turn contains the hashes of all shards, so identical data always yields identical version ids (Merkle-style).
- **Blob**: content-addressed file (`sha256`), stored once and shared between versions.

### 3.2 Logical types

| Logical type | Storage representation | Notes |
|---|---|---|
| `scalar<int/float/bool/str>` | Arrow column | Tabular features, labels |
| `category<vocab>` | Arrow dictionary column | Class labels; vocab stored in schema |
| `text` | Arrow `large_string` | Documents, captions |
| `tensor<dtype, shape>` | Arrow fixed-shape tensor extension, or Zarr chunk ref | Embeddings, small arrays |
| `image` | Encoded bytes (JPEG/PNG/WebP) inline or blob ref, plus width/height | Decode at load time |
| `video` | Blob ref (MP4/WebM) plus fps, frame count, duration | Clip sampling at load time |
| `audio` | Encoded bytes or blob ref (FLAC/WAV/Opus) plus sample rate, channels | |
| `timeseries` | Arrow list or a long table (`series_id`, `timestamp`, values) | Long format preferred for Parquet |
| `graph` | Node table + edge table (+ optional feature tensors) | Converted to PyG `Data` at load time |
| `pointcloud` | `tensor<float32, [N, 3+C]>` with variable N, or blob ref (PLY/LAS/PCD) | |
| `mesh` / `volume` | Blob ref (OBJ/GLB) / Zarr array | |
| `bbox[]`, `mask`, `keypoints`, `span[]` | Arrow struct lists; masks as RLE or PNG blobs | Annotation types (section 8) |
| `document` | Blob ref (PDF/DOCX/HTML) + extracted text | Text extraction is a transform |

Multi-modal samples are simply rows with several fields. Graph datasets come in two shapes: many small graphs (one row per graph) and one large graph (node and edge tables plus split masks); the schema records which.

### 3.3 Storage formats

Decision: what physical formats back a dataset version.

| Option | Strengths | Weaknesses |
|---|---|---|
| **Parquet (Arrow)** | Universal, columnar, compressed, read by pandas/Polars/DuckDB/HF datasets/Ray Data; predicate pushdown | Poor random access to single rows; large binary blobs bloat row groups |
| **WebDataset (tar shards)** | Sequential streaming at disk/network line rate; trivial format; good for images/audio | No random access, no columnar queries, metadata edits rewrite shards |
| **Lance** | Columnar with fast random access and versioning built in, stores blobs well, vector index for embeddings | Younger ecosystem; fewer readers outside Lance/LanceDB; format still evolving (verify stability before committing, as of 2026) |
| **MosaicML Streaming (MDS)** | Deterministic, resumable, shuffled streaming from object storage; elastic across ranks | Its own format; tighter coupling to one library |
| **Zarr (v3)** | Chunked N-d arrays, cloud native, parallel writes | Not a record format; only for arrays |
| **HDF5** | Mature for arrays | Poor object-store fit, single-writer, awkward with multiprocessing |
| **Raw files + index** | Zero conversion on import | Millions of small objects kill object-store throughput |

Recommendation (**Straightforward** to adopt, **Substantial engineering** to make uniform):

- **Canonical metadata and small fields: Parquet.** Every version has at least one Parquet "index" table with one row per sample: sample key, split, labels, scalar features, small fields, and references to blobs. This is what profiling, filtering, splitting and leakage checks operate on, using DuckDB or Polars.
- **Media payloads: blobs referenced from the index**, packed for training into **WebDataset-style tar shards** (or MDS) as a *materialisation* of a version, built on demand and cached by `(version digest, shard spec)`. The index stays the source of truth.
- **Large arrays (volumes, long sensor streams, embeddings matrices): Zarr**, referenced from the index.
- **Lance**: treat as an optional backend behind the same abstraction, worth a spike for random-access-heavy workloads (annotation browsing, embedding search). Do not make it canonical until its stability is checked.

The point is that the logical model (index + blobs + schema) is fixed and physical layouts are swappable materialisations.

### 3.4 Loading into PyTorch

| Mode | When | Mechanism |
|---|---|---|
| Map-style (`torch.utils.data.Dataset`) | Fits on local disk; random access needed; small and medium datasets | Index Parquet in memory (Arrow), blobs read lazily from a local cache |
| Iterable / streaming | Larger than local disk; multi-node; object storage | WebDataset or MDS shards streamed from S3/MinIO; shard-level shuffle plus a shuffle buffer; per-rank, per-worker shard assignment |
| Ray Data | Preprocessing heavier than the GPU can absorb, CPU/GPU pipelines across a cluster | `ray.data` read of Parquet/shards, map batches on CPU nodes, stream to Ray Train workers (fits the baseline's Ray Train choice, [d14](d14-distributed-orchestration.md)) |
| NVIDIA DALI | Image/video decode is the bottleneck on GPU nodes | GPU decode and augmentation; optional, opt-in per pipeline |

The platform ships a `platform_data` library (inside the training image) exposing:

```python
from platform_data import open_dataset

ds = open_dataset("project/cats-vs-dogs@v7", split="train",
                  fields=["image", "label"], mode="auto")   # map | stream | ray | auto
loader = ds.torch_loader(batch_size=64, num_workers=8, shuffle=True, seed=1234,
                         transform=pipeline_transform)       # compiled from the data graph's "online" part
```

`mode="auto"` picks map-style when the version's total size is below a local-cache threshold, streaming otherwise. Sharding across DDP ranks and DataLoader workers is done by the library (rank and worker id select disjoint shards), and the loader state (epoch, shard cursor) is checkpointable so that resumption after a failure ([d15](d15-scheduling-and-recovery.md)) does not replay or skip samples. Deterministic, resumable streaming is **Substantial engineering**; using MDS or the newer `torchdata` stateful loaders reduces it (torchdata's API changed substantially in 2024–2025, when DataPipes were deprecated; check current status before choosing).

Video and audio decoding: prefer `torchcodec` for video (torchvision's video decoding is being deprecated in its favour; verify as of 2026), `torchaudio`/`soundfile` for audio, PyAV as a fallback. Graph datasets load into PyTorch Geometric objects; point clouds into padded tensors or PyG batches.

## 4. Ingestion

All ingestion goes through one **connector** interface (a plugin kind in [d18](d18-api-and-plugins.md)):

```python
class Connector(Protocol):
    kind: str                                   # "upload", "hf_hub", "s3", "scrape", ...
    def describe(self, params) -> SourceInfo: ...         # size, file count, inferred schema (preview)
    def list(self, params) -> Iterator[SourceItem]: ...   # paged listing
    def read(self, item) -> Iterator[Record | Blob]: ...  # streamed records or files
    def credentials_scope(self, params) -> Scope: ...     # what secret it needs (d17)
```

An ingestion produces a new DatasetVersion via a `source` node. "Import" means copy into the platform's object store (reproducible). "Link" means reference external data in place: cheaper, but the platform then records an ETag/version-id snapshot per object and warns that the version is reproducible only as long as the source keeps those objects.

### 4.1 Upload — Straightforward

- Browser → presigned multipart upload to S3/MinIO (resumable; no bytes through the API process, unlike today's `UploadFile.read()` into memory).
- Accept archives (zip/tar) and folder uploads; infer layout: `class_name/*.jpg` (ImageFolder), CSV/Parquet tables, COCO/YOLO/VOC annotation files, audio folders, JSONL.
- Schema inference on a sample, then the user confirms the schema in a preview.
- CLI/SDK upload for large local datasets (`platform data push ./folder`).

### 4.2 Public repositories — Straightforward per source, Substantial engineering in aggregate

| Source | Mechanism | Notes |
|---|---|---|
| Hugging Face Hub | `datasets` (already a dependency, `datasets==4.8.4`) and `huggingface_hub` | Supports streaming; dataset cards give licence; gated datasets need a user token (secret). Script-based datasets execute remote code: disallow or run only in the sandbox. |
| Kaggle | `kaggle` / `kagglehub` client | Needs user API token; licence per dataset; competition data has rules |
| torchvision / torchaudio / torchtext datasets | Their dataset classes inside an ingestion job | torchtext is no longer maintained; only pull torchvision/torchaudio datasets |
| OpenML | `openml` Python package | Tabular; gives task definitions and splits which can be imported as split specs |
| PyG / OGB | Their dataset classes | Graph benchmarks |
| Generic URL | HTTP(S) download with checksum | |

Every import records source, revision/commit, licence string and retrieval time in the version's provenance.

### 4.3 External storage — Straightforward

Use **fsspec** (`s3fs`, `gcsfs`, `adlfs`, HTTP) behind the connector. Credentials are project-scoped secrets resolved at job start (d17), never stored in pipeline JSON. Supports listing with glob, object version pinning (S3 version ids, GCS generations) for "link" mode, and incremental re-import (only new objects since last version).

### 4.3.1 Built: Hugging Face import and storage connections (2026-12-19)

`core/features/data_sources/` (routes `/data-sources`, d21 "DataSources"; tables `storage_connections` and `dataset_imports` of
D22 §3.2, revision 0014) builds the first connector without the full `Connector` protocol:

- **Providers** are a static catalog. Only what is built is `available`: the Hugging Face Hub, and S3 and local folders
  as storage kinds whose connections can be checked. Kaggle, Zenodo and Google Cloud Storage are listed `coming_soon`.
- **Hub search, filters and details** proxy the Hub's public APIs (`/api/datasets`, `/api/models`, and the dataset
  viewer's `/info`, `/size`, `/parquet`) through `PoliteHttpClient` (public addresses only, timeouts, 2 requests a
  second). Nothing is cached. The assessment comes from the licence and the gated flag. Filter chips are suggested when
  the project already holds data of their modality.
- **Import** is a background job. It downloads the Parquet files the dataset viewer lists for one config and the chosen
  splits (never a loading script, so no remote code runs), checks the upload size cap before and during the download,
  and stores `<name>/<split>/<file>.parquet` with `DatasetStore.create`: a new table dataset, or the next version of
  the dataset named in the request. Files with an `Image` column become an image folder instead
  (`<class>/<split>-<n>.<ext>` and `manifest.csv`; classes from the `ClassLabel` names), which the image trainer,
  labeling and data pipelines read. Gated or private datasets name a project secret holding a Hugging Face token
  (`token_secret`); datasets without a Parquet conversion fail with what to do (ISS-0199). The import job can be
  stopped from the Jobs screen; an import interrupted by a restart is marked failed (ISS-0151). The provenance (`imported_from`) and a `dataset_imports` row record it, and the
  search marks the results the project has imported.
- **Connections** name a URI, an access mode and an optional secret (`ACCESS_KEY_ID:SECRET_ACCESS_KEY`, read through
  the secret store, which logs the read). Each one is checked when the list is read: S3 with `HeadBucket` on the
  artifact store's endpoint, local folders with access checks. There is no route to add one yet (ISS-0148).

Limits: ISS-0148 to ISS-0153.

### 4.4 Scrapers become a connector

The current `SourceScraper` classes already have the right shape (search, fetch, quota, progress). Wrap `Collector` as `ScrapeConnector`:

- Parameters stay those in `DataCollectionConfig` (topic, sources, limit, depth, rate limit, concurrency).
- Output changes from a JSON file of `Document`s to a text-modality DatasetVersion (`text`, `url`, `title`, `source`, `retrieved_at`, `licence_hint`).
- The live tracker (`CollectionTracker`) becomes the connector's progress stream on the run event channel.
- The `web` scraper already checks robots.txt (`WebScraper` in `sources.py` uses `urllib.robotparser` with the platform User-Agent); API-based scrapers (Wikipedia, arXiv, Gutendex, Open Library) rely on rate limits instead. The legacy `web_scraper.py`, which spoofed a browser User-Agent and did not check robots.txt, has been deleted (ISS-0055).
- Image/audio scraping is out of scope initially (licensing risk); see d17.

## 5. Data pipeline graph

### 5.1 Graph type

A **data graph** is a DAG whose edges carry *datasets* (typed by schema), not tensors. It is a different graph type from MGIR model graphs (spec constraint 5), stored as its own versioned JSON document, rendered in the shared xyflow/ELK editor ([d10](d10-visual-editor.md)). The current stage pipeline becomes the **workflow graph** one level up, where a whole data graph is one node (`build_dataset`) feeding `train`, `evaluate`, `deploy`.

```mermaid
flowchart LR
  subgraph WF["Workflow graph: today's stage pipeline, generalised"]
    D["build_dataset: data graph v3"] --> T["train: model graph + recipe"] --> E["evaluate"] --> P["deploy"]
  end
  subgraph DG["Data graph v3"]
    S1["source: S3 images"] --> J["join on key"]
    S2["source: labels.csv"] --> J
    J --> F["filter: width at least 64"]
    F --> V1["validate: schema + dup check"]
    V1 --> SP["split: stratified 80/10/10 by label, grouped by patient_id"]
    SP --> A["augment: train only, online"]
    SP --> K["sink: dataset version"]
  end
```

### 5.2 Node types

| Node type | Inputs → outputs | Examples | Execution |
|---|---|---|---|
| `source` | none → dataset | upload, HF Hub, S3, scrape, existing version, synthetic generator | Offline |
| `transform` | dataset → dataset | resize, decode, resample audio, tokenise, normalise text, extract PDF text, feature engineering, join, map (custom Python) | Offline or online |
| `filter` | dataset → dataset | predicate (SQL/expression), length, language, dedup, quality score threshold | Offline |
| `augment` | dataset → dataset | albumentations/torchvision v2, audiomentations, nlpaug, mixup | **Online by default** (applied per batch at load time) |
| `split` | dataset → dataset with split column | random, stratified, group, time | Offline |
| `label` | dataset → dataset | annotation task (human), model-assisted pre-label, weak supervision | Offline, may block on humans |
| `validate` | dataset → dataset + report | schema, expectations, leakage, duplicates | Offline; can fail the run or warn |
| `sink` | dataset → DatasetVersion | commit version, materialise shards, export to Parquet/HF/COCO | Offline |
| `custom` | any | user Python function (sandboxed) | Either |

Each node type is defined by a plugin manifest (params JSON schema, ports with schema constraints, UI hints), exactly like model components ([d18](d18-api-and-plugins.md)). Nodes also declare a **schema rule**: a function from input schemas and parameters to output schema, so the editor can show the schema on every edge and catch errors (for example "stratified split requires a `category` label field") before execution. This mirrors shape inference in MGIR but on dataset schemas, which is **Straightforward**.

### 5.3 Execution semantics

- **Lazy**: the graph compiles to a plan; nothing runs until a sink, a preview or a training job asks for data.
- **Offline vs online**: offline nodes are materialised into a version; online nodes (augmentations, cheap per-sample transforms) are compiled into a picklable transform callable that runs inside DataLoader workers. The split between them is explicit (a node flag with a sensible default) so users understand what is stored.
- **Caching by content hash**: each node's output key is `hash(node type + version, params, custom code digest, input keys)`. Equal keys reuse cached outputs, so editing a downstream node re-runs only that node. Non-deterministic nodes (random augmentation, generators) include their seed in the key.
- **Preview on sample**: the editor runs the graph on a deterministic sample (default 64 rows, stratified by label where possible) in a sandboxed preview worker and shows per-node output (thumbnails, waveforms, text, tables). Preview never commits a version.
- **Engines**: small data runs in one worker with Polars/DuckDB/Arrow; large data compiles to Ray Data (`map_batches`, `filter`, `repartition`). The node implementations are written against a batch API (Arrow record batches in, out) so that both engines call the same code. **Substantial engineering**.
- **Runs**: executing a data graph is a run like any other (d13/d15): it has logs, progress, retries, and lineage (`DatasetVersion.produced_by_run_id`).

### 5.4 Migrating today's text pipeline

`preprocess.py` already is a chain of steps; each becomes a node with the same defaults, so the current "Preprocessing" stage becomes a saved data graph template:

| Current step (`preprocess.py`) | Node |
|---|---|
| `clean_text` (unicode, control chars, URLs/emails, citations, boilerplate) | `transform: text_clean` |
| `looks_like_language` + min/max length | `filter: text_language`, `filter: length` |
| exact dedup + MinHash/LSH (`_minhash`, banding) | `filter: dedup` (exact, near; modality-generic interface, MinHash implementation for text) |
| `keywords`, `entities` | `transform: text_enrich` |
| `chunk_words` | `transform: chunk` (one-to-many) |
| split by document | `split: group` (group = document id) |
| `train.jsonl`, `validation.jsonl`, `stats.json` | `sink` (Parquet index) + `profile` report |

`corpus.load_records` becomes the text reader for "existing file" sources; the LM trainer reads via `open_dataset` with `fields=["text"]`. For compatibility the sink can still export `train.jsonl`/`validation.jsonl`, so the existing `TrainingHandler` keeps working during migration. Tokenisation stays a separate step (it produces a tokenizer artifact, not a dataset), but a `tokenize` transform is added for pre-tokenised datasets.

### 5.5 What is built (2026-12-19)

The first slice of the data graph backs the DataPipeline screen (d21 "DataPipeline"). Package `core/features/data_pipelines/`:

| Module | Responsibility |
|---|---|
| `frameworks.py`, `runners.py`, `pandas_bridge.py`, `native_bridge.py` | The document's `framework`, a registry (`frameworks.FRAMEWORKS`, `GET /data-pipelines/frameworks`): built in are `python` (default) and `pandas`; plugins of kind `data_framework` add others (`plugins/modelwright-polars`, `plugins/modelwright-spark`; ISS-0358, ISS-0554). `engine._execute` asks the framework's runner for the step's version; steps without one, and sources, use the row engine, and `finish` runs when the graph's run ends. pandas gets a frame with a positional index (`run_pandas`). A plugin framework gets a typed frame with a position column (`native_bridge.POS`), its step versions return a `NativeResult` (frame, warnings, renames, filled cells), and `native_bridge.result_rows` maps the result back to the input rows, restoring cells a step left alone. Spark runs on the preprocessing engine's session (`SPARK_MASTER_URL`, `SPARK_CONF`); rows pass through the driver between steps, except in a build of a document with `fuse` on: `engine._chains` groups each run of consecutive steps the framework can fuse (`DataFramework.fuses`; each fed only by the one before), and `run_chain` runs it as one plan (Spark: `bridge.run_chain`, one frame in and one collect; `SRC` keeps each row's source position and `POS` is renumbered after a sort, so order-sensitive steps match). The steps before the last of a run have no row counts (`NodeRun.fused`). Fill missing values is not fused. Previews never fuse (ISS-0559). |
| `codegen/` | The Code view (`POST /data-pipelines/code`): `script.write_script` writes the document, as edited, as a script for its framework, in run order. A framework's `CodeWriter` (`DataFramework.code`: a prelude and one `StepCode` per step it runs) writes its steps; `codegen/python.py` and `codegen/pandas.py` are the built-in ones, and the Polars and Spark plugins bring theirs (`code.py`). Other steps (sources, image steps, splits, outputs, steps with several inputs) are comments with their settings, and `...` stands for their rows, so the script is valid Python that Modelwright does not run. `tests/data_pipelines/test_code_view.py` runs each framework's script and compares its rows with the engine's. |
| `steps/` | The step catalog: one `StepDef` per step with a pydantic settings model (defaults, limits, form labels), its run function and the one-line summary shown under its title. `GET /data-pipelines/steps` is generated from it; steps without a run function are listed disabled ("Coming soon"). `text_steps.py`: Clean text, Filter texts (length, English check), Remove near duplicates (MinHash) and Chunk text, on one text column, reusing the Preprocess stage's text engine (`engines.ml.modalities.text.preprocess`); for text rows only. The Spark plugin runs the first three on Spark (`modelwright_spark.text`, ISS-0557); Chunk text adds rows, so it stays on the built-in engine. `url_filter.py`: Filter by domain, which drops (or keeps only) the rows whose URL column's host, or a parent domain of it, is on a list typed in the step or read from a domain-per-line file (`ctx.check_path`); untagged, so any rows with a URL column. Plugins of kind `data_step` add steps (`register_step`), such as `plugins/modelwright-web-text` (WARC source, Extract text, Detect language, Tokenize). `join.py`: Join, the one step that takes its inputs apart (`StepDef.run_inputs`, instead of `run`): the engine passes each input's rows in the order the edges were drawn (`graph.inputs_as_connected`; the first is the first side) rather than merging them (the catalog's `ordered_inputs` tells the editor, which labels those edges first and second input: `DataPipelines/inputOrder.js`), and the column pickers offer the columns of all inputs. Keys compare as the table steps do (numbers as numbers); several matches give one row each (`<id>~j<k>`); a column of the second input that the first has gets a suffix. |
| `graph.py` | Document checks (known and available steps, valid settings, edges between nodes, no cycle, at most one output, inputs of a kind the step is for), the kinds of rows along the edges (`stream_modalities`: a source gives its `StepDef.modalities`, image folder `image`, table file `tabular` or `text`; image steps take only `image`; untagged steps and generators take and give any kind), run order, how several inputs merge, node summaries and the YAML view. |
| `rows.py`, `engine.py` | Rows (id, values, an image reference with a list of planned operations) and the run of every step up to one node. Resize, crop and augment only record operations; pixels are decoded once, when a preview shows a sample or a build writes the file. |
| `preview.py`, `profile.py` | A sampled run as before/after samples (PNG files plus an inline thumbnail), schema, column statistics, per-step row counts and diagnostics (step errors, missing columns, rare classes, mixed image sizes at the output). |
| `build.py`, `writer.py` | A full run written as a dataset version through `DatasetStore.new_folder` / `register`, with `produced_by = {execution_id, pipeline_id, pipeline_name, revision}` and a `dataset.json` manifest (rows, splits, schema, normalisation, per-step counts). |
| `store.py`, `service.py`, `context.py` | Cached previews (`data_previews`), the operations behind `/data-pipelines`, and the per-project context: sources read only the project's datasets and folders under `RUNTIME_PATH` / `INPUT_PATH_ROOTS` (ISS-0027). |

Steps built: sources `image_folder` (class sub-folders give the label) and `table_file` (CSV, JSON Lines, JSON); image transforms
`remove_bad_files` (undecodable files, byte-identical duplicates), `labels_from_csv`, `resize_normalise`, `center_crop`,
`augment` (flip, rotation, colour jitter: N copies of train rows, or, with "At load time (per batch)", no copies and an
`online_augment` entry in `dataset.json` that the image trainer applies per training batch); table transforms `filter_rows`, `select_columns`,
`dedupe_rows`; `split` (train/validation/test, stratified by a label column, seeded); `caption_images` (a vision-language
model writes a caption per image; D24 §4); `write_dataset` (image folder, image-text pairs, CSV or JSON Lines). All random choices are seeded by row id and node id, so a preview shows exactly what a build writes.

Merging inputs: a step with several inputs takes the rows present in all of them with their values combined; the output
step takes every row of every input (a split and an augment of its train rows both feed it).

Storage (D22 §3.3, Alembic 0015): a data pipeline is a saved pipeline document with `pipeline_definitions.kind = 'data'`
(the Workspace's saved pipelines are `training`, and every saved-pipeline query filters by kind), so revisions and
optimistic concurrency (`base_revision`, 409) are one code path. `data_previews` caches a preview's result and files
folder (`var/temp/previews/<id>`) for 24 hours; a new revision drops the old revision's previews.

Column pickers (ISS-0361): `POST /data-pipelines/columns` takes the document as edited and a node id, runs the graph on
`COLUMN_SAMPLE_ROWS` rows up to each of the node's inputs in the preview process, and returns the merged columns. A step
settings field marked `columns` (`one`, `many`, `renames`) is drawn by the editor as a picker of those columns.

Execution: a preview runs in a child process (`preview_worker.py`, started with `spawn`) on a fixed random sample
(default 200 source rows, at most 1000) with a 60 s limit checked between rows; the API kills the process when it runs
15 s past that (a step stuck in one decode), and answers 422. A step error comes back as an error diagnostic and is not
cached. A build is a `data_pipeline`
job (`handlers/data_pipeline_handler.py`) started as a one-step run in the pipeline's project: progress is reported per
step and per row written, pause waits and stop raises, and a stopped or failed build removes what it wrote.

Loader transform (ISS-0157, 2026-12-19): `dataset.json` carries the `normalisation` (Resize + normalise) and the
`online_augment` of the graph; the Model Studio image trainer compiles them into a per-batch transform
(`core/engines/ml/modalities/image/loader_transform.py`): seeded flip, rotation and colour jitter on training batches,
then the per-channel normalisation on every batch. The normalisation is saved in the model's `spec.json`, so inference,
evaluation and the model server normalise the same way.

Differences from sections 5.1–5.3, recorded as issues: no content-hash step cache (ISS-0156), previews run in a
separate process but not in a sandbox (ISS-0122), no Hub source yet (ISS-0155), no Parquet without pyarrow (ISS-0158).

## 6. Synthetic data generation

| Approach | Examples | Difficulty |
|---|---|---|
| Procedural / parametric | sklearn `make_classification`-style generators, synthetic time series (trend + seasonality + noise), shapes/rendered text images, random graphs (networkx generators) | **Straightforward**: ship as `source` nodes |
| Tabular synthesisers | Gaussian copula, CTGAN/TVAE (e.g. via the SDV library; note SDV moved to a source-available licence in 2023, check terms), privacy-preserving variants | **Substantial engineering** to integrate well; fidelity/privacy evaluation is the hard part |
| Simulators | BlenderProc (scenes, segmentation), CARLA (driving), physics sims, Omniverse Replicator (proprietary, GPU) | **Substantial engineering**: heavy images, GPUs, long jobs; integrate as container-based sources |
| Generative-model-based | Diffusion models for images, LLMs for text/instruction data, TTS for audio | **Substantial engineering** to run; **Research** on quality: model collapse, distribution shift, label noise, licence of generator outputs |

A generator is a `source` node with a seed, so outputs are reproducible and cacheable. Every synthetic sample carries `provenance.synthetic = {generator, version, seed, prompt}` so that evaluation can exclude or stratify on it and leakage checks can detect test-set contamination through generator prompts.

## 7. Augmentation

| Modality | Library | Note |
|---|---|---|
| Image, boxes, masks, keypoints | `torchvision.transforms.v2` (BSD, handles bounding boxes and masks natively) | Default; no licence surprises |
| Image (richer catalogue) | Albumentations | The original MIT project was archived in 2025 and development continued as a dual-licensed (AGPL/commercial) successor; verify the licence before bundling. Offer as an optional plugin. |
| Audio | `audiomentations` (CPU), `torch-audiomentations` (GPU) | |
| Text | `nlpaug` (synonyms, back-translation), LLM paraphrase via generator node | nlpaug is lightly maintained |
| Time series | jitter, scaling, window warping (implement; small) | |
| Point clouds | random rotation, jitter, dropout (implement or PyG transforms) | |
| Graphs | edge dropping, feature masking (PyG transforms) | |
| Batch-level | mixup, cutmix (torchvision v2) | Requires label-aware collate; runs in training loop |

Augment nodes compile to online transforms. The editor shows a grid of augmented versions of the same preview sample. **Straightforward**.

## 8. Annotation and labeling

Decision: integrate an existing tool or build one.

| Option | Pros | Cons |
|---|---|---|
| **Integrate Label Studio** (Apache-2.0 community edition) | Many modalities (image, audio, text, video, time series), configurable label interfaces, ML backend for pre-labelling, REST API, self-hostable | Separate service and user model; some features (fine-grained RBAC, reviewer workflows) are enterprise-only; video and 3D are weaker |
| Integrate CVAT (MIT) | Best-in-class image/video, tracking, 3D point-cloud cuboids | Vision only; heavier deployment |
| Build in-house | Seamless UX, one auth model | Years of work to match; not core value |
| Hybrid | Build only light in-grid labelling (class label, tag, accept/reject a pre-label) natively; integrate Label Studio for everything else | Two UIs |

Recommendation: **hybrid**. Native quick labelling in the dataset grid (**Straightforward**), plus a `label` node that creates a Label Studio project from a dataset version, syncs tasks via its API, and imports completed annotations as a new version (**Substantial engineering**, mainly identity mapping, sync and webhooks). Offer CVAT as a second connector later for video/3D. Model-assisted pre-labelling uses a platform-registered model through Label Studio's ML backend. Label quality: compute inter-annotator agreement and run confident-learning style checks (e.g. cleanlab) to flag likely label errors (**Straightforward** to integrate).

### 8.1 Built: native labeling tasks (2026-12-19)

The first step of the hybrid is built in `plugins/modelwright-labeling` (tables and store in `core/features/labeling/`) (routes `/labeling-tasks`, d21 "Labeling"; tables of D22
§3.2, revision 0014). It is a native labeling queue, not the Label Studio integration; Label Studio is reached through
the export.

- **Tasks** sit on one version of a dataset of `core/engines/datasets`. Images (an image folder or a folder of images) give one
  item per file, whose id is the dataset explorer's sample id; CSV/Parquet tables give one item per row (`r_<n>`).
  The items are read once, when the task is created (`labeling_items`, at most 100,000), with the image size.
- **Queue:** per labeler, open items in position order, then the items they skipped (oldest skip first). Positions are
  `sequential` (dataset order), `random` (a stable shuffle seeded by the task id) or `uncertainty`.
- **Suggestions:** a task may name a trained Model Studio classifier for its kind of item (`suggestion_model`, a path
  under `RUNTIME_PATH` or `INPUT_PATH_ROOTS`). It must load, or the task is refused. A background job scores every item;
  the class probabilities are cached on the item, and `uncertainty` order puts the least confident items first (active
  learning). Without a model, suggestions are null and `uncertainty` is refused.
- **Annotations:** one per labeler and item (a new one replaces it), a class from the task and boxes in pixels (with
  the box tool). Only the author can undo one.
- **Agreement:** Cohen's kappa per pair of labelers over the items both labelled; with more labelers, the mean of the
  pairs (Light's kappa). Pairs with undefined kappa (chance agreement 1) are left out. Rated on Cicchetti's scale.
  Disagreements are the items given more than one distinct label.
- **Export:** Label Studio JSON (choices plus `rectanglelabels` in percent), CSV (one row per annotation), COCO (only
  with the box tool: COCO has no image-level labels).
- **New dataset version:** a background job writes the labelled items, with disagreements resolved by `exclude`,
  `majority` or `first`, as an image folder `<label>/<file>` (plus `boxes.jsonl`) or as the table with a label column.
  It is stored with `DatasetStore.create` under the source dataset's name, so it becomes that dataset's next version,
  with the task in its provenance (`produced_by_labeling`).

Scoring with the suggestion model and saving labels run as orchestrator data jobs (`labeling_suggestions`,
`labeling_dataset_version`; d14 §"Data jobs", ISS-0200): `GET /jobs/{id}` follows them, the Jobs screen pauses, resumes
and stops them, and they run on shared-memory workers. Limits: ISS-0145 to ISS-0147, ISS-0154.

## 9. Splitting

| Strategy | Use | Implementation |
|---|---|---|
| Random | i.i.d. data | Seeded hash of sample key (stable when rows are added) |
| Stratified | Imbalanced classification | Per-class proportional; multi-label via iterative stratification |
| Group-aware | Patients, users, documents, scenes | All rows of a group in one split (current `preprocess.py` already splits by document) |
| Time-based | Forecasting, any temporal data | Cut-offs or rolling-origin folds; optional gap (embargo) |
| Predefined | Imported benchmark splits (OpenML tasks, HF splits) | Keep as given |
| K-fold / CV | Small data | Produces fold columns; training studio runs k jobs |

Splits are a column in the index, not separate copies, so one version holds all splits and a split spec is part of the version identity. Hash-based assignment means adding data to a new version does not move existing samples between splits, which prevents a silent leakage source. **Straightforward**.

## 10. Visualisation and analysis

- **Profiling**: per-field statistics computed on commit and stored with the version (counts, missing, distributions, class balance, image size and aspect histograms, audio duration and sample rate, text length and language, time-series coverage gaps, graph degree distributions, point counts). DuckDB over the Parquet index does most of it; ydata-profiling is an option for tabular. **Straightforward**.
- **Browsing**: virtualised grid with thumbnails, audio players, text, filters by any index column; per-sample detail with annotations overlaid. **Substantial engineering** across modalities (video, 3D viewers: three.js or similar).
- **Embedding view**: compute embeddings with a chosen encoder (CLIP-like for images, sentence-transformers for text, which would have to be added again: it was removed unused in ISS-0634), project with UMAP, show an interactive scatter coloured by label/split/error; click to inspect. Enables near-duplicate discovery, cluster labelling and error analysis. FiftyOne (Apache-2.0) is a credible integrate-instead option for vision. **Substantial engineering**.
- **Comparison**: diff two versions (rows added/removed/changed, distribution shifts).

## 11. Quality validation and leakage detection

### 11.1 Checks

| Check | Method | Difficulty |
|---|---|---|
| Schema conformance | Arrow schema + logical type validators | Straightforward |
| Declarative expectations | pandera (dataframe schemas, lightweight) or Great Expectations (GX Core) for tabular/time series | Straightforward; recommend pandera-style checks in node params, with GX as an optional plugin |
| Corrupt media | Decode every file once at commit (images, audio, video headers) | Straightforward |
| Exact duplicates | Content hash of the decoded payload or normalised text | Straightforward |
| Near-duplicates: text | MinHash/LSH (already in `preprocess.py`) | Straightforward |
| Near-duplicates: images | Perceptual hashes (pHash/dHash via `imagehash`) with Hamming threshold; embedding cosine similarity for semantic duplicates | Straightforward / Substantial at scale (ANN index) |
| Near-duplicates: audio | Chromaprint-style fingerprints or embedding similarity | Substantial engineering |
| **Cross-split duplicates** | Run the above across train vs val/test, report pairs | Straightforward once dedup exists; this is the single most valuable leakage check |
| Group leakage | Same group id in several splits; also inferred groups (same patient from DICOM tags, same speaker via embeddings) | Straightforward for declared groups; Research-flavoured for inferred groups |
| Temporal leakage | Training samples with timestamps after validation cut-off; features computed with future data (needs feature lineage) | Straightforward for timestamps; Substantial for feature lineage |
| Label leakage | Single feature that near-perfectly predicts the label (mutual information, single-feature model AUC), IDs correlated with labels, labels embedded in filenames/paths | Straightforward heuristics, imperfect |
| Benchmark contamination | Overlap between training data and public test sets (n-gram overlap for text, hash for images) | Substantial engineering |
| Label errors | Confident learning (cleanlab) with a quick baseline model | Straightforward to integrate |
| PII | Detection (e.g. Microsoft Presidio for text) flagged and optionally redacted; see d17 | Substantial engineering for non-text |

### 11.2 Behaviour

A `validate` node emits a structured report (check, severity, count, example sample keys, suggested fix). Severity `error` fails the run; `warn` attaches to the version and shows a banner wherever the version is used. Training runs that consume a version with unresolved leakage warnings show them in the run summary. The current training stage silently consumes whatever path it is given; this closes that gap.

## 12. Versioning

Decision: how dataset versions are stored.

| Option | Pros | Cons |
|---|---|---|
| Platform content-addressed manifests (recommended) | Fits object store and Postgres already in the baseline; dedup across versions; no extra service | We build diff/GC ourselves |
| DVC | Mature, git-friendly | Git-centric workflow; awkward as a multi-tenant service backend |
| lakeFS | Git-like branches over S3 | Another stateful service; versions whole buckets, not datasets |
| Delta Lake / Iceberg | Table versioning, time travel | Tabular only; media still separate |
| Lance native versions | Built-in | Only for Lance-stored data |

Recommendation: **content-addressed manifests** (section 3.1) with lineage in Postgres, as specified in [d16-storage-and-experiments.md](d16-storage-and-experiments.md). Export to DVC/HF Hub for users who want them. Rules: versions are immutable; a version records its parent versions and the data graph version + run that produced it; blobs are garbage-collected only when no version references them and retention allows. **Substantial engineering** (GC, quotas, diff UI).

## 13. Capability classification summary

| Capability | Class |
|---|---|
| Dataset abstraction (index + blobs + schema + splits), Parquet index | Substantial engineering |
| Upload, HF/Kaggle/OpenML/torchvision import, fsspec connectors, scrape connector | Straightforward each |
| Map-style and streaming loaders, DDP-aware sharding | Straightforward |
| Deterministic, resumable streaming with checkpointed loader state | Substantial engineering |
| Data graph editor, schema propagation, lazy plan, content-hash cache, sample preview | Substantial engineering |
| Same node code on single-process and Ray Data engines | Substantial engineering |
| Augmentation nodes | Straightforward |
| Splitting (random, stratified, group, time, k-fold) | Straightforward |
| Profiling | Straightforward |
| Multi-modal browsing, embedding view | Substantial engineering |
| Label Studio integration; native quick labelling | Substantial engineering; Straightforward |
| Procedural synthetic data | Straightforward |
| Simulator- and generative-model-based synthetic data | Substantial engineering (Research for quality guarantees) |
| Duplicate and cross-split leakage checks | Straightforward to Substantial (scale) |
| Inferred-group leakage, synthetic-data fidelity/privacy guarantees | Research |
| Versioning with lineage and GC | Substantial engineering |

## 14. Open questions

1. Is Lance mature enough in 2026 to be the canonical media store, which would collapse "index + blobs + shards" into one format? Run a spike on a 1M-image dataset measuring random access, streaming throughput and version overhead against Parquet + WebDataset.
2. How much of the online transform pipeline should be GPU-side (DALI, `torchvision.transforms.v2` on CUDA tensors) by default?
3. Do we need row-level access control inside datasets (for example PII columns visible only to some roles), or is dataset-level RBAC enough for the first years? (See d17.)
4. Should k-fold cross-validation be a data concept (fold columns) or a training concept (sweep)? Proposed: both: the data graph produces fold columns, the training studio launches the sweep.
