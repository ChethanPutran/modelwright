# D24: Image-text data and vision-language model training

Purpose: decide how the platform collects image-caption data (from the Hugging Face Hub and by scraping), stores it, and fine-tunes and serves a vision-language model (VLM), before any code. Gap check of 2026-12-21: every scraper collects text, no image-text modality or dataset format exists, and the only training backend is `hf-transformers` for text.

Status: phases 1 (Hub caption import, ISS-0519) and 2 (the `image_text`, `video_text`, `audio_text` and `image_annotation` modalities: reader, featurize stage, explorer preview; ISS-0520) built; phase 3 (the `image_captioning` task, the `hf-vlm` backend and the `vlm` model family of the Training stage; ISS-0521) is built too; phase 4 (serving `/caption`, evaluation and batch inference of a trained VLM; ISS-0522) is built; phase 5 (the image scraper, ISS-0523) is built; phase 6a (DDP over several GPUs of one node, ISS-0524) is built; phase 7 (the `multimodal` dataset of typed parts, ISS-0528) is built (2026-12-22); 6b is built in part (2026-12-22): FSDP, DeepSpeed ZeRO-1/2 and multi-node runs for the VLM trainer (ISS-0533, ISS-0534); PySpark caption cleaning and multi-machine GPU runs are not. Phases are in §7, one pull request each. It builds on [modality-generalization](../architecture/modality-generalization.md) (registries), [D23](d23-compute-nodes-and-workers.md) (GPU units, multi-node), [D17](d17-security-and-isolation.md) (isolation) and `core/features/data_sources/`.

---

## 1. Scope

In: a dataset of (image, caption) pairs; fine-tuning a pretrained VLM on it with LoRA on the language side; evaluating captions; serving image plus prompt to text.

Out (for now): training a vision encoder or a VLM from scratch (cost and data far beyond this platform's users); video; multi-image or interleaved documents; OCR-specific heads; visual question answering as its own task (the same format carries a `prompt` column, so it can follow).

## 2. What exists

| Piece | State |
|---|---|
| Hub import of Parquet image columns into an image folder (`data_sources/image_folder.py`), licence `assessment()` in `hub.py` | Works, label-based: `<class>/<split>-<n>.<ext>` plus `manifest.csv` with extra scalar columns |
| `SourceScraper` (`checkpoint()`, `PoliteHttpClient` refusing non-public addresses) | Text only |
| `MODALITIES`, `TASKS`, `BACKENDS` registries with `available=False` "coming soon" entries | `image` modality is classification; one backend |
| GPU units, gang scheduling, multi-node DDP/FSDP, PySpark (D23 phases 1 to 6) | Built; DeepSpeed (5c) is not |

## 3. Dataset format: `image_text`

A folder (a normal uploaded or imported dataset, so projects, size caps and safe unzip apply):

```
images/<hash>.<ext>
manifest.jsonl     one row per pair: {"image": "images/ab12.jpg", "caption": "...", "split": "train",
                   "prompt": null, "source": "<url or hub id>", "license": "...", "width": W, "height": H}
```

- JSON Lines, not CSV: captions hold commas, quotes and newlines.
- `image` is relative to the folder; the reader refuses paths that leave it.
- File name is a content hash, which makes deduplication free and re-runs idempotent.
- `license` and `source` are kept per row so a dataset can be filtered and cited later.
- The existing label-based image folder is unchanged; the Hub importer gets a second mode (caption column instead of label column).

### 3.1 Sibling formats (built with phase 2)

The same layout carries other paired data; each has a reader (`data.read_pairs` / `read_images`), a featurize stage that
drops what cannot be used and counts it, an explorer view, and `trainable=False` until a trainer exists:

| Modality | Folder | Row |
|---|---|---|
| `video_text` | `videos/` + `manifest.jsonl` | `video`, `caption`; clips copied, not re-encoded; clips over `max_video_seconds` dropped |
| `audio_text` | `audio/` + `manifest.jsonl` | `audio`, `transcript`; wav, mp3, flac, ogg, m4a; clips over `max_audio_seconds` dropped |
| `image_annotation` | `images/` + `annotations.jsonl` | `image`, `annotations: [{label, bbox: [x, y, w, h]}]` in pixels (COCO order); boxes clipped to the image and scaled with it; an image with no box is a negative example |

`image_annotation` uses its own file name so a folder is never mistaken for image-text.

### 3.2 The `multimodal` dataset (phase 7)

One record holds several typed inputs and one target, for data that does not fit a single (image, caption) pair: an
image with a spoken question, a picture and a written instruction. A folder with a `multimodal.jsonl` of its own
(like `annotations.jsonl`, so it is never mistaken for an image-text folder) and the media directories of the parts it uses:

```
images/<hash>.<ext>   audio/<hash>.<ext>
multimodal.jsonl      {"parts": [{"type": "image", "file": "images/ab12.jpg"},
                                 {"type": "audio", "file": "audio/cd34.wav"},
                                 {"type": "text",  "text": "What is the speaker pointing at?"}],
                       "target": "the red door", "split": "train", "source": "...", "license": "..."}
```

- A part is `image` (a `file`), `audio` (a `file`; wav, mp3, flac, ogg, m4a) or `text` (a `text`). Order is kept. Video is
  left out until a model needs it. A row has at least one part and a non-empty `target`; files are relative to the folder
  and may not leave it (the reader refuses them, as for image-text).
- **Featurize** (`modality=multimodal`) reuses each part's cleaner: images are decoded, scaled to `max_image_side` and stored
  under their content hash (`image_text.featurize.store_image`); audio clips are probed, dropped over `max_audio_seconds`
  and copied once under their hash (`captioned`'s probe and copy, not re-encoded); text parts and the target are
  whitespace-normalised and cut to `max_caption_chars`. A row with an unusable part, an empty target or no parts is dropped
  and counted by reason; exact duplicate rows are removed; a row without a split gets one by its first image (never one image in two splits), else by a hash of its parts, from
  `validation_split` and `seed`. The statistics count rows by *signature* (`image+text`, `audio+image+text`).
- **Training** goes through the existing `hf-vlm` backend and the `vlm` model family; the data type is `multimodal`. The
  language side is a vision-language model, so a trainable row has exactly one image and any number of text parts: the
  text parts, joined by new lines, are that row's prompt (default prompt when there is none) and the target is the answer,
  with loss on the target only. The trainer therefore reads a per-row `prompt` (an image-text row may carry one too). A
  dataset with a row of another signature (an audio part, no image, several images) is refused with the line and the
  signature; the featurize option `multimodal_rows = one_image_and_text` keeps only trainable rows and counts the rest as
  dropped (`not_trainable`). Audio parts are therefore carried and cleaned but not trained on: that needs a model that takes
  audio, which is not built.
- **Evaluation** scores each (image, prompt) with the same metrics as captioning; the Evaluation stage and the dataset
  explorer read the format. Serving is unchanged: `/caption` already takes a prompt per request. Batch inference reads
  the images of the folder and one prompt for the run.
- The task stays `image_captioning` (its metrics fit any target text); only its `modalities` list grows.

## 4. Collection policy

**Hub (phase 1, the practical first source).** Choose the image column and a caption column (a string, or a list of strings, of which the first or all become rows). The existing licence assessment runs first; a dataset whose licence is unknown or non-commercial-only is imported only after the user confirms, and the licence is written into every row. Limits: row count, total bytes, images re-encoded to bounded size on import.

**Scraper (phase 5).** An `ImageScraper(SourceScraper)` through `PoliteHttpClient` (public addresses only, rate limits and timeouts kept):
- sources: a page list or sitemap, and Wikimedia Commons (licence is in the API response, so it is the safe default); alt text, `figcaption` and nearby text become captions;
- `robots.txt` is honoured per host; pages with `noai` / `noimageai` meta tags or an `X-Robots-Tag` are skipped;
- licence is recorded when the source states it; items without a stated licence are kept only if the run sets `allow_unlicensed` (off by default, with a warning in the run log);
- limits: content type must be jpeg, png or webp, bytes capped, dimensions bounded (too small is skipped), caption length bounded, decode verified with Pillow;
- deduplication by content hash and by near-duplicate perceptual hash;
- unsafe-content filter: a pluggable `ImageFilter` step run after download and before the row is written. The default checks decoding and size only. A classifier-based NSFW filter is an optional model loaded the same way as other Hub models; when a filter is configured but cannot load, the run fails rather than silently skipping it;
- `checkpoint()` in every loop; stop keeps the pairs collected so far; tested with a fake HTTP client.

**Captions from a model (D25 phase 4b).** Images without captions (an image folder, scraped or generated images) get them
from a vision-language model in a data pipeline: the `caption_images` step (SmolVLM-256M-Instruct by default, or a
model folder on the server) writes a `caption` column through `vlm_runtime.caption_images`, the code the trained model's
server uses, and `write_dataset` with the `image_text` format writes `images/` plus `manifest.jsonl`. Model-written
captions inherit the model's mistakes; spot-check them before training on them.

Scraping personal images at scale raises privacy and copyright questions this platform cannot settle for the user. The stage documentation says so, and the default sources are the licensed ones.

## 5. Modeling

- **Family:** fine-tune a pretrained VLM through `transformers` (`AutoModelForImageTextToText` with its processor): vision encoder, projector, small language model. Recommended defaults are small (SmolVLM-256M or 500M class) so a single 16 GB GPU works; any Hub model of the same interface is allowed.
- **Training:** LoRA on the language side (peft, already a dependency); vision encoder frozen; projector trainable (optional switch). Loss is next-token cross entropy on caption tokens only (prompt and image tokens masked). Full fine-tune is a later option.
- **Registry entries:** modality `image_text` (hooks: `accepts`, `load_dataset`, `featurize` to processor outputs, `evaluate`, `load_model`), task `image_captioning` (metrics: caption loss, perplexity, and BLEU or CIDEr computed with a small in-repo implementation; no new heavy dependency), backend `hf-vlm` (trainer `...image_text.trainer:train_vlm`). Each is registered `available=False` until its phase lands so the UI shows "coming soon" and fails clearly if forced.
- **Config:** a stage config model beside the code, the single source of defaults (model id, image size or tiles, max caption tokens, LoRA rank, learning rate); the stage catalog and UI come from it, nothing in the frontend.
- **Resume and control:** the trainer takes `RunHooks`, saves checkpoints and answers stop and pause like the text trainer, so preemption to checkpoint (D23 §8.6) and crash resume work unchanged. Under FSDP and DeepSpeed every rank takes part in a checkpoint: FSDP writes the whole trainable weights and optimizer (gathered, by rank 0; not tied to the number of ranks), DeepSpeed its own checkpoint without the frozen weights (the same number of processes to resume). `state.json` records the strategy, and a checkpoint resumes only with the strategy that wrote it (ISS-0533, ISS-0544).
- **Caption cleaning at scale:** `engine: pyspark` on the Featurize stage runs the `image_text` cleaning as Spark jobs (`image_text/featurize_spark.py`; since 2026-12-23 in the `modelwright-spark` plugin, `modelwright_spark/featurize.py`, ISS-0556): rows are cleaned in partitions by the single-process functions, the earliest of identical (image, caption) pairs wins, and the driver writes the manifest in input order, so the output is the same byte for byte (ISS-0545).
- **Tests:** a tiny VLM built from config (no downloads) trains a few steps, stops and resumes; LoRA parameters change, frozen ones do not.

## 6. Serving and evaluation

- Model server template for VLMs: `POST /caption` with `{"image": <base64>, "prompt": "..."}` returning text; `/health` and `/info` unchanged. Image size and bytes are capped before decoding.
- Evaluation stage: runs generation over a held-out split and reports the metrics of §5, with a sample table (image thumbnail, reference, prediction) through the existing evaluation report path (thumbnails already pass the project check).
- Batch inference over an image-text dataset writes `predictions.jsonl`.

### 6.1 The Hugging Face Hub: store a model and serve one from it

- **Store:** the Release stage takes `hub_repo` (`owner/name`), `hub_private` (default private) and `hub_token` (a `secret://NAME`). After the version is registered it uploads the model folder (without `checkpoints/`) and returns `hub_url`. Without a token, or if the Hub refuses, the step fails with the reason; the registered version stays.
- **Serve and read:** a model field of Evaluation, Batch inference, Optimization and Deployment accepts `hf://owner/name` (or `@revision`). `with_hub_models` (`pipeline/engine/hub_models.py`, inside `with_secrets`) downloads it to `var/models/hub/<owner>__<name>@<revision>` off the event loop and swaps in that folder, so every later check, hash and Docker build sees a normal model folder. A private repository needs `hub_token`; otherwise the download is anonymous. The server's own `HF_TOKEN` is never used. Bare `owner/name` is still a model name the trainer's `from_pretrained` resolves, not a download.
- **The run says which commit it used (ISS-0541):** a branch, a tag or none is resolved to a commit first and that commit is downloaded to `var/models/hub/<owner>__<name>@<commit>`. The step result carries `hub_models` ({field: repo, requested revision, commit}) and an `input_hashes` entry for the field (the content hash of the downloaded folder, its path `hf://owner/name@commit`, and `commit`), so the step fingerprint and run comparison treat a Hub model like a local one.
- Code: `core/engines/ml/hub.py` (`parse_ref`, `pull_model`, `push_folder`, `HubTokenMixin`), transfers injectable for tests.
- **Publish a dataset:** the Publish dataset stage (`dataset_publish`) uploads the upstream dataset (a folder or one file) to a Hub dataset repository, private by default, with the same `hub_token` secret reference; it returns `hub_url`.
- Not built: a Hub model as the Training start model's download cache, and a live run against huggingface.co (ISS-0537).

## 7. Phases (one pull request each)

| Phase | Content | GPU needed to prove |
|---|---|---|
| 0 | This note | no |
| 1 (built) | Hub caption import: caption mode in `image_folder.py`, `manifest.jsonl`, licence gate, limits, tests with a fake Hub | no |
| 2 (built) | `image_text` modality and format: reader, featurize (processor-free tiny path for tests), dataset preview, `available=False` task and backend | no |
| 3 (built) | `image_captioning` task and `hf-vlm` backend: LoRA trainer, config, catalog entry, tiny-model tests | tiny model on CPU; real model on a GPU unit |
| 4 | Serving route `/caption`, VLM evaluation, batch inference | tiny model on CPU |
| 5 | `ImageScraper`, filter hook, dedup, robots and licence handling, fake-HTTP tests | no |
| 7 (built) | The `multimodal` dataset of typed parts (image, audio, text) and a target (§3.2): reader, featurize reusing each part's cleaner, explorer view, VLM training on rows of one image plus text with a per-row prompt, evaluation. Audio parts are carried, not trained on | tiny model on CPU |
| 6a | DDP over the GPUs of one node for the VLM trainer (built, ISS-0524) | CPU gloo; proved on 2 GPUs |
| 6b | Scale: FSDP, DeepSpeed ZeRO-1/2 (D23 5c), multi-node, checkpoint and resume, and PySpark caption cleaning for the VLM: built. Proved on 2 GPUs (FSDP and DeepSpeed, NCCL, including a resume from a checkpoint), on a 3-node kind cluster (2 pods, gloo) and with a local Spark. Not built: ZeRO-3 | partly: real multi-machine GPUs |

Scraping comes after the dataset format and the trainer because a scraper without a consumer cannot be checked end to end, and the Hub source already gives real data for phases 2 to 4. Phase 6 is already in D23's plan and stays there; it is listed so the TODO item has a home.

## 8. Risks

- **No GPU in CI:** correctness is proved on tiny configured models; real-model runs are listed in TODO as manual proofs, like the Lambda and RunPod targets (ISS-0453).
- **Licence and consent of scraped images:** policy in §4; default sources are licensed; the licence travels with every row.
- **Model and processor API drift in transformers:** the trainer uses only `AutoProcessor` / `AutoModelForImageTextToText` and the pinned version; the tiny test model fails first if it moves.
- **Memory:** images per batch dominate; batch size and image size are config, and the scheduler's memory reservation for the training job type already covers GPU stages.
