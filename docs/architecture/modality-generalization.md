# Generalizing `core/lm` to any data type and task

Status: steps 1 to 5 done for text, tabular, image, time series and audio (registries in `ml/registry.py`, `modalities`, `tasks`, `backends`; the `featurize` stage; `/predict` on the text server; `modality` and `learning_task` in the training config). Audio is featurized into log-mel spectrogram images that the image reader trains on. Video remains (TODO.md). Image-text, video-text, audio-text (transcripts) and image-annotation (boxes) have a reader, a featurize stage and a dataset preview (`modalities/image_text/`, not trainable yet: `Modality.trainable=False`); its VLM task and backend (`image_captioning`, `hf-vlm`, LoRA on a pretrained model) are described in [D24](../design/d24-vision-language-models.md). Replaces item 3 of `migration-map.md` (`lm <-> model_studio`).

Text on Model Studio graphs (B5, ISS-0587): a graph whose input is int64 token ids `[B, T]` trains with the supervised
trainer on a CSV / JSONL / Parquet table. `ml/modalities/text/classification.py` reads the text column (the first of
`TEXT_FIELDS`, else the only text column besides the target), encodes it with the step's tokenizer or UTF-8 bytes
(`ml/modalities/text/codec.py`) and pads or truncates to `T` (its value, else its symbol's `max`, else its example). The
spec kind is `text`; `spec.text` keeps the length, padding id and tokenizer (`tokenizer/` beside the weights, copied by
optimisation), and `GraphModel.text_array` / `predict_texts` encode raw text the same way. Language-model programs on
graphs are in [d13](../design/d13-training-execution.md) §3.3.

## Where things stand (read from the code)

| File | Lines | Real scope |
|---|---|---|
| `lm/serving.py` (deploy half: `build_context`, `build_image`, `deploy_model`, `wait_healthy`, Docker helpers) | about 320 | **neutral**, any model |
| `lm/serving.py` (server templates: `/generate`, `/fill-mask`) | about 200 | text; the graph server (`/predict`) is already a second template |
| `lm/serving_candidates.py`, `serving_metrics.py` | 320 | **neutral** (rollouts, traffic split, counters) |
| `lm/trainer.py` | 491 | `RunHooks`, `TrainingStopped`, LoRA, precision, param count are neutral; `LMTrainingParams`, tokenizer, `objective_for`, `generate_samples` are text |
| `lm/corpus.py` | 145 | readers (json, jsonl, parquet, csv, txt) are neutral; `text_of`, `load_texts` are text |
| `lm/optimize.py` | 203 | quantize, prune, bf16, size, latency are neutral for torch models; `swap_conv1d` (GPT-2) and the tokenizer-based latency probe are text |
| `lm/evaluate.py` | 136 | `evaluate_language_model` is text (perplexity); `load_model_any` is neutral |
| `lm/preprocess.py`, `lm/tokenizer.py` | 447 | text only |
| `model_studio/trainer.py`, `evaluate.py`, `optimize.py` (evaluate and optimize now `ml/evaluation/graph_model.py`, `ml/optimization/graph_model.py`) | 1,020 | already tabular, image folder, classification, regression, GAN, with its own `/predict` server |

So roughly **half of `lm` is already modality-neutral** but named and located as if it were text, and the generic
trainer for other data types was built next to it in `model_studio`, which is why the two import each other.

## Model: three independent axes, not one folder per data type

```
modality  (what the data is)        text | image | audio | video | tabular | timeseries
task      (what is predicted)       classification | regression | generation | forecasting | detection | ...
backend   (how the model is built)  hf-transformers | torch graph (MGIR) | (sklearn, later)
```
Modality and task are **data**, chosen in the pipeline. Backend is code. Putting `image/`, `audio/` folders at the
top, each with its own trainer, would copy the training loop six times. Instead each axis gets one small interface and
a registry, and a trainer is looked up by (backend, task).

## Interfaces (four, no more)

1. **`DataAdapter` (per modality).** `inspect(path) -> DatasetSpec` (modality, fields, row count, valid targets),
   `preprocess(spec, opts)`, `featurize(batch)` (tokenize, resize, mel, window, normalize). Tabular and image folder
   exist today inside `model_studio/trainer.py`; text is `preprocess.py` + `tokenizer.py`.
2. **`TaskSpec` (per task).** objective and loss, output head, metrics (accuracy, F1, MAE, RMSE, perplexity, WER...),
   and the **predict contract** the server exposes. Metrics belong to the task, not the data type: regression on
   text and on tabular data share `mae/rmse`.
3. **`Trainer` (per backend).** `train(params, hooks: RunHooks)`; `RunHooks`, `TrainingStopped`, pause and stop
   move out of `lm` into the neutral package.
4. **`ModelServer` contract.** One request shape, `POST /predict {inputs, parameters}`, with a codec per modality
   (text string, base64 image or audio, number array). `/generate` and `/fill-mask` stay as text aliases.

Optimization (int8, pruning, bf16, ONNX) and deployment depend on neither axis once they take "a torch model + a
probe input" rather than "a tokenizer".

## Target folders

```
core/engines/ml/                      # replaces core/lm as the engines layer
  runtime/                    # neutral: run_hooks.py, records.py (file readers), checkpoints, precision, lora
  modalities/
    text/                     # preprocess.py, tokenizer.py, adapter.py   (today's lm code)
    tabular/  image/          # adapter.py extracted from model_studio/trainer.py
    audio/ video/ timeseries/ # registered as "coming soon" until implemented; no empty code
  tasks/                      # one small module per task: metrics, objective, predict codec
  training/                   # hf_backend.py (today's lm/trainer.py), graph_backend.py (model_studio trainer)
  evaluation/  optimization/  # neutral drivers; text-only parts in modalities/text/
  serving/                    # build, deploy, candidates, metrics, server templates (text, graph, generic)
core/engines/model_studio/            # keeps only graph IR, validator, codegen, studio UI backends; trainer calls core/engines/ml
```
`core/engines/ml` imports nothing from `model_studio`; `model_studio` imports `core/engines/ml`. That removes the `lm <-> model_studio`
cycle by direction, not by shuffling files. Dependency direction stays: engines < engine < features < delivery.

## Pipeline and API (backend-driven UI)

- Add `modality` and `task` to the data and training stage configs. Defaults `text` and `language_modeling`, so
  existing pipelines, saved UI state and API clients are unchanged.
- The stage catalog serves modality-dependent fields and options (tokenizer only for text; resize and augment for
  image). The frontend renders them; no hardcoding.
- Stage ids stay. "Tokenization" becomes a text-modality **featurization** step: a new `featurize` id is added for
  other modalities rather than renaming the old one.
- Job-type names (`FINETUNING`, `TRAINING`) are already generic; no change.

## Migration (each step ships on its own, behaviour unchanged until step 4)

1. **Extract the neutral parts** (zero behaviour change): `RunHooks`, readers, Docker deploy, candidates, metrics into
   `core/engines/ml/runtime` and `core/engines/ml/serving`; leave `core.lm` re-exporting. Cycle with `model_studio` disappears.
2. **Introduce registries** with text only: `Modality`, `Task`, `Backend`; move text files under `modalities/text`.
3. **Re-home `model_studio` trainer/eval/optimize** onto the registries (tabular, image folder, classification,
   regression, GAN become registered adapters and tasks). Graph evaluation and optimization now live in
   `ml/evaluation/graph_model.py` and `ml/optimization/graph_model.py`; the trainer stays in `model_studio`.
4. **Generic serving + `modality`/`task` fields** in stage configs and the catalog.
5. Add audio, timeseries, video as separate features, each a new adapter plus tasks.

## Decisions needed

- Package name: `core/engines/ml` (proposed) or keep `core/lm` and add siblings.
- Do the neutral extraction (step 1) first, then pause? It is the safe part and unblocks the rest.
- Which modality comes after text, tabular and image: audio or timeseries?
