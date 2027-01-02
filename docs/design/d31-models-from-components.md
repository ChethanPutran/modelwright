# D31: Every saved model described by its components

Purpose: finish D29 §6, "one of each". A language, graph, estimator or vision-language model becomes a choice of the
same kinds of component as an assembled one, so one reader says what a folder holds, one loader loads it and the server
treats every kind the same way.

Status: built (2027-01-02), steps 1 to 4 of §6. Step 5, one evaluation loop, was decided against (§5). ISS-0729.

---

## 1. Where things stand

The server is one app and the Evaluation step has one interface (D29 §6), but behind both, the saved format decides
everything. There are five:

| Format | Recognised by | Weights |
|---|---|---|
| Assembled (D29) | `pipeline.json` and `model.safetensors` | safetensors, built by the named components |
| Graph (Model Studio) | `spec.json` and `model.py` | `weights.safetensors`; int8 or ONNX after optimization |
| Estimator (scikit-learn graph) | `spec.json` saying `mgir-sklearn` | skops |
| Vision-language | a processor, and a vision config or a captioning summary | Hugging Face `save_pretrained` |
| Language | anything else with a config | Hugging Face `save_pretrained`; int8, half or soft-prompt variants |

The question "what is this folder" is asked again, in its own words, by the evaluator (`ml/evaluation/formats.py`), the
deployer (`ml/serving/deploy.py`), batch inference (`ml/inference/batch.py`), the optimization stage, the model registry
and checkpoint promotion. A language model was loaded by two copies of the same code (`ml/runtime/served_text.py` and
`ml/modalities/text/evaluate.py`).

## 2. What does not change

- **Weights and tokenizer files stay where and as they are.** A Hugging Face model stays a Hugging Face folder, so
  pushing to the Hub, vLLM and outside tools keep working. No model is converted or rewritten.
- **Every saved model keeps loading**, including ones saved before this.
- **Request and result shapes stay.** `/generate`, `/fill-mask`, `/caption` and `/predict` keep their bodies, and
  evaluation results keep their keys.
- Each server image still installs only what its model needs (no PyTorch for scikit-learn).
- Models that plugins save in their own layouts (diffusion, GAN, policies) are not covered here.
- Building a new run from these components (for example a pretrained text model with a new head) is not covered here.

## 3. The manifest

`ml/runtime/manifest.py` has one function, `describe(folder)`, which answers with the folder's **manifest**: its kind,
its components (preprocessing, model, decode) and their options, and the tasks it answers. It imports nothing from
`backend`, so the server image can use it.

- A folder with a `pipeline.json` that names its model component is read from that file.
- A folder without one (every older model) has its manifest **worked out from its files**, by the rules of the table in
  §1. The rules live only here.
- Trainers and optimizers write `pipeline.json` beside the files they already write. What they write and what
  `describe` works out for the same folder without it must be equal; a test holds them together.

Today `pipeline.json` plus `model.safetensors` means "assembled". A Hugging Face folder has a `model.safetensors` too,
so the kind is read from what the manifest says, never from which files are there.

## 4. The components

| Kind of model | Preprocess | Model | Decode |
|---|---|---|---|
| Language | `hf_tokenizer` | `hf_causal_lm`, `hf_masked_lm` (variant: full, half, int8, soft prompt) | `generate`, `fill_mask` |
| Vision-language | `hf_processor` | `hf_vision_language` | `caption` |
| Graph | `graph_inputs` | `graph_module` (variant: full, half, pruned, int8, ONNX) | `graph_answer` |
| Estimator | `table_columns` | `sklearn_estimator` | `graph_answer` |
| Assembled | as the manifest names them | as named | as named |

Each model component has one loader, a module of `ml/runtime/` that the server, evaluation, batch inference and
optimization all call: `pipeline_runtime` (build, then read `model.safetensors`), `language_runtime`, `graph_runtime`,
`estimator_runtime` and `vlm_runtime`.

The built-in loaders are part of the platform, looked up by name. As in D29, nothing named in a model's folder is ever
imported from the folder. A graph model's generated `model.py` is run as it is today.

## 5. Serving and evaluation

Every format's server answers `/predict`, and its own module adds the other routes of its tasks. `/info` names the
components from the manifest; the deployer records one in the image for a model saved without it.

Evaluation keeps one interface (`ml/evaluation/formats.py`) with each format's own measuring code behind it. Putting
them in one loop with shared metric components was decided against (2027-01-02): what they share is the shape of the
result, which is common already. Graph models score a whole array at once, BLEU, CIDEr and perplexity are figured over
the whole set rather than averaged over batches, and captions and samples are generated. One loop would mostly move this
code, and risk changing the numbers.

A folder nothing recognises is treated as a language model, as today, and fails when it is loaded.

## 6. Steps

One pull request each. Each holds the characterization and serving tests it starts with, and D29 §9's speed rule.

1. **Manifest.** `describe(folder)`; the six places of §1 ask it. No behaviour changes.
2. **Writers.** Trainers and optimizers write `pipeline.json`; the written and worked-out manifests are equal.
3. **One loader** for each model component; the two copies of the language loader become one.
4. **One server.** Every server names its components; `/predict` answers every kind.
5. ~~**One evaluator.**~~ Not built (§5).

## 7. Open

Very old optimized language models (`optimization.json` saying `torch_module`) are whole pickled modules, and loading
one runs whatever the file says (ISS-0739). Step 3 moved that branch as it is, into `language_runtime`. Removing it would stop those models
loading, which is a separate decision.
