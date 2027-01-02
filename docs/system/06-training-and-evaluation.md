# Training and evaluation

One Training step covers language models, drawn networks and classical estimators. Around it sit recipes to reuse settings,
sweeps and experiments to choose between them, and reports to judge the result.

## In short

- **Three trainers in the core:** Hugging Face language models, Model Studio graphs in PyTorch, and scikit-learn
  estimators.
- **A recipe keeps the settings.** Pipelines refer to it, and each run remembers the revision it used.
- **A sweep finds settings; an experiment compares designs** with the same data and several seeds.
- **Evaluation uses rows the model did not train on,** and can stop a pipeline when the result is not good enough.
- **Long runs are safe to interrupt** where the trainer writes checkpoints.

```mermaid
flowchart LR
  R["Recipe<br/>saved settings"] --> T["Training"]
  DS[("Dataset")] --> T
  MG["Model graph or<br/>pretrained model"] --> T
  T --> CK["Checkpoints<br/>and curves"]
  T --> FT["Fine-tuning"]
  T --> EV["Evaluation"]
  FT --> EV
  EV --> RP["Report<br/>metrics, slices"]
  EV --> OP["Optimization<br/>smaller model"]
  SW["Sweep"] -->|"many trials"| T
  EX["Experiment"] -->|"same data and seeds"| T
```

## What can be trained

| Kind | Model | Data | Tasks |
|---|---|---|---|
| Language model | GPT or BERT style, from scratch or from any compatible Hugging Face model | Text | Writing text, filling in masked words |
| Model Studio graph | The network you drew | Tables, images, text and prepared time series, audio, video or graph data | Classification, regression, forecasting, language modelling, sequence to sequence, speech to text |
| Estimator | Scikit-learn models; XGBoost and LightGBM with a plugin | Tables | Classification, regression, clustering |
| Generative model | GAN, VAE, diffusion, flow matching, token models | Images, and sound or clips with their plugins | Needs the Generative plugin |
| Vision-language model | A pretrained one such as SmolVLM | Images with captions | Needs the Vision plugin |

The Training form has 21 main and 54 advanced settings. They include ten optimizers (AdamW and Muon among them), learning
rate schedules, mixed precision, weight averaging, early stopping, a target metric that ends training once it is
reached, and learning from a larger teacher model.

## Fine-tuning

| Choice | In the core | With the Language models plugin |
|---|---|---|
| Method | Learn from example texts (SFT) | Preferences (DPO, IPO, SimPO, ORPO, KTO), reward models, and learning from rewards (PPO, GRPO, Dr. GRPO, GSPO, RLOO) |
| Strategy | All weights, LoRA, prompt tuning, prefix tuning | QLoRA: LoRA on a model held in 4 bits |

## Runs assembled from components

A plugin can bring the parts of a run instead of a whole trainer: a **source** that reads the examples, **preprocessing**,
a **model**, a **loss** and **metrics**. Each says which values it takes and gives, and a choice that does not fit is
refused before training, with the value that is wrong. Once a plugin brings a source and a model, the Training step
offers the model family **Custom components**. The platform brings cross-entropy, mean squared error and accuracy.
A source can read its data as it goes, shard by shard; the data then need not
fit in memory, and a run stopped in the middle of an epoch resumes where it was. Such a model trains, resumes, is evaluated with the loss and metrics it was trained with, and
is deployed like any other: its server takes records at `/predict`, and a plugin can add a **decode** component that
writes the answer
([D29](../design/d29-one-model-contract.md)).

LoRA weights are merged into the model before it is saved, so the result is used like any other model.

## Several GPUs or machines

A Training step can use several processes on one machine or spread over several. The strategies are DDP, which copies the
model, FSDP, which splits it, and DeepSpeed. [Servers and workers](../architecture/server-and-workers.md) describes how
the machines find each other.

DeepSpeed (ZeRO 1 or 2) works for language models, Model Studio graphs, training programs and vision-language models.
A Model Studio graph trained with DeepSpeed
on several processes before 2027-01-01 is a wrong model: train it again with DDP or FSDP (ISS-0720).

## Recipes, sweeps and experiments

| Tool | The question it answers | How it works |
|---|---|---|
| Recipe | Which settings do we use? | Saved with revisions, bound to a model and a dataset, and estimated before it runs |
| Sweep | Which settings are best? | Tries a grid, random points or a guided search (TPE), and stops trials that fall behind the median |
| Experiment | Is design A really better than B? | Trains each design with the same data and seeds, then reports means, intervals and paired differences |
| Compare | What differed between these runs? | Puts settings, metrics and curves side by side |

## Checkpoints

A project chooses which checkpoints to keep: the best few by a metric, the newest, or none after success. It can also set a
limit on disk use. From the Checkpoints screen you can resume training or promote a checkpoint to a model version.

## Evaluation

When the evaluation dataset is the one the model was trained on, only the rows held out during training are scored.

| Part of a report | Content |
|---|---|
| Metrics | What fits the task: accuracy, F1, average precision, RMSE, perplexity, BLEU, ROUGE-L and others |
| Confusion matrix | For classifiers |
| Slices | The same metrics per class, per value of a column, or per text length |
| Leakage check | Rows that are the same, or almost the same, in training and test data |
| Examples | Right and wrong answers |
| Pass criteria | Such as `accuracy >= 0.9, macro_f1 >= 0.85` |

Reports can be exported as PDF.

**Predictions made elsewhere.** With **Score a predictions file** on, the Evaluation step needs no model and scores a JSON lines file of predictions and
references: text (ROUGE, BLEU, exact match), class scores (accuracy, F1, average precision), ranked items (NDCG, MAP,
MRR, recall and precision at k), boxes (COCO mean average precision and IoU) and class masks (IoU, Dice, pixel
accuracy), and a folder of generated and real pictures by FID (`torch-fidelity`, Generative plugin), which also
scores an unconditional picture generator directly. A judge model (Language-model tuning plugin) can rate a language
model's answers or text predictions, and the same plugin runs standard benchmarks (`lm-eval`). The platform does not train detection or segmentation models yet. The scores come from `rouge-score`,
scikit-learn, `pytrec_eval` and `pycocotools`.

## Optimization

| Method | Effect |
|---|---|
| Quantization | Stores linear layers as 8-bit integers, for use on a CPU |
| Pruning | Sets the smallest weights to zero |
| Half precision | Stores weights in 16 bits, half the size on disk |
| ONNX export | Writes a file other programs can run, checked against the original (ONNX plugin) |

The step reports size and speed before and after, and quality when you give it data.

## Where the code is

| Part | Code |
|---|---|
| Settings and limits | `core/engines/ml/training/` |
| Language-model trainer | `core/engines/ml/modalities/text/trainer.py` |
| Graph trainer | `core/engines/model_studio/trainer.py` |
| What a training loop does on several processes | `core/engines/ml/training/parallel.py`, strategies in `distributed.py` |
| Training programs, the plugin interface | `core/engines/ml/training/programs.py` |
| Evaluation and optimization | `core/engines/ml/evaluation/`, `core/engines/ml/optimization/` |
| Recipes, sweeps, experiments | `core/features/training/`, `core/features/sweeps/`, `core/features/experiments/` |
| Design | [D13](../design/d13-training-execution.md), [modalities and tasks](../architecture/modality-generalization.md) |

## Limits

- A training step whose machine is lost resumes from its checkpoint only when the next machine can read the output
  folder (a shared folder). Checkpoints are not uploaded while a step runs.
- Most scikit-learn estimators fit in one call, so a stop waits until that call ends (ISS-0397).
- DDP and FSDP were proven on two GPUs of one machine. A training run over several machines has not been tried (ISS-0472).
  The automated tests use a CPU.
- GANs and graphs with custom components train on one process only.
