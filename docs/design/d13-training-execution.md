# D13: Training execution architecture

Purpose: define how a model graph, a training recipe and a run spec become a running training job, on one CPU up to many GPUs, with standard and custom training loops.

Status: draft. Slice 1 implemented 2026-12-18 in `core/engines/model_studio/trainer.py` (`train_graph`): a fixed supervised program (not yet the `TrainingProgram` abstraction of §3) that trains a saved Model Studio graph with one input and one output on tabular files (CSV, Parquet, JSONL; numeric features standardised on the training split) or an image folder (`root/<class>/<image>`, resized to the graph's `[C, H, W]`). Classification uses cross-entropy, regression MSE. AdamW or SGD, cosine or constant schedule, gradient clipping, early stopping on validation loss with the best weights kept, pause and stop through `RunHooks` (§4). The output folder holds the generated `model.py`, the trained `graph.json` revision, `weights.safetensors`, `spec.json` (input preprocessing and class names) and `metrics.json`. The training stage runs it when the model family is `graph` (`TrainingHandler._train_graph`). Downstream (ISS-0037, 2026-12-18): `core/engines/ml/runtime/graph_runtime.py` loads such a folder and preprocesses raw rows or images exactly as training did. It imports no `backend` code, so the deployment image copies it. `evaluate.py` scores a table or image folder; on the training dataset it scores only the held-out rows, repeating the split from `data_seed` (the run's `seed` when it has none) and `validation_split` in `metrics.json`. `optimize.py` applies int8 dynamic quantization (saved as a quantized state dict loaded with `weights_only=True`, no pickle), L1 pruning or bf16. The evaluation, optimization and deployment handlers branch on `graph_runtime.is_graph_model`, and the model server for graphs exposes `POST /predict`. A training step now also offers its dataset as `data` to downstream steps. Not yet: the recipe/run-spec split (§2), custom losses, mixed precision, mid-run checkpoints and resume, multi-GPU.

Related: [d09-graph-ir.md](d09-graph-ir.md) (MGIR), [d12-codegen-and-sync.md](d12-codegen-and-sync.md) (generated `nn.Module`), [d14-distributed-orchestration.md](d14-distributed-orchestration.md) (where jobs run), [d15-scheduling-and-recovery.md](d15-scheduling-and-recovery.md) (placement, checkpoint restart), [d16-storage-and-experiments.md](d16-storage-and-experiments.md) (metrics, checkpoints, reproducibility record), [d17-security-and-isolation.md](d17-security-and-isolation.md) (user code sandbox).

---

## 1. Starting point

What exists today (see [01-audit.md](01-audit.md)):

- `backend/src/backend/core/engines/ml/modalities/text/trainer.py` trains GPT-2-style or BERT-style language models with the Hugging Face `Trainer`. It handles causal and masked objectives, scratch and pretrained initialisation, and full and LoRA (PEFT) strategies.
- Architecture, optimisation and device settings all sit in one dataclass, `LMTrainingParams`. It holds `n_layer`/`n_head`/`n_embd` next to `learning_rate`, `batch_size` and `device`. Spec constraint 6 (architecture separate from training configuration) is therefore not met.
- `RunHooks` is the only interface between the training loop and the platform. It has two callables:
  - `report(progress_pct, message, metrics)`
  - `control() -> "paused" | "stopped" | None`

  A `TrainerCallback` (`Live`) calls `control()` in `on_step_end`. On "paused" it blocks in a sleep loop; on "stopped" it sets `control.should_training_stop`. It calls `report()` from `on_log`. The pipeline handlers (`training_handler.py`, `finetuning_handler.py`) build `RunHooks` from the run controls in `core/pipeline/engine/control.py`. When the shared-memory backend is active, those controls are mirrored to the Redis hash `pipeline:controls`.
- The trainer always runs with `save_strategy="no"` and deletes its `checkpoints/` directory at the end. No checkpoint survives a run, so a crashed run cannot be resumed.
- `core/engines/ml/training/config.py` declares fields the live path ignores: `optimizer`, `scheduler`, `max_grad_norm`, `fp16`, `early_stopping_patience`, `save_total_limit`, `use_mlflow` (since removed), `distributed`, `n_gpu`.
- Training is single-process. The device is CPU, or one CUDA device if `torch.cuda.is_available()`; the GPU path has not been tested on a GPU. The loss history (`history`, capped at 200 entries) is returned in the final summary only. Live progress reaches the UI as text messages, not as a time series.

The design below keeps `RunHooks` as the seed of a wider interface, keeps the HF `Trainer` path as one built-in program, and moves everything else behind three separate documents (graph, recipe, run spec) and one loop abstraction (`TrainingProgram`).

---

## 2. Three separate inputs: graph, recipe, run spec

```mermaid
flowchart LR
  G["Model graph version<br/>(MGIR, hash)"] --> R[Run]
  T["Training recipe version<br/>(what to optimise, how)"] --> R
  S["Run spec<br/>(where and on what compute)"] --> R
  D["Dataset version(s)<br/>(manifest hash)"] --> R
  R --> J["Job(s) on the scheduler"]
```

| Document | Owns | Must not contain | Versioned? |
|---|---|---|---|
| **Model graph** (MGIR, [d09](d09-graph-ir.md)) | Modules, parameters, wiring, named inputs and outputs, named **sub-models** (for example `generator`, `discriminator`, `denoiser`, `ema_teacher`) | Optimiser, learning rate, device, batch size | Yes, content-hashed |
| **Training recipe** | Training program and its arguments, optimiser(s), parameter groups, LR schedule(s), loss terms and weights, batch size (global), epochs/steps, gradient accumulation, precision policy, clipping, checkpoint policy, early stopping, evaluation schedule, metrics, seeds, data bindings (which dataset split feeds which graph input) | Hostnames, GPU counts, parallelism degrees | Yes, content-hashed |
| **Run spec** | Compute target or pool, number of nodes and devices, accelerator type, parallelism strategy (DDP/FSDP/TP/PP degrees), container image, priority, budget, max wall time, retry policy | Hyperparameters | Stored per run, hash recorded |

Decision: **where does the global batch size live?**

- *Alternative A: in the recipe as the global batch.* The platform derives `per_device_batch × devices × accumulation`. Changing the hardware then leaves the optimisation semantics unchanged.
- *Alternative B: per-device batch in the run spec.* This is simpler for users who think in GPU terms, but moving a run to more GPUs silently changes the learning dynamics.
- *Recommendation: A.* The recipe stores `global_batch_size`. It may also store `micro_batch_size` as a hint. The launcher solves for accumulation steps from the devices it gets, and records the resolved values in the run's reproducibility record ([d16](d16-storage-and-experiments.md)). If the global batch cannot be divided evenly, validation fails before scheduling.

The precision policy belongs in the recipe because it changes numerics. Whether the hardware supports it (bf16 needs Ampere-class or newer NVIDIA GPUs, or recent CPUs) is checked against the run spec at validation time ([d09](d09-graph-ir.md) device checks).

### 2.1 Recipe schema sketch

```yaml
recipe_version: 1
program: builtin.supervised            # or builtin.gan, builtin.diffusion, builtin.hf_causal_lm, custom:<component-id>@<version>
program_args: {}
data:
  train: {dataset: ds_abc@v7, split: train, inputs: {x: image, y: label}}
  eval:  {dataset: ds_abc@v7, split: validation}
  loader: {num_workers: 4, shuffle: true, drop_last: true}
objective:                               # used by programs that support declarative losses
  losses:
    - {name: ce, fn: cross_entropy, inputs: {logits: model.out, target: batch.y}, weight: 1.0}
optimizers:
  main:
    params: {submodel: model, groups: [{match: "*.bias|*norm*", weight_decay: 0.0}]}
    type: adamw
    lr: 3.0e-4
    betas: [0.9, 0.95]
    weight_decay: 0.1
    schedule: {type: cosine, warmup_steps: 500, min_lr_ratio: 0.1}
batching: {global_batch_size: 256, micro_batch_size: 32}
duration: {max_steps: 20000}            # or {epochs: 10}
precision: {param_dtype: float32, compute_dtype: bfloat16, grad_scaler: auto}
clipping: {max_norm: 1.0}
checkpoint: {every_steps: 1000, keep_last: 3, keep_best: {metric: val/loss, mode: min}, async: true}
early_stopping: {metric: val/loss, mode: min, patience_evals: 5, min_delta: 0.001}
eval: {every_steps: 500, metrics: [accuracy, loss]}
seeds: {global: 1234, data_order: 1234, deterministic: false}
logging: {every_steps: 10, log_grad_norm: true, log_lr: true}
```

All of these fields already exist in some form in `core/engines/ml/training/config.py` (`optimizer`, `scheduler`, `max_grad_norm`, `fp16`, `early_stopping_*`, `save_total_limit`). The recipe replaces that file as the source of truth. The existing pipeline training stage becomes a thin adapter that builds a recipe from its current fields, so saved pipelines keep working.

---

## 3. The training loop abstraction: `TrainingProgram`

### 3.1 Why one fixed loop fails

The spec requires training that is not plain supervised learning. These regimes break a single `forward → loss → backward → step` loop:

| Regime | What breaks the standard loop |
|---|---|
| GAN | Two optimisers and alternating updates (n_critic steps). Some parameters are frozen per phase. Gradient penalties need double backward. |
| Diffusion / flow matching | The loss is computed on noised inputs at sampled timesteps or interpolants. Needs an EMA copy of weights. Evaluation is sampling (many forward passes), not a loss. |
| Contrastive (SimCLR, CLIP) | Augmented pairs, large effective batch, all-gather of embeddings across ranks for negatives. |
| Multi-task | Several heads and data sources, loss weighting (static, uncertainty-based, GradNorm), per-task sampling ratios. |
| RL-style (policy gradient, RLHF-like) | Data is generated by the model in the loop (rollouts). Has reward models and several networks (policy, value, reference). |
| Knowledge distillation | A frozen teacher sub-model in `eval()` mode, a temperature-scaled loss. |
| Meta-learning | Inner and outer loops, higher-order gradients. |

### 3.2 Interface

A **TrainingProgram** owns the *step semantics*. The **Runner** owns everything around the step: device placement and wrapping (DDP/FSDP), precision context, gradient accumulation bookkeeping, clipping, checkpoint save/restore, the eval schedule, early stopping, metrics transport and control polling.

```python
class TrainingProgram(Protocol):
    """Step semantics for one kind of training. Stateless across processes except via state_dict()."""

    def setup(self, ctx: "RunContext") -> None:
        """Build sub-models from the graph, optimisers/schedulers from the recipe, losses, EMA, etc.
        Must call ctx.prepare(...) on modules and optimisers so the Runner can wrap them (DDP/FSDP, precision)."""

    def train_step(self, batch: Any, step: "StepInfo") -> "StepOutput":
        """One optimisation step (may contain several forward/backward passes and optimiser steps).
        Returns scalar metrics; heavy outputs go through ctx.log_artifact."""

    def eval_step(self, batch: Any, step: "StepInfo") -> "StepOutput":
        """Evaluation on one batch; aggregated by the Runner across batches and ranks."""

    def on_eval_end(self, aggregated: dict) -> dict:            # optional
        """E.g. compute FID from accumulated features, or generate samples."""

    def state_dict(self) -> dict:
        """Everything not owned by ctx-prepared objects: EMA weights, GAN phase counters, replay buffers, RNG streams."""

    def load_state_dict(self, state: dict) -> None: ...
```

```python
class RunContext:
    # wiring
    graph: "GeneratedModelPackage"     # codegen output for the MGIR version (d12): build("generator") etc.
    recipe: "TrainingRecipe"
    dist: "DistInfo"                   # rank, world_size, local_rank, device, mesh
    # wrapping
    def prepare(self, *objs): ...      # DDP/FSDP wrap, move to device, register for checkpointing
    def backward(self, loss, optimizer=None): ...   # handles grad scaler, accumulation no_sync
    def optimizer_step(self, optimizer, scheduler=None, clip: bool = True): ...
    def autocast(self): ...            # precision context from the recipe
    def all_gather(self, tensor): ...
    # telemetry and control (generalised RunHooks)
    def log_metrics(self, metrics: dict, step: int, scope: str = "train"): ...
    def log_artifact(self, name: str, obj_or_path, kind: str): ...   # sample images, audio, tables
    def report_progress(self, fraction: float, message: str): ...
    def check_control(self) -> "ControlSignal": ...  # NONE | PAUSE | STOP | CHECKPOINT_NOW | PREEMPT
```

Design rules:

1. **Explicit optimiser calls.** `train_step` calls `ctx.backward` and `ctx.optimizer_step` itself. This is the Lightning "manual optimisation" style and Fabric's model. GAN and RL programs need this, and supervised programs pay only two lines. The Runner still owns accumulation: `ctx.backward` disables gradient synchronisation (`no_sync`) on non-boundary micro-steps, and `ctx.optimizer_step` is a no-op until the boundary.
2. **Sub-models come from the graph.** The MGIR declares named sub-models ([d09](d09-graph-ir.md)). A GAN graph exposes `generator` and `discriminator`; the program asks for them by name. This keeps "architecture" in the graph and "how to train it" in the program.
3. **Everything checkpointable goes through `prepare` or `state_dict`.** The Runner can then write a complete checkpoint without knowing the program.
4. **Programs never touch processes, devices or networks.** They see `ctx.dist` for rank-aware logic (for example contrastive all-gather), but launching, rendezvous and parallel wrapping belong to the Runner and launcher ([d14](d14-distributed-orchestration.md)).

### 3.3 Built-in and custom programs

| Program | Notes | Difficulty |
|---|---|---|
| `builtin.supervised` | Declarative losses from the recipe (`objective.losses`). Covers classification, regression, segmentation, seq2seq and multi-task with static weights. | Straightforward |
| `builtin.hf_causal_lm`, `builtin.hf_masked_lm` | Ports the current `core/engines/ml/modalities/text/trainer.py` behaviour (section 4). For Model Studio graphs, built as the loop programs `language_modeling` and `masked_language_modeling` (`model_studio/language.py`, B3/B4, ISS-0586): one int64 input `[B, T]`, logits `[B, T, V]` first, any further scalar outputs (an MoE `aux_loss`) added times `aux_weight`; the corpus is encoded by `ml/modalities/text/codec.py` (the `tokenizer_path` option or the step's wired tokenizer, else UTF-8 bytes with end-of-text, mask and padding ids), joined with end-of-text and cut into windows of `block_size` (default: the input's `T` or its symbol's `max`); next-token loss with the shift, or BERT masking (15 %, 80/10/10, special tokens never picked, fixed masks for validation); metrics `loss`, `perplexity`, `token_accuracy`; the model folder keeps `tokenizer/` and `spec.json` records it. Windows, the validation split, BERT masking and the scoring live in `ml/modalities/text/windows.py`, so evaluation scores exactly the windows training held out (B6: perplexity, loss and token accuracy, plus greedy sample continuations of causal models; ISS-0588) | Straightforward |
| `records` (several named inputs) | Built 2026-12-26 (C1, ISS-0591, `model_studio/records_program.py`): each graph input reads a record field (`input_map` `input:field|…`, else the same name): numbers and lists reshaped to the input, text tokenized to an int64 `[B, T]` input, an image file under the dataset folder for a float `[B, C, H, W]` input. Classification or regression on `target_field` (the step's target column). Every output reaches the objective graph (one input per output, then the target); without one, the first output is scored and further scalar outputs are added times `aux_weight`. `spec.json` (kind `records`) lists each input's field and encoding, and `graph_runtime.field_array` encodes records the same way in evaluation and in the server (`/predict` with `records`, images base64). ONNX export is refused (one float input only); int8, pruning and bf16 work. Since 2026-12-27 also graphs (networks): a `[u, v]` link list feeds a `[B, N, N]` input, node rows and the node mask are padded, a folder of graph files is read directly, and a list of labels trains one answer per node (`spec.level: node`) | Straightforward |
| `seq2seq` (encoder-decoder) | Built 2026-12-26 (C2, ISS-0592, `model_studio/seq2seq_program.py`): the last input is the decoder ids `[B, T]`, every input before it a source (since 2026-12-27: a text `[B, S]`, a picture `[B, C, H, W]`, a clip `[B, C, T, H, W]` (since 2026-12-28) or numbers, read from record fields like the `records` program and listed in `spec.inputs`), and logits `[B, T, V]` come first; `source_field` or `input_map`, and `target_field`; teacher forcing with the target shifted right behind a start token (the padding id, as T5) and end of text appended, padding not scored. Validation: `loss`, `perplexity`, `token_accuracy`, then greedy `bleu` (corpus BLEU-4, `evaluation/captioning.bleu`) and `exact_match` on up to 256 pairs. Encoding and greedy decoding are `graph_runtime.source_arrays` / `target_arrays` / `greedy_decode`, shared with evaluation and serving | Straightforward |
| `builtin.gan` | Args: `n_critic`, loss variant (non-saturating, hinge, WGAN-GP), EMA of the generator | Substantial engineering (stability defaults, GP double-backward under FSDP) |
| `builtin.diffusion` | DDPM/v-prediction/epsilon objectives; noise schedule as program args; EMA; sampling-based eval hook. Could wrap the `diffusers` schedulers. | Substantial engineering |
| `builtin.flow_matching` | Rectified flow / conditional flow matching objective; ODE sampler for eval. Built as `flow_matching` (`generative.py` of the `modelwright-generative` plugin, 2026-12-23): the diffusion graph contract, straight paths from noise, uniform `t` scaled by `time_scale` for the timestep embedding, Euler sampler with `steps`; no EMA default or logit-normal time sampling yet | Substantial engineering |
| `builtin.contrastive` | InfoNCE/CLIP loss with cross-rank gather | Straightforward to Substantial (gather semantics under FSDP) |
| `builtin.distillation` | Built 2026-12-28 as an option of supervised graph training, not a program (`model_studio/distillation.py`, `TrainingConfig.distillation`). `logits`: `(1 - alpha) * task + alpha * T^2 * KL` against a trained graph model (squared error for regression). `features`: mean squared error between one layer of each, through a learned layer when the widths differ, which is not saved. `self`: the teacher is a moving average of the student. The teacher is `teacher_model` (a folder, or the model of an earlier training step; not an input of the step while distillation is off) and must have the same task, classes and input. It reads each batch normalised as in its own training. With `logits` the kept epoch is the one with the lowest `val_distill_loss`: judged by wrong labels, a good student would lose to an untrained one. In a trial with 40% wrong labels, `logits` scored 98% on the true ones, `features`, `self` and no teacher 67%. Refused with FSDP, scikit-learn graphs and the other programs | Straightforward |
| `custom:<component>` | A user-written class implementing `TrainingProgram`, registered as a component ([d18](d18-api-and-plugins.md)), run only inside the job sandbox ([d17](d17-security-and-isolation.md)) | Straightforward interface; sandboxing is Substantial engineering |
| RL-style (PPO, GRPO-like) | Rollout generation inside the step; may need separate inference workers | Substantial engineering. Large-scale RLHF with separate actor and learner fleets is out of scope for the MVP. |

**Visual authoring of training logic.** A custom program can be written in code, or in a restricted "training graph" built from nodes such as `sample_noise`, `forward(submodel)`, `loss`, `backward`, `step(optimizer)` and `ema_update`. The training graph is a **Research** item. Representing control flow (alternating phases, conditionals on step counters) visually without rebuilding a programming language is open. Recommendation: ship code-based custom programs plus parameterised built-ins first. Revisit visual loops after user feedback ([d20](d20-risks-and-research.md)).

### 3.4 Runner loop (simplified)

```python
def run(program, ctx, loaders, recipe):
    restore_if_any(ctx, program)                       # latest committed checkpoint (d15)
    for step in ctx.steps(start=ctx.resume_step):
        sig = ctx.check_control()
        if sig is STOP:
            break
        if sig in (PAUSE, PREEMPT, CHECKPOINT_NOW):
            save_checkpoint(ctx, program)
            if sig is PREEMPT:
                return Exit.PREEMPTED
            if sig is PAUSE:
                wait_until_resumed(ctx)                # see 4.2: GPU-holding vs releasing pause
        out = program.train_step(next(loaders.train), ctx.step_info(step))
        ctx.log_metrics(out.metrics, step)
        if recipe.eval.due(step):
            agg = evaluate(program, ctx, loaders.eval)
            ctx.log_metrics(agg, step, scope="val")
            if early_stopper.update(agg):
                break
        if recipe.checkpoint.due(step):
            save_checkpoint(ctx, program)
    save_checkpoint(ctx, program, final=True)
```

---

## 4. Generalising the existing trainer and `RunHooks`

### 4.1 Mapping

| Today | Becomes |
|---|---|
| `RunHooks.report(pct, msg, metrics)` | Split into `ctx.report_progress` (coarse progress for the pipeline UI) and `ctx.log_metrics` (time-series points). A compatibility shim keeps `RunHooks` working for the current handlers. |
| `RunHooks.control()` → `"paused"/"stopped"` | `ctx.check_control()` returning a typed signal. Adds `CHECKPOINT_NOW` and `PREEMPT`. Backed by the same `RunControls` (in-process, or Redis hash `pipeline:controls`), with a new `run:{run_id}` scope next to `execution:`/`node:`. |
| `Live(TrainerCallback)` | `HFTrainerBridge(TrainerCallback)`, which translates HF callbacks into `RunContext` calls. Used by `builtin.hf_*` programs. |
| `save_strategy="no"`, checkpoints deleted | Checkpoint policy from the recipe. HF `save_steps`/`save_total_limit` for the HF programs; Runner-managed checkpoints for the others. The checkpoint is committed to object storage ([d16](d16-storage-and-experiments.md)). |
| `LMTrainingParams.n_layer/n_head/n_embd` | Become an MGIR graph template ("GPT-2 small-config") or a `pretrained_import` graph node ([d09](d09-graph-ir.md)). Removed from the recipe. |
| `LMTrainingParams.device` | Moves to the run spec |
| `history[-200:]` in the summary | Full metric stream to the tracker. The summary keeps final values only. |
| `core/engines/ml/training/config.py` dead fields | Folded into the recipe schema and actually wired (fp16/bf16 → precision policy, `max_grad_norm` → clipping, early stopping → `EarlyStoppingCallback` for HF programs or Runner logic otherwise, `use_mlflow` → tracker interface) |

### 4.2 Pause semantics

Today "pause" sleeps inside the training thread and keeps the model in memory and on the GPU. That is fine on a laptop. On a shared cluster it holds GPUs idle. Two pause modes:

- **Soft pause** (default on dedicated or local resources): the current behaviour. Resume is instant.
- **Release pause** (default on shared pools): checkpoint, exit with `PAUSED`, release the allocation. Resume re-queues the job, and it restores from the checkpoint. Preemption ([d15](d15-scheduling-and-recovery.md)) uses this path.

Difficulty: soft pause is Straightforward. Release pause depends on complete checkpoints (program `state_dict`, data loader position, RNG), which is Substantial engineering.

### 4.3 Multi-process control

Under DDP every rank must make the same control decision on the same step, or ranks deadlock in collectives. Rank 0 reads `check_control()`. It broadcasts a small integer tensor to all ranks every N steps, the "control sync interval", default the logging interval. Every rank acts on the broadcast value. Metrics are reduced to rank 0 before logging, except per-rank system metrics.

---

## 5. Execution backends

Decision: **what drives the inner loop?**

| Option | Strengths | Weaknesses |
|---|---|---|
| **Plain PyTorch loop (own Runner)** | Full control and transparent. Maps directly onto generated code, which matters for the export-as-standalone-project requirement ([d12](d12-codegen-and-sync.md)). No framework lock-in. | We implement precision, accumulation, wrapping and checkpointing ourselves, which is the most code. |
| **HF `Trainer`** | Already used and working. Best for HF models, PEFT and LoRA. Rich features (FSDP/DeepSpeed via Accelerate). | Built around supervised `compute_loss`. Custom loops mean subclassing and overriding internals. Opinionated about datasets and collators. A poor fit for GANs and diffusion. |
| **Lightning Fabric** | Thin layer: `setup`, `backward`, precision, strategies (DDP, FSDP, DeepSpeed). The user owns the loop, which matches `TrainingProgram`. | Extra dependency and abstraction. Its FSDP and tensor-parallel support follows upstream PyTorch with some lag. Not all PyTorch-native parallel APIs are exposed. |
| **HF Accelerate** | Similar thin layer, widely used. FSDP/DeepSpeed configs. HF Trainer uses it internally. | Configuration-file-centric launch model. Overlaps with Fabric. |
| **PyTorch Lightning (full Trainer)** | Batteries included | Imposes `LightningModule` structure on generated code; that structure is heavy for exported projects. |

**Recommendation:**

- Build the platform **Runner on plain PyTorch**, with a small internal "strategy" layer: `SingleDevice`, `DDP`, `FSDP2` and later `TP/PP` via DeviceMesh. It uses PyTorch-native APIs (`torch.amp`, `DistributedDataParallel`, `torch.distributed.fsdp.fully_shard`, `torch.distributed.checkpoint`). The `RunContext` methods look like Fabric's on purpose, so swapping in Fabric as the strategy layer stays possible if maintaining our own becomes a burden.
- Keep **HF Trainer as an adapter** behind `builtin.hf_*` programs. The current LM path keeps working and HF/PEFT users get its ecosystem. The bridge maps HF callbacks onto `RunContext`.
- Do not adopt the full PyTorch Lightning Trainer.

Why not Fabric outright: generated code must run without the platform ([d12](d12-codegen-and-sync.md)). The exported project ships a ~500-line `runner.py` that depends only on PyTorch. Exporting Fabric code would also be acceptable, so this is a soft preference. Revisit if the strategy layer grows past what one engineer can maintain.

---

## 6. Hardware and parallelism

### 6.1 Strategy matrix

| Setting | Mechanism | Library | When to choose | Difficulty |
|---|---|---|---|---|
| Single CPU | Plain loop, `torch.set_num_threads` | PyTorch | Small models, tests, today's default | Straightforward |
| Single GPU (CUDA, ROCm, Apple MPS) | `.to(device)`, autocast | PyTorch | Most users. MPS has op coverage gaps and no bf16 autocast on older macOS versions, so the platform must test per op. | Straightforward (MPS caveats) |
| Multi-GPU, one node: data parallel | `DistributedDataParallel`, one process per GPU | `torch.distributed` (NCCL) | Model + optimiser state fits on one GPU | Straightforward |
| Fully sharded | FSDP2 `fully_shard` (per-parameter DTensor sharding) or DeepSpeed ZeRO-2/3 | PyTorch FSDP2 / DeepSpeed | Model + optimiser state does not fit in one GPU, roughly above 1–2B parameters on 24–80 GB cards | Substantial engineering (wrapping policy derived from the graph, sharded checkpoints, mixed precision interplay) |
| Tensor parallel | DTensor + `torch.distributed.tensor.parallel.parallelize_module` with column/row-wise plans | PyTorch (torchtitan as reference) / Megatron-Core | Very wide layers. Needs fast intra-node interconnect (NVLink). Mainly >10B-parameter transformers. | Substantial engineering for transformer blocks with known plans. **Research** for automatic plans on arbitrary graphs. |
| Pipeline parallel | `torch.distributed.pipelining` (PiPPy upstreamed; GPipe/1F1B/interleaved schedules) or DeepSpeed pipeline | PyTorch / DeepSpeed | Models too deep for one node's memory, or cross-node when TP is too chatty | Substantial engineering. Automatic stage splitting with balanced cost on arbitrary graphs is **Research**-grade. |
| 2D/3D (FSDP × TP × PP) | DeviceMesh with named dims | PyTorch | Frontier-scale only | Substantial engineering; few platform users need it |
| Multi-node | Any of the above across hosts via `torchrun` rendezvous or Ray Train ([d14](d14-distributed-orchestration.md)) | torchrun / Ray Train | Beyond one machine | Substantial engineering (networking, failure handling) |
| Federated | Separate module (Flower), not a strategy of this Runner ([d14](d14-distributed-orchestration.md) §7) | Flower | Data cannot leave devices | Substantial engineering + Research |

### 6.2 How the graph helps

Because the model is an MGIR graph rather than opaque code, the platform knows things code-first tools must guess:

- **FSDP wrapping units.** Repeated subgraphs, such as "transformer block ×24", are the natural `fully_shard` units. The codegen emits them as distinct module classes so a wrap policy by class works ([d12](d12-codegen-and-sync.md)).
- **TP plans.** For known block types (attention, MLP) the component library can ship a TP plan per component: which `Linear` is column-wise and which row-wise. Arbitrary custom components get no TP; the validator says so.
- **PP split points.** The graph's topological order and per-node cost estimates ([d15](d15-scheduling-and-recovery.md) §2) give candidate split points. Graphs with long skip connections across a split, such as U-Nets, are poor PP candidates; the validator warns.

Recommendation for the MVP: single device, DDP and FSDP2 only. TP and PP stay behind an "advanced" flag, limited to transformer-family graphs built from library blocks with shipped plans. DeepSpeed is offered only through the HF adapter (HF Trainer + Accelerate config), to avoid a second strategy implementation in the Runner.

### 6.3 Data loading under distribution

- A `DistributedSampler`-equivalent shards indices by rank. For streaming or iterable datasets ([d11](d11-data-pipeline-architecture.md)), shard by (rank, worker id) at the shard-file level.
- The loader position (epoch, sample offset, sampler seed) goes into the checkpoint, so a resumed run does not repeat or skip data. This is Straightforward for map-style datasets. For streaming datasets it is Substantial engineering, and needs resumable readers. `torchdata`'s `StatefulDataLoader` targets this; check its maturity at implementation time.
- Data must be close to compute. Workers read from object storage through a local cache ([d16](d16-storage-and-experiments.md)), not from the API's `data/` mount as today.

---

## 7. Mixed precision

| Mode | Mechanism | Caveats |
|---|---|---|
| fp32 | none | Baseline |
| bf16 autocast | `torch.autocast(device_type, dtype=torch.bfloat16)` | No loss scaling needed. Needs Ampere+ (NVIDIA), recent AMD, or a CPU with bf16 support. On MPS, support depends on OS and PyTorch version. |
| fp16 autocast | autocast + `torch.amp.GradScaler` | Needs loss scaling. With several optimisers (GAN), use one scaler per loss/optimiser pair or a shared scaler with care. `ctx.backward(loss, optimizer)` handles this. |
| Pure bf16 params (no fp32 master) | Cast the model | Memory-saving. Hurts convergence for small updates; offer only with Kahan-summation or stochastic-rounding optimisers, if at all. |
| FSDP mixed precision | `MixedPrecisionPolicy(param_dtype, reduce_dtype)` in FSDP2 | `reduce_dtype=float32` is safer for gradient reduction |
| FP8 | TransformerEngine or `torchao` float8 training | Hopper/Blackwell only. Per-layer applicability. Treat as experimental. |

The precision policy in the recipe is `{param_dtype, compute_dtype, reduce_dtype, grad_scaler: auto|on|off}`. `auto` enables the scaler only for fp16. The validator rejects policies the target hardware cannot run.

Difficulty: bf16/fp16 autocast is Straightforward. FP8 is Substantial engineering. Precision-aware custom components (ops that must stay fp32, such as softmax in custom attention or the logsumexp in losses) need a component-level `precision: keep_fp32` flag that codegen honours: Straightforward.

---

## 8. Determinism and reproducibility

What the platform can guarantee, and what it cannot:

| Level | How | Guarantee |
|---|---|---|
| **Recorded** (always) | Store graph hash, recipe hash, dataset manifest hash, container image digest, lockfile hash, seeds, resolved batch/accumulation, hardware (GPU model, driver, CUDA, NCCL versions), world size ([d16](d16-storage-and-experiments.md) §8) | The run can be *re-run* in the same configuration |
| **Seeded** (default) | `torch.manual_seed`, `numpy`/`random` seeds per rank (`global_seed + rank` for augmentation, shared seed for init); `DataLoader(generator=...)` and `worker_init_fn` seeding; sampler seed per epoch | Statistically equivalent runs; same data order |
| **Deterministic** (opt-in, `seeds.deterministic: true`) | `torch.use_deterministic_algorithms(True)`, `torch.backends.cudnn.benchmark=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8` | Bitwise repeatable **on the same hardware, software stack and world size**. Slower, sometimes 10–30%, workload dependent. Some ops raise errors in deterministic mode; the validator should surface which graph nodes are affected. |

Caveats to show users plainly:

- Bitwise equality does not survive a change in GPU model, CUDA/cuDNN version, world size, or the number of micro-batches (floating-point reduction order changes). Elastic resizing ([d15](d15-scheduling-and-recovery.md)) therefore breaks bitwise reproducibility by design.
- NCCL all-reduce is not guaranteed bitwise deterministic across topologies.
- Atomics in scatter/index ops, and some fused attention kernels, are non-deterministic on GPU.
- Resuming from a checkpoint reproduces the uninterrupted run only if RNG states (CPU, CUDA per device, sampler, data-loader workers) are checkpointed. The Runner does this; custom programs must put their own RNG streams in `state_dict`.

Difficulty: Recorded and Seeded are Straightforward. Bitwise-deterministic resume across failures is Substantial engineering. Cross-hardware bitwise equality is not a goal (no known solution at reasonable cost).

---

## 9. Checkpointing and early stopping

- **Contents:** model state (sharded with `torch.distributed.checkpoint` under FSDP, a plain `state_dict` otherwise), optimiser(s), scheduler(s), grad scaler(s), program `state_dict` (EMA, counters), data loader state, RNG states, step/epoch, and metric state for early stopping and best-k.
- **Write path:** write to local disk on each rank, then upload to object storage under `checkpoints/<run_id>/<step>/`, then commit with a manifest written last. That manifest is the "exactly-once artifact commit" in [d15](d15-scheduling-and-recovery.md) §6. Async checkpointing (snapshot to CPU memory, upload in background) reduces the stall. PyTorch DCP has an async save API; its maturity for our use should be confirmed.
- **Retention:** `keep_last`, `keep_best` and `keep_every_n` from the recipe, enforced by the tracker service, not by the training process ([d16](d16-storage-and-experiments.md) §7).
- **Early stopping:** the Runner tracks `{metric, mode, patience, min_delta}` on eval results. On trigger it saves a final checkpoint and marks the run `completed(early_stopped)`. The best checkpoint is tagged so the registry can pick it.
- **Format for export:** at the end, the best or final checkpoint is consolidated into a single `safetensors` file plus the MGIR version. This is what the registry stores ([d16](d16-storage-and-experiments.md) §9).

Difficulty: single-process checkpointing is Straightforward. Sharded and async checkpointing with exact data-loader resume is Substantial engineering.

**What is built (single process, ISS-0002):**

| | Language models (`core/engines/ml/modalities/text/trainer.py`) | Graph models (`core/engines/model_studio/trainer.py`) |
|---|---|---|
| Optimizer | `adamw`, `sgd`, `adafactor` → `TrainingArguments.optim` | `adamw`, `sgd` (adafactor is refused). Both also take the other torch optimizers and `muon` (`ml/training/muon.py`: Muon on weight matrices, AdamW on embeddings, convolutions, norms and biases; not with FSDP or DeepSpeed, which split the matrices) |
| Schedule | `cosine`, `linear`, `constant` after `warmup_ratio` | `cosine`, `linear`, `constant` |
| Gradient clip | `max_grad_norm` | `clip_grad_norm_` |
| Mixed precision | `no`, `fp16` (GPU only; on CPU it trains in fp32 and the summary says so), `bf16` | fp32 |
| Early stopping | evaluations without a lower eval loss (`early_stopped` in the result) | epochs without improvement; best weights restored |
| Checkpoints | every `checkpoint_steps` (0 = only when stopped), `save_total_limit` kept; HF `checkpoint-N` folders hold optimizer, scheduler and RNG state | `checkpoint.pt` after each epoch and on stop (model, optimizer, scheduler, best state, history, graph revision); removed when the run finishes |
| Resume | `resume_from` = output folder of a stopped step; continues from its latest `checkpoint-N` | `resume_from` = output folder or `checkpoint.pt`; refused when the graph revision differs; an interrupted epoch is repeated |

A stopped training step reports `checkpoint` in its outputs; the Runs tab offers "Resume training from its checkpoint", which
puts a training stage with `resume_from` set into the builder. Graph checkpoints are loaded with `weights_only=True`; the
history travels as a JSON string so that holds. Not built: RNG state for graph runs, retention by the tracker, object storage.

---

## 10. Metrics streaming to the UI (live loss graphs)

Today progress travels as text: handler `report()` → Redis pub/sub channel `shared-memory:progress` (remote workers) or in-process → orchestrator → WebSocket.

As implemented (slice 1, 2026-12-18): `BaseHandler._run_with_progress` turns each report's metrics into a point (`core/pipeline/engine/metric_series.py`: one vocabulary, `train_loss`, `val_loss`, `val_accuracy`, `val_r2`, `val_perplexity`, keyed by `step`) before throttling, and keeps up to 400 points in `job.metadata["metric_series"]` (thinned by halving). The step summary of `/pipelines/executions` carries it, so the run store keeps it with the run history, and the Runs tab draws a loss chart and a task-metric chart (`TrainingCharts.jsx`, with a table view) from the 2 s poll. In `shared_memory` mode the worker publishes each report as a "stage" event with the step's status and series, and the API applies it to its job while the step runs (ISS-0040, fixed). The target below (a metrics table, WebSocket deltas, rank-0 sampling) is still open. Each step in that summary also carries `started_at` and `ended_at` (from the node), which the Runs tab draws as a step timeline (`StepTimeline.jsx`); they travel in the stored run snapshot, so no migration was needed.

Target path:

```mermaid
sequenceDiagram
  participant P as Training rank 0
  participant A as Node agent (sidecar)
  participant R as Redis stream run:{id}:metrics
  participant I as Metrics ingester (control plane)
  participant T as Tracker (MLflow behind interface)
  participant DB as Postgres (downsampled)
  participant W as WebSocket hub
  participant UI as Browser chart
  P->>P: ctx.log_metrics() buffers in memory
  P->>A: flush every 1–2 s (local socket or file)
  A->>R: XADD batch (bounded MAXLEN)
  I->>R: XREADGROUP
  I->>W: push to subscribers of run {id}
  W->>UI: incremental points
  I->>T: log_batch (async, retried)
  I->>DB: store downsampled series (d16)
```

- **Batching.** Training never blocks on the network. `log_metrics` appends to an in-memory ring buffer. A background thread flushes it, and if the transport is down, points are dropped with a counter rather than stalling the step. The final summary values are always written.
- **Why a sidecar or agent hop:** the training process runs in a sandbox with restricted networking ([d17](d17-security-and-isolation.md)). The node agent ([d14](d14-distributed-orchestration.md) §3) is the only component that talks to the control plane.
- **UI.** The chart subscribes to `run:{id}` over the existing WebSocket manager (`backend/api/websocket`). On open, it loads history from the tracker or Postgres at a resolution matched to the chart width, then appends live points. Several runs can be overlaid for comparison ([d16](d16-storage-and-experiments.md) §6).
- **System metrics** (GPU util, VRAM, power, CPU, RAM, network) are sampled by the node agent, not by the training process, and tagged with run, rank and device.
- **Rich artifacts** (sample images, generated audio, confusion matrices) go through `ctx.log_artifact`, stored in object storage. The UI receives only a reference.

Difficulty: Straightforward for scalars at modest rates. Substantial engineering for high-cardinality metrics (per-layer gradient norms on large models, many ranks) where downsampling and retention matter ([d16](d16-storage-and-experiments.md) §6.2).

---

## 11. Job lifecycle from the training perspective

```mermaid
stateDiagram-v2
  [*] --> Validating: submit (graph+recipe+run spec)
  Validating --> Rejected: shape/device/memory errors (d09, d15)
  Validating --> Queued
  Queued --> Provisioning: scheduler grants resources (d15)
  Provisioning --> Running: containers up, rendezvous complete
  Running --> Checkpointing: due / control / preempt
  Checkpointing --> Running
  Running --> Paused: release-pause
  Paused --> Queued: resume
  Running --> Recovering: worker lost / NCCL timeout
  Recovering --> Provisioning: restart from last committed checkpoint
  Running --> Succeeded
  Running --> Stopped: user stop
  Running --> Failed: retries exhausted / non-retryable error
```

This diagram is the training view. The canonical run states are the ones in [d07](d07-module-architecture.md)
(`runs/state.py`), and the training view maps onto them as follows:
- `Validating` happens while a run is a `draft`, and `Rejected` leaves it a draft that has validation errors;
- `Checkpointing` is a sub-state of `running`, recorded as a `run.checkpoint_saved` event;
- `Stopped` is `cancelled`.

The Runner process inside the container is started by a launcher entry point:

```
python -m platform_runtime.launch --run-id R --attempt N --manifest s3://.../runs/R/attempt-N/launch.json
```

The manifest contains resolved graph code package digest, recipe, dataset bindings, and dist config. Under multi-process strategies the launcher is invoked by `torchrun` or by a Ray Train worker ([d14](d14-distributed-orchestration.md) §5). The same entry point works on a laptop without any cluster, which is how the existing in-process worker pool will run it in the MVP.

---

## 12. Capability classification summary

| Capability | Class |
|---|---|
| Recipe / graph / run-spec separation with schema and validation | Straightforward |
| Wiring dead config fields (optimiser, scheduler, clipping, fp16/bf16, early stopping, checkpoints) | Straightforward |
| `TrainingProgram` interface, Runner, built-in supervised and HF adapters | Substantial engineering (moderate) |
| GAN, diffusion and flow-matching built-ins with sane defaults | Substantial engineering |
| User custom programs in a sandbox | Substantial engineering ([d17](d17-security-and-isolation.md)) |
| Visual (graph-based) authoring of custom training loops | Research |
| Single CPU / single GPU / DDP | Straightforward |
| FSDP2 with graph-derived wrapping, sharded checkpoints | Substantial engineering |
| Tensor/pipeline parallel for library transformer blocks | Substantial engineering |
| Automatic TP/PP plans for arbitrary graphs | Research |
| Exact resume (data position, RNG) under FSDP and streaming data | Substantial engineering |
| Cross-hardware bitwise reproducibility | Not pursued |
| Live metric streaming to UI | Straightforward (scalars); Substantial engineering (high volume) |

## 13. Migration steps

1. Introduce the `TrainingRecipe` and `RunSpec` schemas. Write an adapter from the current `TrainingConfig`/`LMTrainingParams` so existing pipelines run unchanged.
2. Wrap `train_language_model` as `builtin.hf_causal_lm`/`hf_masked_lm`. Replace `Live` with `HFTrainerBridge`. Enable `save_strategy="steps"` and stop deleting checkpoints; commit them to the artifact store.
3. Add the plain-PyTorch Runner with the `SingleDevice` strategy and `builtin.supervised`, driven by codegen output from MGIR ([d12](d12-codegen-and-sync.md)).
4. Add the metrics stream (`run:{id}:metrics`) and the live chart.
5. Add the DDP strategy (single node, then multi-node via [d14](d14-distributed-orchestration.md)), then FSDP2.
6. Add GAN/diffusion/flow built-ins and custom programs once sandboxed execution exists.

## 14. Sweeps, checkpoint retention, recipe estimates and step resources (built 2026-12-19)

Tables in Alembic revision `0013` (D22 §3.1): `sweeps`, `sweep_trials`, `step_resource_samples`, `project_settings`.
`sweep_trials` has one column more than D22: `intermediate_values` (JSON, the objective per epoch), which the pruner
compares across trials.

### 14.1 Sweeps (`core/features/sweeps/`)

- **Packages:** `models` (states, strategies, errors), `space` (search spaces and strategies), `pruner`, `store`,
  `runner` (one sweep's loop), `views` (contracts), `service` (what `api/routes/sweeps.py` calls), `ports` (protocols
  for the orchestrator and recipes; implemented in `controllers/sweep_adapters.py`, wired in `dependencies/training.py`).
- **Trials are pipeline executions.** Each trial is a training pipeline of the recipe (no evaluation step) with the
  trial's parameters laid over the recipe's settings, named `<sweep> · trial N`. They go through the scheduler and the
  workers like any run, and honour run pause/stop.
- **Runner:** one asyncio task per live sweep in the API process (started on create and resume, resumed at startup
  for sweeps left running or paused). Every 5 s, under the sweep's lock (shared with pause/resume/stop), it reads each live
  trial's run: the objective per epoch from the training step's `metric_series`, epochs done, and the run's status.
  A completed run completes the trial with its last objective value; a failed, cancelled or vanished run fails it.
  It then starts trials up to `parallel_trials` and `max_trials` (or the grid's end) and ends the sweep: `completed`
  when every trial finished, `failed` when 3 trials failed before any completed.
- **Strategies:** `grid` walks every combination (choice and int ranges only; at most 1000 points; `max_trials` is
  capped at the grid size). `random` draws each parameter independently, seeded by sweep id and trial number.
  `bayesian` is a Tree-structured Parzen Estimator with independent parameters (Optuna's default TPE, written in the
  stdlib): after 4 random trials, finished trials are split into the best 25 % and the rest (pruned trials count as
  bad); per parameter, 24 candidates are drawn from a Parzen density over the good values and the one with the best
  good/bad density ratio is taken. Parameter interactions are not modelled (ISS-0135).
- **Median pruner:** at epoch k ≥ `warmup_epochs`, a running trial whose objective is worse than the median of the
  other trials' values at epoch k (at least 2 of them) is pruned: its run is stopped.
- **Pause/resume/stop:** pause stops new trials and pauses running trials' runs; resume resumes them; stop stops the
  runs, marks running trials `stopped` (a state the trial contract gained) and ends the sweep.
- **Recipe revisions:** recipes keep only their newest settings, so a sweep is tied to the revision it was created on.
  When the recipe is saved again or deleted, the sweep fails (its live trials are stopped) and train-best refuses with
  409, instead of mixing settings.
- **Train best:** runs the recipe with the best completed trial's parameters (all epochs, no pruning).

### 14.2 Checkpoint retention and promotion (`core/features/checkpoints/`)

- A project policy (`GET`/`PUT /checkpoints/retention`, one `project_settings` row per project) keeps the
  `keep_best` checkpoints ranked by one charted metric and, with `keep_last`, the newest. Without a saved policy, the
  old behaviour stays: nothing is kept after a completed step (a stopped step keeps its checkpoint to resume).
  Writing the policy needs the maintainer role (`auth.action_for`).
  `PUT ...?apply_to_existing=true` also prunes the project's finished training steps now (`sweep.sweep_runs`; a running
  step is never touched, a step that did not complete keeps its newest checkpoint) and answers `swept`; the
  Checkpoints list's `project_used_bytes` adds up the checkpoints on disk of the project's recent runs (ISS-0513).
- A project **quota** (`quota_bytes` in the same `PUT`, null for none; stored with the policy) caps the checkpoints across
  the project's recent runs: when a training step ends over it, or on a save with `apply_to_existing`, the oldest
  checkpoints of finished steps are deleted until the project fits. A running step, the resume point of a step that did
  not complete and a graph's rolling `checkpoint.pt` are never deleted, so the project can stay over quota (ISS-0517).
- A **fine-tuning** step follows the same policy and quota: `checkpoint_steps` and `save_total_limit` are step settings
  (the limit applies only while the project has no active policy), and the handler prunes after every save and when the
  step completes, then enforces the quota (ISS-0518). It has no step-level policy override yet.
- The LM training handler reads the policy when a step starts. With an active policy, the trainer's
  `save_total_limit` rotation and end-of-run cleanup are off; instead `RunHooks.checkpoint_saved` prunes after every
  save (always keeping the newest, which a stopped run resumes from) and the handler prunes once more when the step
  completes. Pruned checkpoints are deleted and listed in `checkpoints/retention.json`, so the Checkpoints screen
  shows them as `pruned` with the freed bytes.
- **Promote** copies a checkpoint's model files (not optimizer, scheduler or RNG state) and the step's tokenizer to
  `<models>/promoted/<execution>/<node>/<checkpoint>/`, so later pruning cannot break the version. The copy becomes
  the next version of a registry model, and a `promoted` lineage edge (checkpoint → model) is recorded; the run store
  keeps recorded edges when it saves the run again. A graph checkpoint (`checkpoint.pt`, training state) is exported
  as a graph model: the step's finished model folder (`model.py`, `graph.json`, `spec.json`, input reference, without the
  resume point and best-k copies) with the checkpoint's weights as `weights.safetensors`, refused when the graph revision
  differs or the step never wrote its folder; `metrics.json` keeps the split and names the checkpoint (ISS-0137). A run
  with a weight average promotes the averaged weights, as its own model serves them (ISS-0512).
  With `ARTIFACT_STORE=s3` the copy is also uploaded to `promoted/<execution>/<node>/<checkpoint>` and a second
  `promoted` edge points at the `s3://` copy; the version keeps the local folder, and a failed upload registers nothing
  (503). The activity feed shows a `model_promoted` event for each promoted version (ISS-0137).

### 14.3 Recipe estimate (`core/features/training/estimate.py`)

Formula only (`basis: "formula"`): parameters from the model graph's validator or a language model's `config.json`
(local folder or the Hugging Face cache, never a download; a scratch model from its layer sizes and tokenizer);
memory = fp32 weights + optimizer state (AdamW 8, SGD 4, Adafactor ~0 bytes per parameter) + activations (the
validator's per-sample activations doubled for backward, or the LM formula of `resource_estimate`) + gradients and
0.7 GB runtime. Graph steps come from counting the dataset; LM steps depend on tokenizing, so they and the LR curve
are null/empty. Fits are worked out per machine of the compute registry (largest GPU, else RAM), with a halved batch
suggested when it does not fit. Time, throughput and cost are null: no dry-run batch is timed (ISS-0138).

### 14.4 Step resource samples (`core/pipeline/step_resources/`)

Training and fine-tuning handlers wrap their work in `ResourceSampler`: every 5 s (and once at the end) it stores
the process's RSS and CPU share, the GPUs' used memory and mean utilisation (NVML, null without a GPU) and the
training step reached, in `step_resource_samples`. `GET .../nodes/{node}/resources` serves them (thinned to 600),
with epoch and failure markers and this machine's limits in local mode (ISS-0139 for the limits of the figures).

## 15. Preference and reinforcement learning on language models (built 2026-12-27)

The plugin `modelwright-llm` trains with DPO, IPO, SimPO, ORPO, KTO, a reward model, PPO, GRPO, Dr. GRPO, GSPO and RLOO
(in the core until 2026-12-29). It registers a `FinetuningMethod` for each in `METHODS`
(`ml/training/finetuning_methods.py`), which the form and the Fine-tuning stage read; only "sft" is built in. The settings
(`AlignmentSettings`, which `FinetuningConfig` inherits) stay in the core, because saved pipelines hold them.

- **Own loops, not TRL.** The objectives are short functions of log-probabilities (`losses.py`) tested against values
  worked out by hand. There are two loops: `preference.py` for compared answers and `rollout.py` for sampled ones. They
  are not `TrainingProgram`s (§3): those train Model Studio graphs, these train Hugging Face language models.
- **The reference model** is the policy with its LoRA adapters switched off, or a frozen copy in full fine-tuning, so
  LoRA needs no second model in memory. Methods that do not use it do not load it.
- **Sampling** uses the model's own distribution at the set temperature, with no top-k or top-p cut and no repetition
  penalty, so the log-probabilities the losses compare are those the answers were drawn with. Dropout is off.
- **PPO** puts a linear value head, zero at the start, on the policy's last hidden state; the reward arrives with the
  last answer token (GAE, clipped value loss). The head is not saved.
- **Rewards** (`rewards.py`): answer match, a reward model from an earlier step (`reward_model_path`), or an AI judge
  (`judge.py`), which reads the probability of "Yes" and compares two answers in both orders.
- **Limits (ISS-0618):** one device, no checkpoints or resume, and `generate` in the training process.

## 16. Pictures of generative models (built 2026-12-27)

- **Contract:** a loop program that also has `preview(model, ctx)` (`MakesPictures`, `ml/training/programs.py`) returns
  samples in [-1, 1]; the loop writes them as `pictures/step-<n>.png` in the model folder (`ml/runtime/pictures.py`).
  Diffusion and flow matching sample from the noise of the run's seed, the VAE rebuilds real pictures, and the GAN loop
  uses the same module.
- **When:** at the first epoch end after each fifth of the steps, and once for the finished model (with EMA, its average).
  Samplers have their own generators, so previews do not change what the model learns.
- **Clips:** (2026-12-28) samples of `[B, C, T, H, W]` are written as one looping WebP, `step-<n>.webp`. The generative
  programs read a folder of videos when the graph's sample is a clip, and compare 32 generated clips with the real ones
  for `moment_gap` (pictures use more, but a clip takes many times as long to make).
- **Latent space:** (2026-12-28) with `latent_space` on, the `diffusion` and `flow_matching` programs learn the codes of a
  trained `vae` graph (`autoencoder`, wired from an upstream training step) instead of pixels
  (`modelwright_generative/latent.py`). The data is encoded once and scaled to unit variance; generated codes go
  through the autoencoder's decoder for the pictures and `moment_gap`, and the autoencoder is stored with the model. To
  decode, the output of the graph's reparameterize node is replaced, so any VAE graph with one such node works.
- **Conditions:** (2026-12-28) every input of a `diffusion` or `flow_matching` graph besides the sample (`x`) and the time
  (`t`) is a condition (`modelwright_generative/conditions.py`). Records feed them: `target_field` is what to make and
  `input_map` names the fields, with the encodings of the `records` program. Or `degrade=<n>` makes the source from the
  sample itself, `n` times smaller and noisy, to train enhancement on a plain folder. Pictures of the run show held-out
  sources above their results, and `psnr` / `source_psnr` say how close the results and the sources are to the wanted
  ones. Conditions and a latent space cannot be combined yet.
- **Tokens:** (2026-12-28) `modelwright_generative/token_programs.py`. `tokenizer` trains a graph with outputs `recon`
  and `codes` around one finite scalar quantizer: rounding needs no codebook and no extra loss. `token_autoregressive` and
  `token_masked` learn the token rows of such a tokenizer (`autoencoder`, wired like the latent space, which must be on)
  and decode what they make through it (`latent.TokenSpace`). The graph scores one more token than the tokenizer has: the
  start of a row, or a hidden place. `keep=<n>` gives the first `n` tokens and scores only the rest; `tokens_right` and
  `psnr` then compare held-out continuations with what really followed. With an `action` input this is a world model.
  Writing has no key/value cache yet, so a long row takes long.
- **Sound:** (2026-12-28) a sample `[1, mels, frames]` or `[1, length]` read from WAV files is a sound at 8 kHz
  (`ml/modalities/audio/sound.py`): a log-mel spectrogram or the waveform, in [-1, 1]. The generative programs and records
  read both. A spectrogram becomes sound with the fast Griffin-Lim algorithm, without a trained vocoder. Previews keep a
  WAV file next to the spectrograms, and the run page plays it (`sound_url` of the run's pictures). The `tokenizer` program
  adds a loss on the spectra of waveforms at three resolutions: compared sample by sample, a sound that is shifted a
  little looks wrong although it sounds the same. A sound's tokens lie moment after moment, so a writer makes it in time.
- **CTC:** (2026-12-28) the `ctc` program trains a graph without a decoder: its output is logits `[B, moments, V]`, whose
  last id is the blank. The saved model is a `seq2seq` one with `decoding: ctc`, so evaluation and serving are the same
  code. Models that read a recording report the word and character error rate (`wer`, `cer`), and their server takes the
  WAV file in base64 in `record`.
- **Several modalities:** (2026-12-28) `modelwright_generative/multimodal_programs.py`. `multimodal_autoregressive`
  and `multimodal_masked` learn records whose fields (`parts=caption+image`) lie in one sequence: a text as bytes
  (`text_length`, 40 by default) and files as the tokens of trained tokenizers, each part after a begin token of its own,
  in one shared vocabulary (bytes, the codes of each tokenizer, the begins, the hidden token). The first field of files
  uses `autoencoder`, a second one `second_autoencoder`, a training setting of its own (wired like the first, or named
  with `@stage:<step>:model` when two tokenizers come before). `order=random` shuffles the parts every batch, so one
  causal model makes any part from those before it; the masked one hides a whole part in half of the rows. Held-out
  records score every pair the model learnt (in the fixed order, a part from those before it): `<from>_to_<to>_exact` for texts, `_psnr` for pictures and clips, `_gap` for spectrograms;
  `written.json` keeps texts it wrote. The tokenizers are copied into the model (`autoencoder`, `autoencoder_2`), and
  `multimodal.json` holds the layout. Serving these models is not built yet. Joint attention over a text and a picture
  (MMDiT) needs no program of its own: the `flow_matching` program with a text condition, and a graph that concatenates
  the letters and the patches, runs the DiT blocks over both and keeps the patches (`core.tensor.narrow`).
- **Served:** `GET /pipelines/executions/{id}/pictures` and `/pictures/{node_id}/{step}`, also while the run is going.

## 17. Lighter fine-tuning of language models (built 2026-12-28)

- **Strategies** (`modalities/text/adapters.py`, also the options of the form): `lora`, `full`, `qlora`, `prompt_tuning`,
  `prefix_tuning`. Preference and reinforcement learning take `lora` and `full`; the others are refused there.
- **QLoRA:** the base model is loaded in 4 bits (NF4, double quantization) and LoRA trains on top. The adapters are then
  merged into the full-precision base, because merging into 4-bit weights would round them. A `Strategy` that the plugin
  `modelwright-llm` registers, with its package `bitsandbytes`; without the plugin the option is off and names it.
- **Prompt and prefix tuning** (`runtime/prompt_runtime.py`): only the learned positions train. They cannot be merged, so
  the folder has the learned tensor and the tokenizer, with a copy of the base model in `base/` and no `config.json` of its
  own: a loader that does not know the layout fails instead of running the base model without its prompt. Evaluation, batch
  inference, the model server and the registry read it; optimization and further training refuse it.
- **Step-by-step unfreezing** (`training/unfreeze.py`, `unfreeze_every`): the last block and what follows it train first,
  and one more block opens every N steps, the embeddings last. The open groups depend on the step alone, so a resumed run
  continues with the same ones. One process only.
- **Gradient checkpointing:** for language models, in training and fine-tuning. Not with prefix tuning, whose learned keys and
  values it would drop.
