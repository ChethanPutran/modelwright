"""Train a Model Studio graph on tabular data or an image folder (d13 generic supervised program, slice 1).

Plain module: no FastAPI, pipeline-engine or Redis imports. Progress and pause/stop go through ``RunHooks``.

Data:

- **Tabular** (``.csv``, ``.parquet``, ``.jsonl``): numeric feature columns, one target column (``target_column`` or the
  last column), or several for multi-output regression (``tabular.data.target_columns``, e.g. a multi-step forecast's
  ``target__h1..``). Features are standardised with statistics from the training split.
- **Image folder**: ``root/<class>/<image>``; images are resized to the graph input's ``[C, H, W]`` and scaled to
  ``[0, 1]``. Always classification. A ``dataset.json`` written by a data pipeline is compiled into the loader's batch
  transform (``ml/modalities/image/loader_transform.py``): its normalisation applies to every batch and is saved in
  ``spec.json`` for inference; its online augmentation applies to training batches only.

The graph must have one input and one output. Classification uses cross-entropy (output ``[B, classes]``),
regression uses MSE (output ``[B]`` or ``[B, 1]``; ``[B, H]`` for H target columns). The output folder is self-contained: ``model.py`` (generated),
``graph.json`` (the trained revision), ``weights.safetensors`` (best validation epoch), ``spec.json`` (how to turn raw
inputs into tensors and outputs into labels) and ``metrics.json``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import random
import shutil
import time
import types
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from backend.core.engines.ml.modalities.data import DataError, DataSpec, load_dataset, split_indices, split_seed
from backend.core.engines.ml.modalities.image import loader_transform
from backend.core.engines.ml.modalities.tabular.featurize import read_normalization
from backend.core.engines.ml.modalities.text.classification import TEXT_KIND, load_text_table
from backend.core.engines.ml.modalities.text.codec import CodecError, load_codec, save_codec
from backend.core.engines.ml.runtime import graph_runtime, input_stats
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.tasks.metrics import classification_scores
from backend.core.engines.ml.training import distributed
from backend.core.engines.ml.training.optim import Amp, build_optimizer, determinism, make_ema
from backend.core.engines.ml.training.options import DistributedConfig, OptimExtras
from backend.core.engines.ml.training.targets import stop_reason, target_met
from backend.core.engines.model_studio.codegen import generate
from backend.core.engines.model_studio.distillation import Distiller, DistillSettings, WithAids
from backend.core.engines.model_studio.mgir import ModelPackage, content_hash
from backend.core.engines.model_studio.shapes import FLOATING, INTEGRAL
from backend.core.engines.model_studio.validator import GRAPH_IN, Analysis, analyze

logger = logging.getLogger(__name__)

OBJECTIVE_SUBMODEL = "objective"  # package.submodels key of an optional loss graph (inputs: prediction, target)
OBJECTIVE_INPUTS = 2
CLASSES_IN_MESSAGES = 6  # class names quoted in an error message
TOKEN_RANK = 2  # token ids are [B, T]


GraphTrainingError = DataError  # the graph and the data do not fit together, or the data cannot be read


@dataclass
class GraphTrainingParams:
    package: dict[str, Any]
    dataset_path: str
    output_dir: str
    task: str = "auto"  # auto | classification | regression
    target_column: str = ""
    optimizer: str = "adamw"  # any torch optimizer in ml.training.options.OPTIMIZER_NAMES except adafactor (LM-only)
    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    batch_size: int = 32
    num_epochs: int = 10
    max_steps: int = 0  # 0 = epochs decide
    scheduler: str = "cosine"  # cosine | linear | constant
    grad_clip: float = 1.0
    early_stopping_patience: int = 3
    target_metric: str = ""  # val_loss | val_accuracy | val_macro_f1 | ...: stop once it reaches target_value (empty = no target)
    target_op: str = "<="
    target_value: float = 0.0
    validation_split: float = 0.2
    seed: int = 42  # initialisation, shuffling, augmentation and dropout
    data_seed: int | None = None  # the validation split (None = seed)
    device: str = "auto"
    normalization_path: str = ""  # feature statistics fitted by a Featurize step (empty = fit on the train split here)
    resume_from: str = ""  # a checkpoint.pt (or its folder) left by a stopped run
    checkpoint_every_epochs: int = 1  # write checkpoint.pt every N epochs (0 = only when stopped)
    keep_checkpoint: bool = False  # keep checkpoint.pt (the last epoch's) after the run completes
    keep_epoch_checkpoints: bool = False  # also copy each checkpoint to checkpoints/checkpoint-<step>/ (best-k retention)
    mixed_precision: str = "no"  # no | fp16 | bf16 (falls back to fp32 on a device that cannot)
    gradient_accumulation_steps: int = 1
    extras: OptimExtras = field(default_factory=OptimExtras)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    cv_folds: int = 0  # estimator graphs only: k-fold cross-validation on the train split (0 or 1 = off)
    tokenizer_path: str = ""  # text data on token-id inputs: the tokenizer directory (empty = UTF-8 bytes)
    distill: DistillSettings = field(default_factory=DistillSettings)  # learn from a teacher as well as the labels


CHECKPOINT_FILE = "checkpoint.pt"
EPOCH_CHECKPOINTS_DIR = "checkpoints"  # checkpoint-<step>/checkpoint.pt copies, ranked and pruned by retention
MAX_SIZE_FILES = 2000  # image files whose sizes go into the input reference (headers only)


# ------------------------------------------------------------------------------------------------------------------
# Graph / data compatibility
# ------------------------------------------------------------------------------------------------------------------


def _check_graph(a: Analysis) -> tuple[str, str, list[int | None], list[int | None]]:
    if a.errors or a.definition is None:
        raise GraphTrainingError(f"The graph has {len(a.errors)} error(s); open it in Model Studio and fix them first")
    if len(a.definition.inputs) != 1 or len(a.definition.outputs) != 1:
        raise GraphTrainingError("Training needs a graph with exactly one input and one output")
    inp, out = a.definition.inputs[0].name, a.definition.outputs[0].name
    in_type = a.types[(GRAPH_IN, inp)]
    tokens = in_type.dtype in INTEGRAL and in_type.rank == TOKEN_RANK
    if in_type.dtype not in FLOATING and not tokens:
        raise GraphTrainingError(
            f"Graph input '{inp}' is {in_type.dtype} of rank {in_type.rank}; this trainer feeds float features, "
            "or int64 token ids [B, T] read from a text column"
        )
    src = a.output_sources[out]
    out_type = a.types[src.key]
    return inp, out, [a.env.concrete(d) for d in in_type.shape], [a.env.concrete(d) for d in out_type.shape]


def token_length(a: Analysis) -> int:
    """How many tokens a [B, T] token input takes: a fixed T, else the symbol's declared max, else its example."""
    assert a.definition is not None
    steps = a.types[(GRAPH_IN, a.definition.inputs[0].name)].shape[1]
    length = int(steps) if steps.is_number else (a.env.upper_bound(steps) or a.env.concrete(steps))
    if not length:
        raise GraphTrainingError("Give the token input's T a value, a max or an example: the text length to pad to")
    return length


def _check_vocabulary(a: Analysis, vocab: int) -> None:
    """Every Embedding that reads the token ids must have a row for each id the tokenizer can produce."""
    for node_id, src in a.inputs_of.items():
        comp = a.components.get(node_id)
        if comp is not None and comp.id == "core.nn.Embedding" and src.get("x") is not None and src["x"].node == GRAPH_IN:
            rows = a.params[node_id]["num_embeddings"]
            if rows < vocab:
                raise GraphTrainingError(
                    f"{node_id} has {rows} embeddings but the tokenizer has {vocab} tokens; set num_embeddings to "
                    f"at least {vocab}"
                )


def _check_fit(spec: DataSpec, in_shape: list[int | None], out_shape: list[int | None], n_features: int) -> None:
    if spec.kind == "tabular":
        if len(in_shape) != 2 or in_shape[1] != n_features:  # noqa: PLR2004 ([B, F])
            raise GraphTrainingError(
                f"The data has {n_features} feature columns, so the graph input must be [B, {n_features}]; "
                f"it is {in_shape}. Set the input shape in Model Studio."
            )
    if spec.task == "classification":
        n = len(spec.classes)
        if not out_shape or out_shape[-1] != n or len(out_shape) != 2:  # noqa: PLR2004 ([B, classes])
            raise GraphTrainingError(
                f"The data has {n} classes ({', '.join(spec.classes[:CLASSES_IN_MESSAGES])}"
                f"{'…' if n > CLASSES_IN_MESSAGES else ''}), so the graph "
                f"output must be [B, {n}]; it is {out_shape}. Set the last layer's output size to {n}."
            )
    elif len(spec.targets) > 1:
        n = len(spec.targets)
        if out_shape != [out_shape[0], n]:
            raise GraphTrainingError(
                f"The data has {n} target columns ({', '.join(spec.targets[:CLASSES_IN_MESSAGES])}"
                f"{'…' if n > CLASSES_IN_MESSAGES else ''}), so the graph output must be [B, {n}]; it is {out_shape}. "
                f"Set the last layer's output size to {n}."
            )
    elif out_shape not in ([out_shape[0]], [out_shape[0], 1]):
        raise GraphTrainingError(f"Regression needs a graph output of [B] or [B, 1]; it is {out_shape}")


# ------------------------------------------------------------------------------------------------------------------
# Training
# ------------------------------------------------------------------------------------------------------------------


def build_module(a: Analysis) -> tuple[Any, str]:
    source = generate(a)["files"]["model.py"]
    module = types.ModuleType("mgir_trained")
    exec(compile(source, "<mgir:model.py>", "exec"), module.__dict__)  # platform-generated code
    return module, source


@dataclass
class Objective:
    name: str
    source: str
    target_rank: int
    metrics: tuple[str, ...] = ()  # names of outputs after the loss, logged as metrics


def _load_objective(package: ModelPackage, task: str) -> Objective | None:
    """The package's objective graph, checked against the task; None means the default loss."""
    sub = package.submodels.get(OBJECTIVE_SUBMODEL)
    if sub is None:
        return None
    a = analyze(package, definition=sub.definition)
    if a.errors or a.definition is None:
        first = a.errors[0].message if a.errors else "it is missing"
        raise GraphTrainingError(f"The objective graph '{sub.definition}' has errors: {first}")
    d = a.definition
    if len(d.inputs) != OBJECTIVE_INPUTS or not d.outputs:
        raise GraphTrainingError(
            "An objective graph needs two inputs (prediction, target) and outputs: the loss first, then any metrics"
        )
    if a.types[a.output_sources[d.outputs[0].name].key].rank != 0:
        raise GraphTrainingError("The objective must output a scalar: set the loss reduction to mean or sum")
    for extra in d.outputs[1:]:
        if a.types[a.output_sources[extra.name].key].rank != 0:
            raise GraphTrainingError(f"Objective output '{extra.name}' is logged as a metric, so it must be a scalar")
    target = a.types[(GRAPH_IN, d.inputs[1].name)]
    classification = task == "classification"
    if (target.dtype in INTEGRAL) != classification:
        wanted = "int64 class indices" if classification else "float32 values"
        raise GraphTrainingError(
            f"The objective's target input is {target.dtype}, but {task} data gives {wanted}; change its type"
        )
    source = generate(a, factory="build_objective")["files"]["model.py"]
    return Objective(sub.definition, source, target.rank, tuple(o.name for o in d.outputs[1:]))


def _metrics(task: str, logits: Any, targets: Any) -> dict[str, float]:
    import torch

    if task == "classification":  # accuracy and the macro / weighted F1, precision and recall (val_* each epoch)
        classes = [str(i) for i in range(int(logits.shape[-1]))]
        return classification_scores(logits.argmax(dim=-1), targets, classes)[0]
    pred = logits.reshape(targets.shape)  # [B] for one target, [B, H] for several
    err = pred - targets
    mse = float((err**2).mean())
    var = float(((targets - targets.mean()) ** 2).mean())
    return {
        "mse": mse,
        "mae": float(err.abs().mean()),
        "r2": 1.0 - mse / var if var > 0 else 0.0,
        "rmse": math.sqrt(mse) if mse >= 0 else float(torch.nan),
    }


def _feature_statistics(x: Any, train_idx: Any, spec: Any, normalization_path: str) -> tuple[Any, Any]:
    """Mean and standard deviation of the feature columns: read from a Featurize step's file when one is given (its
    columns must be this table's), else fitted on the train split."""
    if normalization_path:
        stats = read_normalization(Path(normalization_path))
        if stats["features"] != list(spec.features):
            raise GraphTrainingError(
                "The fitted normalization was made for other feature columns "
                f"({', '.join(stats['features'][:6])}); run Featurize on this table"
            )
        return np.asarray(stats["mean"], dtype=np.float32), np.asarray(stats["std"], dtype=np.float32)
    mean = x[train_idx].mean(axis=0)
    std = x[train_idx].std(axis=0)
    std[std == 0] = 1.0
    return mean, std


def train_graph(params: GraphTrainingParams, hooks: RunHooks | None = None) -> dict[str, Any]:
    """Train the graph; returns paths, metrics and history. Honours pause and stop through ``hooks.control``.

    A scikit-learn graph is fitted by its own trainer. Otherwise, with ``params.distributed`` set (and more than one
    process) the run is spawned across ranks (DDP or FSDP)."""
    from backend.core.engines.model_studio import estimators

    if estimators.is_estimator_package(ModelPackage.model_validate(params.package)):
        if params.distill.on:
            raise GraphTrainingError("A scikit-learn graph cannot be distilled into; use a graph of neural layers")
        from backend.core.engines.model_studio.estimator_trainer import train_estimator

        return train_estimator(params, hooks)  # scikit-learn graph: fitted, not trained by gradient descent

    hooks = hooks or RunHooks()
    if refusal := distributed.deepspeed_refusal(params.distributed):
        raise GraphTrainingError(refusal)
    if distributed.current() is None and params.distributed.is_distributed:
        return distributed.launch(_train_graph, params, params.distributed, hooks)
    return _train_graph(params, hooks)


def _train_graph(params: GraphTrainingParams, hooks: RunHooks) -> dict[str, Any]:
    with determinism(params.extras.deterministic) as determinism_state:
        return _train_graph_run(params, hooks, determinism_state)


def _train_graph_run(params: GraphTrainingParams, hooks: RunHooks, determinism_state: dict[str, Any]) -> dict[str, Any]:
    import torch
    from safetensors.torch import save_file

    started = time.time()
    random.seed(params.seed)
    np.random.seed(params.seed)
    torch.manual_seed(params.seed)
    dctx = distributed.current()
    is_main = dctx is None or dctx.is_main
    if params.gradient_accumulation_steps < 1:
        raise GraphTrainingError("gradient_accumulation_steps must be at least 1")
    if dctx is not None and dctx.strategy == "fsdp" and params.extras.ema_decay > 0:
        raise GraphTrainingError("ema_decay is not supported with FSDP; use DDP or turn the average off")
    if dctx is not None and dctx.strategy == "fsdp" and params.distill.on:
        raise GraphTrainingError("Distillation is not supported with FSDP; use DDP")

    package = ModelPackage.model_validate(params.package)
    analysis = analyze(package)
    inp, out, in_shape, out_shape = _check_graph(analysis)

    data_path = Path(params.dataset_path)
    hooks.report(2, f"Reading {data_path.name}", {})
    codec = None
    if analysis.types[(GRAPH_IN, inp)].dtype in INTEGRAL:  # token ids: a text column through the tokenizer
        try:
            codec = load_codec(params.tokenizer_path)
        except CodecError as exc:
            raise GraphTrainingError(str(exc)) from exc
        _check_vocabulary(analysis, codec.vocab_size)
        x, y, spec = load_text_table(data_path, params.target_column, params.task, codec, token_length(analysis))
    else:
        x, y, spec = load_dataset(data_path, params.target_column, params.task, in_shape)
    if params.task != "auto" and spec.task != params.task:
        raise GraphTrainingError(f"Task is '{params.task}' but this dataset only supports '{spec.task}'")
    spec.input_name, spec.output_name = inp, out
    _check_fit(spec, in_shape, out_shape, x.shape[1] if x.ndim == 2 else 0)  # noqa: PLR2004

    # split
    val_idx, train_idx = split_indices(
        len(x), params.validation_split, split_seed(params.data_seed, params.seed), spec.groups
    )
    n_val = len(val_idx)
    if spec.kind == "tabular":
        mean, std = _feature_statistics(x, train_idx, spec, params.normalization_path)
        x = (x - mean) / std
        spec.mean, spec.std = mean.tolist(), std.tolist()
    batch_transform: loader_transform.LoaderTransform | None = None
    if spec.kind == "image_folder":
        batch_transform = loader_transform.from_manifest(loader_transform.read_manifest(data_path), x.shape[1])
        spec.mean, spec.std = batch_transform.mean, batch_transform.std
    augment_generator = torch.Generator().manual_seed(params.seed + (dctx.rank if dctx else 0))

    def prepare(batch: Any, train: bool) -> Any:
        """The loader transform of a batch already on the device (identity for tables, standardised above)."""
        return batch if batch_transform is None else batch_transform(batch, train, augment_generator)

    device = dctx.device if dctx else torch.device("cuda" if params.device != "cpu" and torch.cuda.is_available() else "cpu")
    module, source = build_module(analysis)
    model = module.build_model().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    amp = Amp(params.mixed_precision, device)
    ema = make_ema(model, params.extras.ema_decay)
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    train_set = torch.utils.data.TensorDataset(xt[train_idx], yt[train_idx])
    sampler = distributed.distributed_sampler(train_set, dctx, params.seed) if dctx else None
    loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=params.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        generator=torch.Generator().manual_seed(params.seed),
    )
    accumulation = params.gradient_accumulation_steps
    micro_batches = max(1, len(loader))
    steps_per_epoch = math.ceil(micro_batches / accumulation)  # optimizer updates per epoch
    total_steps = steps_per_epoch * params.num_epochs
    if params.max_steps:
        total_steps = min(total_steps, params.max_steps)

    if params.scheduler not in ("cosine", "linear", "constant"):
        raise GraphTrainingError(f"Unknown scheduler {params.scheduler!r}; use cosine, linear or constant")
    # FSDP shards in place, so the module is wrapped before the optimizer is built over its parameters.
    distiller: Distiller | None = None
    trained: Any = model  # what the optimizer steps: the model, and the layers that help it imitate the teacher
    if params.distill.on:
        distiller = Distiller(params.distill, model, spec, device)
        model.eval()
        with torch.no_grad():
            probe = prepare(xt[train_idx[:2]].to(device), train=False)
            distiller.check(probe, model(probe))
        trained = WithAids(model, distiller.aids)
    forward_model = distributed.wrap_model(model, dctx) if dctx else model
    try:
        optimizer = build_optimizer(
            params.optimizer, trained, params.learning_rate, params.weight_decay, params.extras.no_decay_bias_norm,
            params.extras.lr_multipliers,
        )
    except ValueError as exc:
        raise GraphTrainingError(str(exc)) from exc
    scheduler: Any = None
    if params.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    elif params.scheduler == "linear":
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda s: max(0.0, 1.0 - s / max(1, total_steps))
        )
    loss_fn = torch.nn.CrossEntropyLoss() if spec.task == "classification" else torch.nn.MSELoss()
    objective = _load_objective(package, spec.task)
    objective_fn: Any = None
    if objective is not None:
        objective_module = types.ModuleType("mgir_objective")
        exec(compile(objective.source, "<mgir:objective.py>", "exec"), objective_module.__dict__)  # generated code
        objective_fn = objective_module.build_objective().to(device)

    def objective_outputs(logits: Any, target: Any) -> tuple[Any, dict[str, Any]]:
        """The loss and, for an objective graph with more outputs, its metrics (d09 §9)."""
        if objective is not None:
            t = target if spec.task == "classification" else target.float()
            if t.dim() < objective.target_rank:
                t = t.unsqueeze(-1)
            out = objective_fn(logits, t)
            if not objective.metrics:
                return out, {}
            return out[0], dict(zip(objective.metrics, out[1:], strict=True))
        if spec.task == "regression":
            return loss_fn(logits.reshape(target.shape), target.float()), {}
        return loss_fn(logits, target), {}

    def compute_loss(logits: Any, target: Any) -> Any:
        return objective_outputs(logits, target)[0]

    def evaluate(idx: np.ndarray) -> dict[str, float]:
        model.eval()
        outs, losses = [], []
        extra: dict[str, float] = {}
        averaged = ema.applied(model) if ema else contextlib.nullcontext()
        with torch.no_grad(), averaged:
            for start in range(0, len(idx), 256):
                bx = prepare(xt[idx[start : start + 256]].to(device), train=False)
                by = yt[idx[start : start + 256]].to(device)
                with amp.autocast():
                    logits = model(bx)
                    loss, metrics = objective_outputs(logits, by)
                    if distiller and distiller.picks_the_epoch:
                        metrics = {**metrics, "distill_loss": distiller.loss(bx, logits, loss)}
                losses.append(float(loss) * len(by))
                for name, value in metrics.items():
                    extra[name] = extra.get(name, 0.0) + float(value) * len(by)
                outs.append(logits.float().cpu())
        model.train()
        logits = torch.cat(outs)
        result = {"loss": sum(losses) / len(idx), **_metrics(spec.task, logits, yt[idx])}
        result.update({name: total / len(idx) for name, total in extra.items()})
        return result

    stopped = False
    paused_seconds = 0.0

    def check_control() -> bool:
        nonlocal paused_seconds
        signal = hooks.control()
        if signal == "paused":
            hooks.report(5 + 90 * step / total_steps, "Training paused", {})
            t0 = time.time()
            while signal == "paused":
                time.sleep(0.5)
                signal = hooks.control()
            paused_seconds += time.time() - t0
        return signal == "stopped"

    history: list[dict[str, Any]] = []
    best: dict[str, Any] = {"loss": math.inf, "epoch": 0, "state": None}
    since_best = 0
    step = 0
    start_epoch = 1
    early_stopped = False
    target_hit = False
    revision = content_hash(package)
    out_dir = Path(params.output_dir)
    checkpoint_path = out_dir / CHECKPOINT_FILE

    saved_epoch = -1

    def save_checkpoint(epoch_done: int, records: list[dict[str, Any]]) -> None:
        nonlocal saved_epoch
        saved_epoch = epoch_done
        # Under FSDP the gather is collective, so every rank takes part; only rank 0 writes. FSDP checkpoints keep the
        # weights and progress but not the (sharded) optimizer state: a resume restarts the optimizer moments.
        weights = distributed.full_state_dict(model, dctx)
        if not is_main:
            return
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "graph_revision": revision,
                "epoch": epoch_done,
                "step": step,
                "model": weights,
                "optimizer": None if dctx and dctx.strategy == "fsdp" else optimizer.state_dict(),
                "ema": ema.state_dict() if ema else None,
                "distill": distiller.state_dict() if distiller else None,
                "scheduler": scheduler.state_dict() if scheduler else None,
                "best_loss": best["loss"],
                "best_epoch": best["epoch"],
                "best_state": best["state"],
                "since_best": since_best,
                "history": json.dumps(records),
            },
            checkpoint_path,
        )
        if params.keep_epoch_checkpoints:
            # A copy, not a link: the next save rewrites checkpoint.pt in place.
            kept = out_dir / EPOCH_CHECKPOINTS_DIR / f"checkpoint-{step}"
            kept.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(checkpoint_path, kept / CHECKPOINT_FILE)
            hooks.checkpoint_saved()

    resumed_from = ""
    if params.resume_from:
        ckpt_file = Path(params.resume_from)
        if ckpt_file.is_dir():
            ckpt_file = ckpt_file / CHECKPOINT_FILE
        if not ckpt_file.is_file():
            raise GraphTrainingError(f"No checkpoint to resume from at {ckpt_file}")
        ckpt = torch.load(ckpt_file, map_location=device, weights_only=True)
        if ckpt.get("graph_revision") != revision:
            raise GraphTrainingError(
                "The checkpoint was made from a different revision of this graph; train from scratch instead"
            )
        distributed.load_full_state_dict(model, ckpt["model"], dctx)
        if ckpt.get("optimizer"):
            optimizer.load_state_dict(ckpt["optimizer"])
        if ema and ckpt.get("ema"):
            ema.load_state_dict(ckpt["ema"])
        if distiller and ckpt.get("distill"):
            distiller.load_state_dict(ckpt["distill"])
        if scheduler and ckpt.get("scheduler"):
            scheduler.load_state_dict(ckpt["scheduler"])
        step = int(ckpt["step"])
        start_epoch = int(ckpt["epoch"]) + 1
        since_best = int(ckpt["since_best"])
        history = json.loads(ckpt["history"])
        best = {"loss": float(ckpt["best_loss"]), "epoch": int(ckpt["best_epoch"]), "state": ckpt["best_state"]}
        resumed_from = str(ckpt_file)
        hooks.report(5, f"Resumed from epoch {start_epoch - 1}, step {step}", {})
    model.train()
    hooks.report(5, f"Training {n_params:,} parameters on {len(train_idx)} samples ({device.type})", {})
    for epoch in range(start_epoch, params.num_epochs + 1):
        if step >= total_steps:
            break
        if sampler is not None:
            sampler.set_epoch(epoch)
        running, seen, batches = 0.0, 0, 0
        optimizer.zero_grad()
        for micro, (bx, by) in enumerate(loader):
            if check_control():
                stopped = True
                break
            window = min(accumulation, micro_batches - (micro // accumulation) * accumulation)
            boundary = (micro + 1) % accumulation == 0 or micro == micro_batches - 1
            bx, by = prepare(bx.to(device), train=True), by.to(device)
            # DDP all-reduces on every backward unless told otherwise; only the last micro-batch of a window syncs.
            no_sync = getattr(forward_model, "no_sync", None)
            sync = no_sync() if no_sync is not None and not boundary else contextlib.nullcontext()
            with sync:
                with amp.autocast():
                    logits = forward_model(bx)
                    loss = compute_loss(logits, by)
                    if distiller:
                        loss = distiller.loss(bx, logits, loss)
                if not torch.isfinite(loss):
                    raise GraphTrainingError(f"The loss became {float(loss)} at step {step}; lower the learning rate")
                amp.backward(loss / window)
            running += loss.item() * len(by)
            seen += len(by)
            if not boundary:
                continue
            if params.grad_clip > 0:
                amp.unscale(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), params.grad_clip)
            amp.step(optimizer)
            optimizer.zero_grad()
            if scheduler:
                scheduler.step()
            if ema:
                ema.update(model)
            if distiller:
                distiller.after_step(model)
            step += 1
            batches += 1
            if step % max(1, steps_per_epoch // 4) == 0:
                hooks.report(
                    5 + 90 * step / total_steps,
                    f"Epoch {epoch} step {step}/{total_steps}",
                    {"train_loss": round(running / max(seen, 1), 5), "step": step},
                )
            if step >= total_steps:
                break
        record: dict[str, Any] = {"epoch": epoch, "train_loss": running / max(seen, 1)}
        if n_val:
            val = evaluate(val_idx)
            record.update({f"val_{k}": v for k, v in val.items()})
        history.append(record)
        monitor = record.get("val_distill_loss", record.get("val_loss", record["train_loss"]))
        if monitor < best["loss"]:
            with ema.applied(model) if ema else contextlib.nullcontext():
                best_state = distributed.full_state_dict(model, dctx)
            best = {"loss": monitor, "epoch": epoch, "state": best_state}
            since_best = 0
        else:
            since_best += 1
        hooks.report(
            5 + 90 * step / total_steps,
            _epoch_message(record),
            {"step": step, **{k: round(v, 5) if isinstance(v, float) else v for k, v in record.items()}},
        )
        if stopped:
            # An interrupted epoch counts as not done: a resume repeats it from the current weights.
            partial = batches < steps_per_epoch
            save_checkpoint(epoch - 1 if partial else epoch, history[:-1] if partial else history)
            break
        if params.checkpoint_every_epochs and epoch % params.checkpoint_every_epochs == 0:
            save_checkpoint(epoch, history)
        if step >= total_steps:
            break
        if params.target_metric and target_met(record, params.target_metric, params.target_op, params.target_value):
            target_hit = True
            hooks.report(
                5 + 90 * step / total_steps,
                f"Target met: {params.target_metric} {params.target_op} {params.target_value}",
                {},
            )
            break
        if params.early_stopping_patience and since_best >= params.early_stopping_patience:
            early_stopped = True
            hooks.report(
                5 + 90 * step / total_steps, f"Early stopping: no validation improvement for {since_best} epochs", {}
            )
            break

    if params.keep_checkpoint and not stopped and history and saved_epoch != history[-1]["epoch"]:
        # Kept checkpoints hold the last epoch, also when the interval skipped it (collective under FSDP: every rank).
        save_checkpoint(history[-1]["epoch"], history)
    if best["state"] is not None:
        distributed.load_full_state_dict(model, best["state"], dctx)
        ema = None  # the best state already holds the averaged weights when an average is on
    elif ema:
        with ema.applied(model):
            final_state = distributed.full_state_dict(model, dctx)
        distributed.load_full_state_dict(model, final_state, dctx)
        ema = None
    final = evaluate(val_idx) if n_val else {"loss": history[-1]["train_loss"] if history else math.nan}
    final_weights = distributed.full_state_dict(model, dctx)
    if not is_main:
        return {"rank": dctx.rank if dctx else 0}
    if not stopped and not params.keep_checkpoint:
        checkpoint_path.unlink(missing_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in final_weights.items()}, str(out_dir / "weights.safetensors"))
    (out_dir / "model.py").write_text(source)
    (out_dir / "graph.json").write_text(json.dumps(package.model_dump(mode="json"), indent=2))
    if codec is not None:
        spec.text["tokenizer"] = save_codec(codec, out_dir)
    (out_dir / "spec.json").write_text(json.dumps(spec.saved(), indent=2))
    if objective is not None:
        (out_dir / "objective.py").write_text(objective.source)
    input_stats.write_reference(out_dir, _input_reference(spec, x[train_idx], data_path, params.seed))
    metrics = {f"val_{k}": v for k, v in final.items()} if n_val else {"train_loss": final["loss"]}
    metrics["train_loss"] = history[-1]["train_loss"] if history else math.nan
    result = {
        "model_path": str(out_dir),
        "model_format": graph_runtime.FORMAT,
        "dataset_path": str(data_path.resolve()),
        "dataset_rows": len(x),
        "validation_split": params.validation_split,
        "seed": params.seed,
        "data_seed": split_seed(params.data_seed, params.seed),
        "graph_revision": revision,
        "resumed_from": resumed_from,
        "checkpoint": str(checkpoint_path) if (stopped or params.keep_checkpoint) and checkpoint_path.exists() else "",
        "task": spec.task,
        "objective": objective.name if objective else ("cross_entropy" if spec.task == "classification" else "mse"),
        "data_kind": spec.kind,
        "normalisation": {"mean": spec.mean, "std": spec.std} if batch_transform and spec.mean else None,
        "online_augment": asdict(batch_transform.augment) if batch_transform and batch_transform.augment else None,
        "classes": spec.classes,
        "parameters": {"total": n_params},
        "metrics": {k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
        "best_epoch": best["epoch"],
        "epochs": len(history),
        "steps": step,
        "history": history,
        "stopped_early": stopped,
        "early_stopped": early_stopped,
        "target_met": target_hit,
        "stop_reason": stop_reason(
            stopped=stopped, target_hit=target_hit, early_stopped=early_stopped, has_target=bool(params.target_metric)
        ),
        "train_samples": len(train_idx),
        "validation_samples": int(n_val),
        "seconds": round(time.time() - started - paused_seconds, 2),
        "device": device.type,
        "optimizer": params.optimizer,
        "precision": amp.mode,
        **({"precision_note": amp.note} if amp.note else {}),
        "gradient_accumulation_steps": accumulation,
        "ema_decay": params.extras.ema_decay,
        "distillation": distiller.record(n_params) if distiller else None,
        "determinism": determinism_state,
        "distributed": distributed.summary(params.distributed) if dctx else None,
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, default=str))
    hooks.report(100, "Training finished" + (" (stopped)" if stopped else ""), result["metrics"])
    return result


def _input_reference(spec: DataSpec, x_train: np.ndarray, data_path: Path, seed: int) -> dict[str, Any]:
    """The training inputs' reference for drift (``input_stats``): what the deployed server's inputs are compared with."""
    if spec.kind == "image_folder":
        from backend.core.engines.ml.modalities.image.data import image_files

        files = [f for f, _ in image_files(data_path)]
        picked = np.random.RandomState(seed).permutation(len(files))[:MAX_SIZE_FILES]
        sizes = input_stats.image_sizes([files[i] for i in picked])
        features = input_stats.image_features(x_train, sizes)
        return input_stats.build_reference(spec.kind, features, input_stats.image_vectors(x_train), seed)
    if spec.kind == "video_clips":  # brightness, contrast and per-channel statistics over a clip's frames
        return input_stats.build_reference(
            spec.kind, input_stats.image_features(x_train), input_stats.image_vectors(x_train), seed
        )
    if spec.kind == TEXT_KIND:  # how many real (not padding) tokens each text has
        tokens = (x_train != spec.text.get("pad_id", 0)).sum(axis=1).astype(np.float64)
        return input_stats.build_reference(spec.kind, {"tokens": tokens}, x_train.astype(np.float32), seed)
    features = input_stats.tabular_features(x_train, spec.features)
    return input_stats.build_reference(spec.kind, features, x_train, seed)


def _epoch_message(record: dict[str, Any]) -> str:
    parts = [f"epoch {record['epoch']}", f"train loss {record['train_loss']:.4f}"]
    if "val_loss" in record:
        parts.append(f"val loss {record['val_loss']:.4f}")
    if "val_accuracy" in record:
        parts.append(f"val acc {record['val_accuracy']:.3f}")
    if "val_macro_f1" in record:
        parts.append(f"val macro F1 {record['val_macro_f1']:.3f}")
    if "val_r2" in record:
        parts.append(f"val R² {record['val_r2']:.3f}")
    return ", ".join(parts)


def load_trained(model_dir: str | Path) -> tuple[Any, dict[str, Any]]:
    """Load a trained graph model (eval mode) and its data spec from ``train_graph``'s output folder."""
    gm = graph_runtime.load(model_dir)
    return gm.model, gm.spec
