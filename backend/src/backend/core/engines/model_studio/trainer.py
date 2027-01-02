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

import json
import logging
import math
import random
import shutil
import types
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np

from backend.core.engines.ml.modalities.data import DataError, DataSpec, load_dataset, split_indices, split_seed
from backend.core.engines.ml.modalities.image import loader_transform
from backend.core.engines.ml.modalities.lazy import Rows, chunks, tensor
from backend.core.engines.ml.modalities.tabular import large
from backend.core.engines.ml.modalities.tabular.featurize import read_normalization
from backend.core.engines.ml.modalities.text.classification import TEXT_KIND, load_text_table
from backend.core.engines.ml.modalities.text.codec import CodecError, load_codec, save_codec
from backend.core.engines.ml.runtime import graph_runtime, input_stats
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.tasks.metrics import classification_scores
from backend.core.engines.ml.training import parallel
from backend.core.engines.ml.training.conduct import Conduct, RunEnd
from backend.core.engines.ml.training.loop_parts import Scheme
from backend.core.engines.ml.training.options import DistributedConfig, OptimExtras
from backend.core.engines.ml.training.programs import (
    ProgramContext,
    ProgramParams,
    ProgramSetup,
    train_with_loop,
)
from backend.core.engines.ml.training.targets import TargetOp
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
MAX_REFERENCE_ROWS = 200_000  # rows of a large table the drift reference is built from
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
    if isinstance(x, np.memmap):  # too large to hold: a chunk at a time
        return large.statistics(x, train_idx)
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
    return parallel.start(_train_graph, params, params.distributed, hooks)


def _train_graph(params: GraphTrainingParams, hooks: RunHooks) -> dict[str, Any]:
    """One rank: the graph as a program of the generic loop (``ml/training/programs.py``)."""
    if params.gradient_accumulation_steps < 1:
        raise GraphTrainingError("gradient_accumulation_steps must be at least 1")
    par = parallel.Parallel(params.distributed)
    if (par.fsdp or par.deepspeed) and params.distill.on:
        raise GraphTrainingError("Distillation is not supported with FSDP or DeepSpeed; use DDP")
    return train_with_loop(GraphProgram(params), _loop_params(params), hooks)


def _loop_params(params: GraphTrainingParams) -> ProgramParams:
    return ProgramParams(
        program="supervised",
        dataset_path=params.dataset_path,
        output_dir=params.output_dir,
        package=params.package,
        learning_rate=params.learning_rate,
        weight_decay=params.weight_decay,
        batch_size=params.batch_size,
        num_epochs=params.num_epochs,
        max_steps=params.max_steps,
        optimizer=params.optimizer,
        scheduler=params.scheduler,
        grad_clip=params.grad_clip,
        seed=params.seed,
        data_seed=params.data_seed,
        device=params.device,
        mixed_precision=params.mixed_precision,
        gradient_accumulation_steps=params.gradient_accumulation_steps,
        validation_split=params.validation_split,
        resume_from=params.resume_from,
        extras=params.extras,
        distributed=params.distributed,
        early_stopping_patience=params.early_stopping_patience,
        target_metric=params.target_metric,
        target_op=cast("TargetOp", params.target_op),
        target_value=params.target_value,
        keep_best=True,
    )


class GraphProgram:
    """A graph with one input and one output learning a labelled table, text column or image folder."""

    def __init__(self, params: GraphTrainingParams) -> None:
        self.params = params
        self.distiller: Distiller | None = None

    # ------------------------------------------------------------------ the data and the model

    def setup(self, ctx: ProgramContext) -> ProgramSetup:
        import torch

        params = self.params
        random.seed(params.seed)
        np.random.seed(params.seed)
        torch.manual_seed(params.seed)
        self.package = ModelPackage.model_validate(params.package)
        analysis = analyze(self.package)
        inp, out, in_shape, out_shape = _check_graph(analysis)

        data_path = self.data_path = Path(params.dataset_path)
        ctx.hooks.report(2, f"Reading {data_path.name}", {})
        self.codec = None
        if analysis.types[(GRAPH_IN, inp)].dtype in INTEGRAL:  # token ids: a text column through the tokenizer
            try:
                self.codec = load_codec(params.tokenizer_path)
            except CodecError as exc:
                raise GraphTrainingError(str(exc)) from exc
            _check_vocabulary(analysis, self.codec.vocab_size)
            x, y, spec = load_text_table(
                data_path, params.target_column, params.task, self.codec, token_length(analysis)
            )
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
        if spec.kind == "tabular":
            mean, std = _feature_statistics(x, train_idx, spec, params.normalization_path)
            x = large.standardize(x, mean, std) if isinstance(x, np.memmap) else (x - mean) / std
            spec.mean, spec.std = mean.tolist(), std.tolist()
        self.batch_transform: loader_transform.LoaderTransform | None = None
        if spec.kind == "image_folder":
            self.batch_transform = loader_transform.from_manifest(
                loader_transform.read_manifest(data_path), x.shape[1]
            )
            spec.mean, spec.std = self.batch_transform.mean, self.batch_transform.std
        self.augment_generator = torch.Generator().manual_seed(params.seed + (ctx.dist.rank if ctx.dist else 0))
        self.spec, self.x, self.val_idx, self.train_idx = spec, x, val_idx, train_idx

        module, self.source = build_module(analysis)
        model = module.build_model().to(ctx.device)
        self.n_params = sum(p.numel() for p in model.parameters())
        self.yt = torch.from_numpy(y)
        self.loss_fn = torch.nn.CrossEntropyLoss() if spec.task == "classification" else torch.nn.MSELoss()
        self.objective = _load_objective(self.package, spec.task)
        self.objective_fn: Any = None
        if self.objective is not None:
            objective_module = types.ModuleType("mgir_objective")
            exec(compile(self.objective.source, "<mgir:objective.py>", "exec"), objective_module.__dict__)  # generated
            self.objective_fn = objective_module.build_objective().to(ctx.device)
        return ProgramSetup(
            model,
            Rows(x, self.yt, rows=train_idx),
            val_set=val_idx if len(val_idx) else None,
        )

    def learning_scheme(self, ctx: ProgramContext) -> Scheme:
        return _Distillation(self) if self.params.distill.on else Scheme()

    def conduct(self) -> Conduct:
        return _GraphConduct(self)

    # ------------------------------------------------------------------ loss and validation

    def prepare(self, batch: Any, train: bool) -> Any:
        """The loader transform of a batch already on the device (identity for tables, standardised in ``setup``)."""
        return batch if self.batch_transform is None else self.batch_transform(batch, train, self.augment_generator)

    def objective_outputs(self, logits: Any, target: Any) -> tuple[Any, dict[str, Any]]:
        """The loss and, for an objective graph with more outputs, its metrics (d09 §9)."""
        if self.objective is not None:
            t = target if self.spec.task == "classification" else target.float()
            if t.dim() < self.objective.target_rank:
                t = t.unsqueeze(-1)
            out = self.objective_fn(logits, t)
            if not self.objective.metrics:
                return out, {}
            return out[0], dict(zip(self.objective.metrics, out[1:], strict=True))
        if self.spec.task == "regression":
            return self.loss_fn(logits.reshape(target.shape), target.float()), {}
        return self.loss_fn(logits, target), {}

    def forward(self, model: Any, batch: Any, ctx: ProgramContext) -> tuple[Any, Any, Any]:
        """A training batch's inputs, outputs and loss."""
        bx, by = batch
        bx, by = self.prepare(bx.to(ctx.device), train=True), by.to(ctx.device)
        logits = model(bx)
        return bx, logits, self.objective_outputs(logits, by)[0]

    def step(self, model: Any, batch: Any, ctx: ProgramContext) -> tuple[Any, dict[str, float]]:
        return self.forward(model, batch, ctx)[2], {}

    def evaluate(self, model: Any, val_set: Any, ctx: ProgramContext) -> dict[str, float]:
        import torch

        outs, losses = [], []
        extra: dict[str, float] = {}
        distiller = self.distiller
        for start in range(0, len(val_set), 256):
            bx = self.prepare(tensor(self.x, val_set[start : start + 256]).to(ctx.device), train=False)
            by = self.yt[val_set[start : start + 256]].to(ctx.device)
            logits = model(bx)
            loss, metrics = self.objective_outputs(logits, by)
            if distiller and distiller.picks_the_epoch:
                metrics = {**metrics, "distill_loss": distiller.loss(bx, logits, loss)}
            losses.append(float(loss) * len(by))
            for name, value in metrics.items():
                extra[name] = extra.get(name, 0.0) + float(value) * len(by)
            outs.append(logits.float().cpu())
        logits = torch.cat(outs)
        result = {"loss": sum(losses) / len(val_set), **_metrics(self.spec.task, logits, self.yt[val_set])}
        result.update({name: total / len(val_set) for name, total in extra.items()})
        return result

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        return None

    # ------------------------------------------------------------------ the deliverable

    def save(
        self, out_dir: Path, model: Any, weights: dict[str, Any], ctx: ProgramContext
    ) -> dict[str, Any]:
        from safetensors.torch import save_file

        spec = self.spec
        save_file({k: v.contiguous() for k, v in weights.items()}, str(out_dir / "weights.safetensors"))
        (out_dir / "model.py").write_text(self.source)
        (out_dir / "graph.json").write_text(json.dumps(self.package.model_dump(mode="json"), indent=2))
        if self.codec is not None:
            spec.text["tokenizer"] = save_codec(self.codec, out_dir)
        (out_dir / "spec.json").write_text(json.dumps(spec.saved(), indent=2))
        if self.objective is not None:
            (out_dir / "objective.py").write_text(self.objective.source)
        input_stats.write_reference(
            out_dir, _input_reference(spec, self.x, self.train_idx, self.data_path, self.params.seed)
        )
        return {}


class _Distillation(Scheme):
    """Learn from a teacher as well as the labels (``distillation.py``)."""

    def __init__(self, program: GraphProgram) -> None:
        self.program = program

    def prepare(self, model: Any, ctx: ProgramContext) -> Any:
        import torch

        program = self.program
        distiller = program.distiller = Distiller(program.params.distill, model, program.spec, ctx.device)
        model.eval()
        with torch.no_grad():
            probe = program.prepare(tensor(program.x, program.train_idx[:2]).to(ctx.device), train=False)
            distiller.check(probe, model(probe))
        return WithAids(model, distiller.aids)

    def loss(self, program: Any, model: Any, batch: Any, ctx: ProgramContext) -> tuple[Any, dict[str, float]]:
        inputs, logits, loss = self.program.forward(model, batch, ctx)
        assert self.program.distiller is not None
        return self.program.distiller.loss(inputs, logits, loss), {}

    def after_step(self, model: Any) -> None:
        assert self.program.distiller is not None
        self.program.distiller.after_step(model)

    def state_dict(self) -> dict[str, Any]:
        assert self.program.distiller is not None
        return self.program.distiller.state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state:
            assert self.program.distiller is not None
            self.program.distiller.load_state_dict(state)


class _GraphConduct(Conduct):
    """The graph trainer's reports, checkpoint and result, as they were before it moved onto the loop."""

    def __init__(self, program: GraphProgram) -> None:
        params = program.params
        super().__init__(
            error=GraphTrainingError,
            monitors=("val_distill_loss", "val_loss", "train_loss"),
            records_stopped_epoch=True,
            keep_checkpoint=params.keep_checkpoint,
            report_every_steps=4,
        )
        self.program = program
        self.revision = content_hash(ModelPackage.model_validate(params.package))

    def start_message(self, parameters: int, params: ProgramParams, place: str) -> str:
        return f"Training {parameters:,} parameters on {len(self.program.train_idx)} samples ({place})"

    def weight(self, batch: Any) -> int:
        return len(batch[1])

    def record(self, epoch: int, step: int, means: dict[str, float]) -> dict[str, Any]:
        return {"epoch": epoch, "train_loss": means.get("loss", 0.0)}

    def epoch_report(self, record: dict[str, Any], step: int) -> tuple[str, dict[str, Any]]:
        metrics = {k: round(v, 5) if isinstance(v, float) else v for k, v in record.items()}
        return _epoch_message(record), {"step": step, **metrics}

    def checkpoint_due(self, epoch: int) -> bool:
        every = self.program.params.checkpoint_every_epochs
        return bool(every) and epoch % every == 0

    def checkpoint(
        self, state: dict[str, Any], params: ProgramParams, program: Any, scheme: Scheme
    ) -> dict[str, Any]:
        # Under FSDP the optimizer state is not kept (it is sharded): a resume restarts the optimizer moments.
        return {"graph_revision": self.revision, **state, "distill": scheme.state_dict() or None}

    def check(self, checkpoint: dict[str, Any], params: ProgramParams) -> str:
        if checkpoint.get("graph_revision") != self.revision:
            return "The checkpoint was made from a different revision of this graph; train from scratch instead"
        return ""

    def restore(self, checkpoint: dict[str, Any], program: Any, scheme: Scheme) -> None:
        scheme.load_state_dict(checkpoint.get("distill") or {})

    def saved(self, checkpoint_path: Path, step: int, hooks: RunHooks) -> None:
        if not self.program.params.keep_epoch_checkpoints:
            return
        # A copy, not a link: the next save rewrites checkpoint.pt in place.
        kept = checkpoint_path.parent / EPOCH_CHECKPOINTS_DIR / f"checkpoint-{step}"
        kept.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(checkpoint_path, kept / CHECKPOINT_FILE)
        hooks.checkpoint_saved()

    def result(self, end: RunEnd) -> dict[str, Any]:
        program, params, run, spec = self.program, self.program.params, end.result, self.program.spec
        last_loss = end.history[-1]["train_loss"] if end.history else math.nan
        metrics = {f"val_{k}": v for k, v in end.final.items()}
        metrics["train_loss"] = last_loss
        kept = (run["stopped_early"] or params.keep_checkpoint) and end.checkpoint_path.exists()
        objective = program.objective
        transform = program.batch_transform
        return {
            "model_path": str(end.out_dir),
            "model_format": graph_runtime.FORMAT,
            "dataset_path": str(program.data_path.resolve()),
            "dataset_rows": len(program.x),
            "validation_split": params.validation_split,
            "seed": params.seed,
            "data_seed": run["data_seed"],
            "graph_revision": self.revision,
            "resumed_from": run["resumed_from"],
            "checkpoint": str(end.checkpoint_path) if kept else "",
            "task": spec.task,
            "objective": objective.name if objective else ("cross_entropy" if spec.task == "classification" else "mse"),
            "data_kind": spec.kind,
            "normalisation": {"mean": spec.mean, "std": spec.std} if transform and spec.mean else None,
            "online_augment": asdict(transform.augment) if transform and transform.augment else None,
            "classes": spec.classes,
            "parameters": {"total": program.n_params},
            "metrics": {k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
            "best_epoch": run["best_epoch"],
            "epochs": len(end.history),
            "steps": run["steps"],
            "history": end.history,
            "stopped_early": run["stopped_early"],
            "early_stopped": run["early_stopped"],
            "target_met": run["target_met"],
            "stop_reason": run["stop_reason"],
            "train_samples": len(program.train_idx),
            "validation_samples": len(program.val_idx),
            "seconds": run["seconds"],
            "device": run["device"],
            "optimizer": params.optimizer,
            "precision": run["precision"],
            **({"precision_note": run["precision_note"]} if "precision_note" in run else {}),
            "gradient_accumulation_steps": params.gradient_accumulation_steps,
            "ema_decay": params.extras.ema_decay,
            "distillation": program.distiller.record(program.n_params) if program.distiller else None,
            "determinism": run["determinism"],
            "distributed": run["distributed"],
        }

    def done_message(self, params: ProgramParams, stopped: bool) -> str:
        return "Training finished" + (" (stopped)" if stopped else "")


def _input_reference(
    spec: DataSpec, x: Any, train_idx: np.ndarray, data_path: Path, seed: int
) -> dict[str, Any]:
    """The training inputs' reference for drift (``input_stats``): what the deployed server's inputs are compared with."""
    if spec.kind in ("image_folder", "video_clips"):  # brightness, contrast and per-channel statistics
        sizes = None
        if spec.kind == "image_folder":
            from backend.core.engines.ml.modalities.image.data import image_files

            files = [f for f, _ in image_files(data_path)]
            picked = np.random.RandomState(seed).permutation(len(files))[:MAX_SIZE_FILES]
            sizes = input_stats.image_sizes([files[i] for i in picked])
        pieces = [(input_stats.image_features(p), input_stats.image_vectors(p)) for p in chunks(x, train_idx)]
        features = {name: np.concatenate([f[name] for f, _ in pieces]) for name in pieces[0][0]}
        if sizes:
            features["width"] = np.asarray([w for w, _ in sizes], dtype=np.float64)
            features["height"] = np.asarray([h for _, h in sizes], dtype=np.float64)
        return input_stats.build_reference(spec.kind, features, np.concatenate([v for _, v in pieces]), seed)
    if isinstance(x, np.memmap) and len(train_idx) > MAX_REFERENCE_ROWS:  # a sample describes it
        train_idx = np.sort(np.random.RandomState(seed).choice(train_idx, MAX_REFERENCE_ROWS, replace=False))
    x_train = x[train_idx]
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
