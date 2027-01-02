"""GAN training recipe for graph models (d09 §9, d13): a generator and a discriminator trained against each other.

The package's ``model`` submodel is the generator: one input ``z`` ``[B, Z]`` (noise) and one output shaped like a
data sample. A ``discriminator`` submodel takes a sample and returns one logit per row (``[B]`` or ``[B, 1]``). Each
step trains the discriminator on real rows (label 1) and generated rows (label 0), then the generator to make the
discriminator answer 1 (the non-saturating loss), both with BCE on logits and Adam(β1 = 0.5).

Data: a table (every numeric column, standardised) or a folder of images (sub-folders are ignored as labels; pixels
scaled to [-1, 1], so a ``tanh`` output fits). The generator is saved like any trained graph model, so it loads
with ``graph_runtime.load``; the discriminator's weights are kept next to it.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from backend.core.engines.ml.modalities.audio.files import WAV_SUFFIX
from backend.core.engines.ml.modalities.audio.mel import SOUND_RATE, read_wav, sound_array
from backend.core.engines.ml.modalities.audio.sound import is_sound_shape
from backend.core.engines.ml.modalities.data import DataError as GraphTrainingError
from backend.core.engines.ml.modalities.image.data import IMAGE_SUFFIXES
from backend.core.engines.ml.modalities.lazy import Rows, moments, stack
from backend.core.engines.ml.modalities.tabular.data import TABULAR_SUFFIXES
from backend.core.engines.ml.modalities.tabular import large
from backend.core.engines.ml.modalities.tabular.data import read_table as _read_table
from backend.core.engines.ml.modalities.video.frames import load_clip_pixels
from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.runtime.pictures import PICTURE_COUNT, is_picture_shape
from backend.core.engines.ml.training.conduct import Conduct, LoopState, RunEnd
from backend.core.engines.ml.training.loop_parts import DatasetSource, Scheme, Turn
from backend.core.engines.ml.training.optim import Amp, build_optimizer
from backend.core.engines.ml.training.options import OptimExtras
from backend.core.engines.ml.training.programs import (
    ProgramContext,
    ProgramParams,
    ProgramSetup,
    train_with_loop,
)
from backend.core.engines.model_studio.codegen import generate
from backend.core.engines.model_studio.mgir import ModelPackage, content_hash
from backend.core.engines.model_studio.trainer import build_module
from backend.core.engines.model_studio.validator import GRAPH_IN, Analysis, analyze

DISCRIMINATOR_SUBMODEL = "discriminator"
GENERATOR_INPUT_RANK = 2  # z: [B, Z]
IMAGE_RANK = 3  # a generated image is [C, H, W]


@dataclass
class GanTrainingParams:
    package: dict[str, Any]
    dataset_path: str
    output_dir: str
    learning_rate: float = 2e-4
    batch_size: int = 64
    num_epochs: int = 20
    max_steps: int = 0
    discriminator_steps: int = 1  # discriminator updates per generator update
    seed: int = 42
    device: str = "auto"
    optimizer: str = "adam"  # any torch optimizer of ml.training.options (Adam gets beta1 = 0.5 here)
    weight_decay: float = 0.0
    mixed_precision: str = "no"  # no | fp16 | bf16
    gradient_accumulation_steps: int = 1  # batches per update; needs discriminator_steps = 1
    extras: OptimExtras = field(default_factory=OptimExtras)  # EMA (of the generator), param groups, determinism


@dataclass
class GanSpec:
    kind: str  # gan_tabular | gan_image | gan_video
    noise_dim: int
    sample_shape: list[int]
    input_name: str = "z"
    output_name: str = ""
    features: list[str] = field(default_factory=list)
    mean: list[float] = field(default_factory=list)
    std: list[float] = field(default_factory=list)
    image_size: list[int] = field(default_factory=list)
    sound_rate: int = 0  # samples per second, when a sample is a sound (``modalities/audio/sound.py``)


def _concrete(a: Analysis, shape: Any) -> list[int | None]:
    return [a.env.concrete(d) for d in shape]


def _check_generator(a: Analysis) -> tuple[str, str, int, list[int | None]]:
    if a.errors or a.definition is None:
        raise GraphTrainingError(f"The generator graph has {len(a.errors)} error(s); fix them in Model Studio first")
    if len(a.definition.inputs) != 1 or len(a.definition.outputs) != 1:
        raise GraphTrainingError("A GAN generator needs one input (noise z: [B, Z]) and one output (a sample)")
    inp, out = a.definition.inputs[0].name, a.definition.outputs[0].name
    z_shape = _concrete(a, a.types[(GRAPH_IN, inp)].shape)
    if len(z_shape) != GENERATOR_INPUT_RANK or z_shape[1] is None:
        raise GraphTrainingError(f"The generator input '{inp}' must be noise of shape [B, Z]; it is {z_shape}")
    sample = _concrete(a, a.types[a.output_sources[out].key].shape)
    return inp, out, int(z_shape[1]), sample


def _check_discriminator(package: ModelPackage, sample: list[int | None]) -> Analysis:
    sub = package.submodels.get(DISCRIMINATOR_SUBMODEL)
    if sub is None:
        raise GraphTrainingError(
            "GAN training needs a 'discriminator' submodel: a graph from a sample to one logit per row"
        )
    a = analyze(package, definition=sub.definition)
    if a.errors or a.definition is None:
        first = a.errors[0].message if a.errors else "it is missing"
        raise GraphTrainingError(f"The discriminator graph '{sub.definition}' has errors: {first}")
    if len(a.definition.inputs) != 1 or len(a.definition.outputs) != 1:
        raise GraphTrainingError("The discriminator needs one input (a sample) and one output (a logit per row)")
    d_in = _concrete(a, a.types[(GRAPH_IN, a.definition.inputs[0].name)].shape)
    if d_in[1:] != sample[1:]:
        raise GraphTrainingError(f"The discriminator takes {d_in} but the generator makes {sample}; they must match")
    d_out = _concrete(a, a.types[a.output_sources[a.definition.outputs[0].name].key].shape)
    if len(d_out) > GENERATOR_INPUT_RANK or (len(d_out) == GENERATOR_INPUT_RANK and d_out[1] != 1):
        raise GraphTrainingError(f"The discriminator must output [B] or [B, 1] logits; it outputs {d_out}")
    return a


def _load_real(path: Path, sample: list[int | None]) -> tuple[np.ndarray, GanSpec]:
    shape = [int(d) for d in sample[1:] if d is not None]
    if len(shape) != len(sample) - 1:
        raise GraphTrainingError(f"The generator output {sample} needs fixed sizes after the batch")
    if path.is_dir():
        from PIL import Image

        if len(shape) == IMAGE_RANK + 1:
            clips = load_clip_pixels(path, shape, signed=True)
            return clips, GanSpec(kind="gan_video", noise_dim=0, sample_shape=shape, image_size=shape)
        if is_sound_shape(shape) and (recordings := sorted(path.rglob(f"*{WAV_SUFFIX}"))):
            sounds = stack(len(recordings), shape, lambda i: sound_array(*read_wav(recordings[i]), shape))
            return sounds, GanSpec(kind="gan_audio", noise_dim=0, sample_shape=shape, sound_rate=SOUND_RATE)
        if len(shape) != IMAGE_RANK:
            raise GraphTrainingError(
                f"A folder needs a generator output of [B, C, H, W] for images or [B, C, T, H, W] for videos; it is {sample}"
            )
        files = sorted(f for f in path.rglob("*") if f.suffix.lower() in IMAGE_SUFFIXES)
        if not files:
            raise GraphTrainingError(f"No images in {path}")

        def read(i: int) -> np.ndarray:
            with Image.open(files[i]) as img:
                return graph_runtime.image_array(img, shape) * 2.0 - 1.0

        return stack(len(files), shape, read), GanSpec(kind="gan_image", noise_dim=0, sample_shape=shape, image_size=shape)
    if path.suffix.lower() not in TABULAR_SUFFIXES or not path.exists():
        raise GraphTrainingError(f"Dataset not found or not supported: {path} (CSV, Parquet, JSONL or an image folder)")
    x, features, columns = _numeric_rows(path)
    if len(shape) != 1 or columns != shape[0]:
        raise GraphTrainingError(
            f"The table has {columns} numeric columns, so the generator output must be [B, {columns}]; it is {sample}"
        )
    if isinstance(x, np.memmap):  # too large to hold: a chunk at a time
        mean, std = large.statistics(x, np.arange(len(x)))
    else:
        mean, std = x.mean(axis=0), x.std(axis=0)
        std[std == 0] = 1.0
    spec = GanSpec(
        kind="gan_tabular",
        noise_dim=0,
        sample_shape=shape,
        features=features,
        mean=mean.tolist(),
        std=std.tolist(),
    )
    return large.standardize(x, mean, std) if isinstance(x, np.memmap) else (x - mean) / std, spec


def _numeric_rows(path: Path) -> tuple[np.ndarray, list[str], int]:
    """The numeric columns of the rows that have them all, their names and how many; a table too large to hold is read
    in chunks into a file mapped into memory."""
    if not large.too_large(path):
        frame = _read_table(path).select_dtypes(include="number").dropna()
        return frame.to_numpy(dtype=np.float32), [str(c) for c in frame.columns], frame.shape[1]
    columns: list[Any] = []
    for i, frame in enumerate(large.chunks(path)):  # a column is numeric when it is in every chunk
        numeric = set(frame.select_dtypes(include="number").columns)
        columns = [c for c in (frame.columns if i == 0 else columns) if c in numeric]
    rows = sum(len(frame[columns].dropna()) for frame in large.chunks(path))
    x = large.mapped((rows, len(columns)))
    at = 0
    for frame in large.chunks(path):
        part = frame[columns].dropna()
        x[at : at + len(part)] = part.to_numpy(dtype=np.float32)
        at += len(part)
    return x, [str(c) for c in columns], len(columns)


def train_gan(params: GanTrainingParams, hooks: RunHooks | None = None) -> dict[str, Any]:
    """Train the generator and discriminator; returns paths, losses and history. Honours pause and stop."""
    if params.gradient_accumulation_steps > 1 and params.discriminator_steps != 1:
        raise GraphTrainingError("Gradient accumulation needs discriminator_steps = 1")
    return train_with_loop(GanProgram(params), _loop_params(params), hooks or RunHooks())


def _loop_params(params: GanTrainingParams) -> ProgramParams:
    return ProgramParams(
        program="gan",
        dataset_path=params.dataset_path,
        output_dir=params.output_dir,
        package=params.package,
        learning_rate=params.learning_rate,
        weight_decay=params.weight_decay,
        batch_size=params.batch_size,
        num_epochs=params.num_epochs,
        max_steps=params.max_steps,
        optimizer=params.optimizer,
        scheduler="constant",
        grad_clip=0.0,
        seed=params.seed,
        device=params.device,
        mixed_precision=params.mixed_precision,
        gradient_accumulation_steps=params.gradient_accumulation_steps,
        validation_split=0.0,
        extras=params.extras,
    )


def _adversarial_optimizer(params: GanTrainingParams, module: Any) -> Any:
    try:
        optimizer = build_optimizer(
            params.optimizer, module, params.learning_rate, params.weight_decay, params.extras.no_decay_bias_norm,
            params.extras.lr_multipliers,
        )
    except ValueError as exc:
        raise GraphTrainingError(str(exc)) from exc
    for group in optimizer.param_groups:
        if "betas" in group:
            group["betas"] = (0.5, group["betas"][1])
    return optimizer


class GanProgram:
    """The generator is the run's model (averaged, and saved like any graph model); the discriminator and the way the
    two learn against each other are the scheme's."""

    def __init__(self, params: GanTrainingParams) -> None:
        self.params = params
        self.makes_sound = False

    def setup(self, ctx: ProgramContext) -> ProgramSetup:
        import torch

        params = self.params
        np.random.seed(params.seed)
        self.package = ModelPackage.model_validate(params.package)
        g_analysis = analyze(self.package)
        inp, out, noise_dim, sample = _check_generator(g_analysis)
        d_analysis = _check_discriminator(self.package, sample)

        self.data_path = Path(params.dataset_path)
        ctx.hooks.report(2, f"Reading {self.data_path.name}", {})
        self.x, self.spec = _load_real(self.data_path, sample)
        self.spec.noise_dim, self.spec.input_name, self.spec.output_name = noise_dim, inp, out

        g_module, self.g_source = build_module(g_analysis)
        generator = g_module.build_model().to(ctx.device)
        d_ns: dict[str, Any] = {}
        source = generate(d_analysis, factory="build_discriminator")["files"]["model.py"]
        exec(compile(source, "<mgir:d>", "exec"), d_ns)
        self.discriminator = d_ns["build_discriminator"]().to(ctx.device)
        self.noise_generator = torch.Generator(device="cpu").manual_seed(params.seed + 1)
        self.preview_noise = torch.randn(
            PICTURE_COUNT, noise_dim, generator=torch.Generator().manual_seed(params.seed)
        )
        return ProgramSetup(generator, Rows(self.x))

    def noise(self, n: int, ctx: ProgramContext) -> Any:
        import torch

        return torch.randn(n, self.spec.noise_dim, generator=self.noise_generator).to(ctx.device)

    def data_source(self, setup: ProgramSetup, ctx: ProgramContext) -> DatasetSource:
        batch_size = self.params.batch_size
        return DatasetSource(setup.train_set, batch_size, self.params.seed, drop_last=len(self.x) > batch_size)

    def learning_scheme(self, ctx: ProgramContext) -> Scheme:
        return _Adversarial(self, ctx)

    def conduct(self) -> Conduct:
        return _GanConduct(self)

    def step(self, model: Any, batch: Any, ctx: ProgramContext) -> tuple[Any, dict[str, float]]:
        raise NotImplementedError("a GAN learns through its scheme")

    def evaluate(self, model: Any, val_set: Any, ctx: ProgramContext) -> dict[str, float]:
        return {}

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        return None

    def preview(self, model: Any, ctx: ProgramContext) -> Any:
        if not is_picture_shape(self.spec.sample_shape):
            return None
        return model(self.preview_noise.to(ctx.device))

    def save(self, out_dir: Path, model: Any, weights: dict[str, Any], ctx: ProgramContext) -> dict[str, Any]:
        import torch
        from safetensors.torch import save_file

        model.eval()
        with torch.no_grad():
            made = model(self.noise(min(len(self.x), 1024), ctx)).cpu().numpy()
        samples = made.reshape(-1, int(np.prod(self.spec.sample_shape)))
        mean, std = moments(self.x)
        # mean |difference| of per-feature mean and std, generated vs real (scaled data)
        gap = float(np.abs(samples.mean(0) - mean).mean() + np.abs(samples.std(0) - std).mean())

        save_file({k: v.contiguous() for k, v in weights.items()}, str(out_dir / "weights.safetensors"))
        save_file(
            {k: v.contiguous() for k, v in self.discriminator.state_dict().items()},
            str(out_dir / "discriminator.safetensors"),
        )
        (out_dir / "model.py").write_text(self.g_source)
        (out_dir / "graph.json").write_text(json.dumps(self.package.model_dump(mode="json"), indent=2))
        (out_dir / "spec.json").write_text(json.dumps(asdict(self.spec), indent=2))
        return {
            "moment_gap": gap,
            "parameters": {
                "generator": sum(p.numel() for p in model.parameters()),
                "discriminator": sum(p.numel() for p in self.discriminator.parameters()),
            },
        }


class _Adversarial(Scheme):
    """Each batch: the discriminator learns real (1) from generated (0), then the generator learns to be taken for
    real (the non-saturating loss), both with BCE on logits."""

    def __init__(self, program: GanProgram, ctx: ProgramContext) -> None:
        self.program = program
        params = program.params
        self.d_optimizer = _adversarial_optimizer(params, program.discriminator)
        self.d_amp = Amp(params.mixed_precision, ctx.device)

    def optimizer(self, model: Any, params: ProgramParams) -> Any:
        return _adversarial_optimizer(self.program.params, model)

    def update(self, turn: Turn) -> tuple[Any, dict[str, Any]]:
        import torch

        program, params, ctx = self.program, self.program.params, turn.ctx
        generator, discriminator = turn.model, program.discriminator
        bce = torch.nn.functional.binary_cross_entropy_with_logits
        accumulating = params.gradient_accumulation_steps > 1
        (real,) = turn.batch
        real = real.to(ctx.device)
        n = real.shape[0]
        ones, zeros = torch.ones(n, device=ctx.device), torch.zeros(n, device=ctx.device)
        for _ in range(params.discriminator_steps):
            if not accumulating:
                self.d_optimizer.zero_grad()
            with self.d_amp.autocast():
                fake = generator(program.noise(n, ctx)).detach()
                real_logits = discriminator(real).reshape(-1)
                fake_logits = discriminator(fake).reshape(-1)
                d_loss = bce(real_logits, ones) + bce(fake_logits, zeros)
            self.d_amp.backward(d_loss / turn.window)
            if turn.boundary:
                self.d_amp.step(self.d_optimizer)
                self.d_optimizer.zero_grad()
        if not accumulating:
            turn.optimizer.zero_grad()
        discriminator.requires_grad_(False)  # the generator's loss must not add to the discriminator's gradients
        with turn.amp.autocast():
            g_loss = bce(discriminator(generator(program.noise(n, ctx))).reshape(-1), ones)
        turn.amp.backward(g_loss / turn.window)
        discriminator.requires_grad_(True)
        if turn.boundary:
            turn.amp.step(turn.optimizer)
            turn.optimizer.zero_grad()
        metrics = {
            "d_loss": d_loss.detach(),
            "g_loss": g_loss.detach(),
            "d_real": torch.sigmoid(real_logits.detach()).mean(),  # mean D(x) on real rows; 0.5 means it cannot tell
            "d_fake": torch.sigmoid(fake_logits.detach()).mean(),
        }
        return d_loss.detach() + g_loss.detach(), metrics


class _GanConduct(Conduct):
    """Two losses an epoch, no checkpoints (a GAN run cannot be resumed) and the GAN's run record."""

    def __init__(self, program: GanProgram) -> None:
        super().__init__(error=GraphTrainingError, monitors=(), records_stopped_epoch=True)
        self.program = program

    def record(self, epoch: int, step: int, means: dict[str, float]) -> dict[str, Any]:
        if "d_loss" not in means:  # stopped before the epoch's first batch
            return {}
        return {"epoch": epoch, "step": step, **{k: v for k, v in means.items() if k != "loss"}}

    def epoch_report(self, record: dict[str, Any], step: int) -> tuple[str, dict[str, Any]]:
        message = f"epoch {record['epoch']}, D loss {record['d_loss']:.3f}, G loss {record['g_loss']:.3f}"
        return message, {k: v for k, v in record.items() if k != "epoch"}

    def checkpoint_due(self, epoch: int) -> bool:
        return False

    def write(self, at: LoopState) -> None:
        return None

    def result(self, end: RunEnd) -> dict[str, Any]:
        program, params, run = self.program, self.program.params, end.result
        last = end.history[-1] if end.history else {}
        metrics = {
            "d_loss": last.get("d_loss", math.nan),
            "g_loss": last.get("g_loss", math.nan),
            "moment_gap": end.extra["moment_gap"],
        }
        return {
            "model_path": str(end.out_dir),
            "model_format": graph_runtime.FORMAT,
            "task": "gan",
            "dataset_path": str(program.data_path.resolve()),
            "dataset_rows": len(program.x),
            "data_kind": program.spec.kind,
            "graph_revision": content_hash(program.package),
            "noise_dim": program.spec.noise_dim,
            "parameters": end.extra["parameters"],
            "metrics": {k: round(v, 6) for k, v in metrics.items()},
            "history": end.history,
            "epochs": len(end.history),
            "steps": run["steps"],
            "stopped_early": run["stopped_early"],
            "seconds": run["seconds"],
            "device": run["device"],
            "optimizer": params.optimizer,
            "precision": run["precision"],
            **({"precision_note": run["precision_note"]} if "precision_note" in run else {}),
            "gradient_accumulation_steps": params.gradient_accumulation_steps,
            "ema_decay": params.extras.ema_decay,
            "determinism": run["determinism"],
        }

    def done_message(self, params: ProgramParams, stopped: bool) -> str:
        return "GAN training finished" + (" (stopped)" if stopped else "")
