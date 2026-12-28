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

import contextlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from backend.core.engines.ml.modalities.audio.mel import SOUND_RATE
from backend.core.engines.ml.modalities.audio.modality import WAV_SUFFIX
from backend.core.engines.ml.modalities.audio.sound import is_sound_shape, load_sounds
from backend.core.engines.ml.modalities.data import DataError as GraphTrainingError
from backend.core.engines.ml.modalities.image.data import IMAGE_SUFFIXES
from backend.core.engines.ml.modalities.tabular.data import TABULAR_SUFFIXES
from backend.core.engines.ml.modalities.tabular.data import read_table as _read_table
from backend.core.engines.ml.modalities.video.frames import load_clip_pixels
from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.runtime.pictures import PICTURE_COUNT, PreviewClock, is_picture_shape, save_pictures
from backend.core.engines.ml.training.optim import Amp, build_optimizer, determinism, make_ema
from backend.core.engines.ml.training.options import OptimExtras
from backend.core.engines.model_studio.codegen import generate
from backend.core.engines.model_studio.mgir import ModelPackage, content_hash
from backend.core.engines.model_studio.trainer import build_module
from backend.core.engines.model_studio.validator import GRAPH_IN, Analysis, analyze

DISCRIMINATOR_SUBMODEL = "discriminator"
GENERATOR_INPUT_RANK = 2  # z: [B, Z]
IMAGE_RANK = 3  # a generated image is [C, H, W]
SAMPLE_PROGRESS_EVERY = 1  # report after every epoch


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
            clips = load_clip_pixels(path, shape) * 2.0 - 1.0
            return clips, GanSpec(kind="gan_video", noise_dim=0, sample_shape=shape, image_size=shape)
        if is_sound_shape(shape) and (recordings := sorted(path.rglob(f"*{WAV_SUFFIX}"))):
            sounds = load_sounds(recordings, shape)
            return sounds, GanSpec(kind="gan_audio", noise_dim=0, sample_shape=shape, sound_rate=SOUND_RATE)
        if len(shape) != IMAGE_RANK:
            raise GraphTrainingError(
                f"A folder needs a generator output of [B, C, H, W] for images or [B, C, T, H, W] for videos; it is {sample}"
            )
        files = sorted(f for f in path.rglob("*") if f.suffix.lower() in IMAGE_SUFFIXES)
        if not files:
            raise GraphTrainingError(f"No images in {path}")
        x = np.empty((len(files), *shape), dtype=np.float32)
        for i, f in enumerate(files):
            with Image.open(f) as img:
                x[i] = graph_runtime.image_array(img, shape) * 2.0 - 1.0
        return x, GanSpec(kind="gan_image", noise_dim=0, sample_shape=shape, image_size=shape)
    if path.suffix.lower() not in TABULAR_SUFFIXES or not path.exists():
        raise GraphTrainingError(f"Dataset not found or not supported: {path} (CSV, Parquet, JSONL or an image folder)")
    frame = _read_table(path).select_dtypes(include="number").dropna()
    if len(shape) != 1 or frame.shape[1] != shape[0]:
        raise GraphTrainingError(
            f"The table has {frame.shape[1]} numeric columns, so the generator output must be [B, {frame.shape[1]}]; "
            f"it is {sample}"
        )
    x = frame.to_numpy(dtype=np.float32)
    mean, std = x.mean(axis=0), x.std(axis=0)
    std[std == 0] = 1.0
    spec = GanSpec(
        kind="gan_tabular",
        noise_dim=0,
        sample_shape=shape,
        features=[str(c) for c in frame.columns],
        mean=mean.tolist(),
        std=std.tolist(),
    )
    return (x - mean) / std, spec


def train_gan(params: GanTrainingParams, hooks: RunHooks | None = None) -> dict[str, Any]:
    """Train the generator and discriminator; returns paths, losses and history. Honours pause and stop."""
    with determinism(params.extras.deterministic) as determinism_state:
        return _train_gan(params, hooks or RunHooks(), determinism_state)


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


def _train_gan(params: GanTrainingParams, hooks: RunHooks, determinism_state: dict[str, Any]) -> dict[str, Any]:
    import torch
    from safetensors.torch import save_file

    started = time.time()
    accumulation = params.gradient_accumulation_steps
    if accumulation > 1 and params.discriminator_steps != 1:
        raise GraphTrainingError("Gradient accumulation needs discriminator_steps = 1")
    torch.manual_seed(params.seed)
    np.random.seed(params.seed)

    package = ModelPackage.model_validate(params.package)
    g_analysis = analyze(package)
    inp, out, noise_dim, sample = _check_generator(g_analysis)
    d_analysis = _check_discriminator(package, sample)

    data_path = Path(params.dataset_path)
    hooks.report(2, f"Reading {data_path.name}", {})
    x, spec = _load_real(data_path, sample)
    spec.noise_dim, spec.input_name, spec.output_name = noise_dim, inp, out

    device = torch.device("cuda" if params.device != "cpu" and torch.cuda.is_available() else "cpu")
    g_module, g_source = build_module(g_analysis)
    generator = g_module.build_model().to(device)
    d_ns: dict[str, Any] = {}
    exec(compile(generate(d_analysis, factory="build_discriminator")["files"]["model.py"], "<mgir:d>", "exec"), d_ns)
    discriminator = d_ns["build_discriminator"]().to(device)

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(x)),
        batch_size=params.batch_size,
        shuffle=True,
        drop_last=len(x) > params.batch_size,
        generator=torch.Generator().manual_seed(params.seed),
    )
    total_steps = math.ceil(max(1, len(loader)) / accumulation) * params.num_epochs
    if params.max_steps:
        total_steps = min(total_steps, params.max_steps)
    opt_g = _adversarial_optimizer(params, generator)
    opt_d = _adversarial_optimizer(params, discriminator)
    amp_g, amp_d = Amp(params.mixed_precision, device), Amp(params.mixed_precision, device)
    ema = make_ema(generator, params.extras.ema_decay)
    bce = torch.nn.BCEWithLogitsLoss()
    noise_gen = torch.Generator(device="cpu").manual_seed(params.seed + 1)

    def noise(n: int) -> Any:
        return torch.randn(n, noise_dim, generator=noise_gen).to(device)

    def logits(batch: Any) -> Any:
        return discriminator(batch).reshape(-1)

    paused = 0.0

    def check_control() -> bool:
        nonlocal paused
        signal = hooks.control()
        if signal == "paused":
            t0 = time.time()
            hooks.report(None, "Paused", {})
            while signal == "paused":
                time.sleep(0.5)
                signal = hooks.control()
            paused += time.time() - t0
        return signal == "stopped"

    out_dir = Path(params.output_dir)
    preview_noise = torch.randn(PICTURE_COUNT, noise_dim, generator=torch.Generator().manual_seed(params.seed))

    def save_preview() -> None:
        if not is_picture_shape(spec.sample_shape):
            return
        generator.eval()
        with torch.no_grad(), ema.applied(generator) if ema else contextlib.nullcontext():
            save_pictures(generator(preview_noise.to(device)), out_dir, step)
        generator.train()

    previews = PreviewClock(total_steps)
    history: list[dict[str, Any]] = []
    step, stopped = 0, False
    for epoch in range(1, params.num_epochs + 1):
        d_total = g_total = real_total = fake_total = 0.0
        batches = 0
        opt_d.zero_grad()
        opt_g.zero_grad()
        for (real,) in loader:
            if check_control():
                stopped = True
                break
            real = real.to(device)
            n = real.shape[0]
            ones, zeros = torch.ones(n, device=device), torch.zeros(n, device=device)
            window = min(accumulation, len(loader) - (batches // accumulation) * accumulation)
            boundary = (batches + 1) % accumulation == 0 or batches == len(loader) - 1
            for _ in range(params.discriminator_steps):
                if accumulation == 1:
                    opt_d.zero_grad()
                with amp_d.autocast():
                    fake = generator(noise(n)).detach()
                    real_logits, fake_logits = logits(real), logits(fake)
                    d_loss = bce(real_logits, ones) + bce(fake_logits, zeros)
                amp_d.backward(d_loss / window)
                if boundary:
                    amp_d.step(opt_d)
                    opt_d.zero_grad()
            if accumulation == 1:
                opt_g.zero_grad()
            discriminator.requires_grad_(False)  # the generator's loss must not add to the discriminator's gradients
            with amp_g.autocast():
                g_loss = bce(logits(generator(noise(n))), ones)
            amp_g.backward(g_loss / window)
            discriminator.requires_grad_(True)
            if boundary:
                amp_g.step(opt_g)
                opt_g.zero_grad()
                if ema:
                    ema.update(generator)
            d_total += float(d_loss)
            g_total += float(g_loss)
            real_total += float(torch.sigmoid(real_logits).mean())
            fake_total += float(torch.sigmoid(fake_logits).mean())
            batches += 1
            step += boundary
            if step >= total_steps:
                break
        if batches:
            record = {
                "epoch": epoch,
                "step": step,
                "d_loss": d_total / batches,
                "g_loss": g_total / batches,
                "d_real": real_total / batches,  # mean D(x) on real rows; 0.5 means it cannot tell
                "d_fake": fake_total / batches,
            }
            history.append(record)
            hooks.report(
                5 + 90 * step / total_steps,
                f"epoch {epoch}, D loss {record['d_loss']:.3f}, G loss {record['g_loss']:.3f}",
                {k: v for k, v in record.items() if k != "epoch"},
            )
        if stopped or step >= total_steps:
            break
        if previews.due(step):
            save_preview()

    save_preview()
    generator.eval()
    with torch.no_grad(), ema.applied(generator) if ema else contextlib.nullcontext():
        samples = generator(noise(min(len(x), 1024))).cpu().numpy().reshape(-1, int(np.prod(spec.sample_shape)))
    real_flat = x.reshape(len(x), -1)
    moment_gap = float(
        np.abs(samples.mean(0) - real_flat.mean(0)).mean() + np.abs(samples.std(0) - real_flat.std(0)).mean()
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    generator_weights = ema.shadow if ema else generator.state_dict()
    save_file({k: v.contiguous() for k, v in generator_weights.items()}, str(out_dir / "weights.safetensors"))
    save_file(
        {k: v.contiguous() for k, v in discriminator.state_dict().items()}, str(out_dir / "discriminator.safetensors")
    )
    (out_dir / "model.py").write_text(g_source)
    (out_dir / "graph.json").write_text(json.dumps(package.model_dump(mode="json"), indent=2))
    (out_dir / "spec.json").write_text(json.dumps(asdict(spec), indent=2))
    last = history[-1] if history else {}
    metrics = {
        "d_loss": last.get("d_loss", math.nan),
        "g_loss": last.get("g_loss", math.nan),
        "moment_gap": moment_gap,  # mean |difference| of per-feature mean and std, generated vs real (scaled data)
    }
    rounded = {k: round(v, 6) for k, v in metrics.items()}
    result: dict[str, Any] = {
        "model_path": str(out_dir),
        "model_format": graph_runtime.FORMAT,
        "task": "gan",
        "dataset_path": str(data_path.resolve()),
        "dataset_rows": len(x),
        "data_kind": spec.kind,
        "graph_revision": content_hash(package),
        "noise_dim": noise_dim,
        "parameters": {
            "generator": sum(p.numel() for p in generator.parameters()),
            "discriminator": sum(p.numel() for p in discriminator.parameters()),
        },
        "metrics": rounded,
        "history": history,
        "epochs": len(history),
        "steps": step,
        "stopped_early": stopped,
        "seconds": round(time.time() - started - paused, 2),
        "device": device.type,
        "optimizer": params.optimizer,
        "precision": amp_g.mode,
        **({"precision_note": amp_g.note} if amp_g.note else {}),
        "gradient_accumulation_steps": accumulation,
        "ema_decay": params.extras.ema_decay,
        "determinism": determinism_state,
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, default=str))
    hooks.report(100, "GAN training finished" + (" (stopped)" if stopped else ""), rounded)
    return result
