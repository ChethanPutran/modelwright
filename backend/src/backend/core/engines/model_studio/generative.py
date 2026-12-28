"""VAE, diffusion and flow-matching training programs for Model Studio graphs (loop programs of ml/training/programs.py).

**VAE**: one graph with one input ``x`` and three outputs named ``recon``, ``mu`` and ``logvar`` (``pack.vae.Reparameterize``
between encoder and decoder). Loss: squared error summed over features plus ``beta`` times the Gaussian KL (the
``pack.vae.GaussianKL`` formula), averaged over the batch.

**Diffusion (DDPM)**: one graph with two inputs, the noisy sample (any rank) and the timestep ``t`` (rank 1, e.g. into
``pack.diffusion.TimestepEmbedding``), and one output shaped like the sample: the predicted noise. Linear beta schedule
scaled to ``timesteps``; ``ddpm_sample`` is the ancestral sampler.

**Flow matching**: the same graph as diffusion, but the output is a velocity. Straight paths from noise (t = 0) to
data (t = 1); the graph sees ``t * time_scale`` (default 1000, the range of DDPM step indices, so a sinusoidal timestep
embedding varies across it). ``flow_sample`` integrates the velocity with ``steps`` Euler steps.

**In a latent space**: with the option ``autoencoder`` (a folder trained with the VAE program), diffusion and flow matching
learn the autoencoder's codes, and samples are decoded (``latent.LatentSpace``).

Data is a table (numeric columns, standardised), an image folder or a folder of videos (pixels in [-1, 1]), as for
the GAN.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn

from backend.core.engines.ml.modalities.data import DataError, split_seed
from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.ml.runtime.pictures import PICTURE_COUNT, is_picture_shape
from backend.core.engines.ml.training.programs import ProgramContext, ProgramSetup
from backend.core.engines.model_studio.gan import GanSpec, _load_real
from backend.core.engines.model_studio.latent import LatentSpace
from backend.core.engines.model_studio.mgir import ModelPackage, content_hash
from backend.core.engines.model_studio.trainer import build_module
from backend.core.engines.model_studio.validator import GRAPH_IN, Analysis, analyze

VAE_OUTPUTS = ("recon", "mu", "logvar")
DIFFUSION_INPUTS = 2
SAMPLE_COUNT = 256
CLIP_AXES = 4  # [C, T, H, W]
CLIP_SAMPLE_COUNT = 32  # a clip takes many times as long to make as a picture
BETA_START, BETA_END, REFERENCE_STEPS = 1e-4, 0.02, 1000  # the DDPM paper's schedule, rescaled to ``timesteps``
DEFAULT_TIMESTEPS = 100
DEFAULT_FLOW_STEPS = 50  # Euler steps when sampling a flow-matching model


def _concrete(a: Analysis, shape: Any) -> list[int | None]:
    return [a.env.concrete(d) for d in shape]


def _analysis(ctx: ProgramContext) -> Analysis:
    package = ModelPackage.model_validate(ctx.params.package)
    a = analyze(package)
    if a.errors or a.definition is None:
        first = a.errors[0].message if a.errors else "it is missing"
        raise DataError(f"The graph has {len(a.errors)} error(s), first: {first}; open it in Model Studio and fix them")
    return a


def _split(x: np.ndarray, ctx: ProgramContext) -> tuple[Any, Any]:
    rng = np.random.RandomState(split_seed(ctx.params.data_seed, ctx.params.seed))
    order = rng.permutation(len(x))
    n_val = int(len(x) * ctx.params.validation_split)
    val_idx, train_idx = order[:n_val], order[n_val:]
    xt = torch.from_numpy(x)
    train = torch.utils.data.TensorDataset(xt[train_idx])
    return train, torch.utils.data.TensorDataset(xt[val_idx]) if n_val else None


class _Generative:
    """What the two programs share: data loading, the model files and the (empty) extra state."""

    kind = ""
    spec: GanSpec
    source: str
    analysis: Analysis
    real: np.ndarray

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        return None

    def _files(self, out_dir: Path, weights: dict[str, torch.Tensor], ctx: ProgramContext) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in weights.items()}, str(out_dir / "weights.safetensors"))
        (out_dir / "model.py").write_text(self.source)
        package = ModelPackage.model_validate(ctx.params.package)
        (out_dir / "graph.json").write_text(json.dumps(package.model_dump(mode="json"), indent=2))
        (out_dir / "spec.json").write_text(json.dumps(asdict(self.spec), indent=2))


class VaeProgram(_Generative):
    kind = "vae"

    def setup(self, ctx: ProgramContext) -> ProgramSetup:
        a = _analysis(ctx)
        d = a.definition
        assert d is not None
        names = tuple(o.name for o in d.outputs)
        if len(d.inputs) != 1 or names != VAE_OUTPUTS:
            raise DataError(
                f"A VAE graph needs one input and outputs named {', '.join(VAE_OUTPUTS)} in that order; it has {names}"
            )
        in_name = d.inputs[0].name
        sample = _concrete(a, a.types[(GRAPH_IN, in_name)].shape)
        recon = _concrete(a, a.types[a.output_sources["recon"].key].shape)
        if recon != sample:
            raise DataError(f"The reconstruction is {recon} but the input is {sample}; they must match")
        x, spec = _load_real(Path(ctx.params.dataset_path), sample)
        spec.kind = spec.kind.replace("gan_", "vae_")
        spec.input_name, spec.output_name = in_name, "recon"
        self.spec, self.analysis, self.real = spec, a, x
        module, self.source = build_module(a)
        self.beta = float(ctx.params.options.get("beta", 1.0))
        train, val = _split(x, ctx)
        return ProgramSetup(module.build_model(), train, val)

    def _losses(self, model: nn.Module, batch: Any, ctx: ProgramContext) -> tuple[torch.Tensor, dict[str, float]]:
        (x,) = batch
        x = x.to(ctx.device)
        recon, mu, logvar = model(x)
        recon_loss = ((recon - x) ** 2).flatten(1).sum(1).mean()
        kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).flatten(1).sum(1)).mean()  # a code may have any shape
        return recon_loss + self.beta * kl, {"recon": float(recon_loss.detach()), "kl": float(kl.detach())}

    def step(self, model: nn.Module, batch: Any, ctx: ProgramContext) -> tuple[torch.Tensor, dict[str, float]]:
        return self._losses(model, batch, ctx)

    def evaluate(self, model: nn.Module, val_set: Any, ctx: ProgramContext) -> dict[str, float]:
        totals: dict[str, float] = {}
        n = 0
        for start in range(0, len(val_set), 256):
            batch = val_set[start : start + 256]
            loss, parts = self._losses(model, batch, ctx)
            m = len(batch[0])
            for k, v in {"loss": float(loss), **parts}.items():
                totals[k] = totals.get(k, 0.0) + v * m
            n += m
        return {k: v / max(n, 1) for k, v in totals.items()}

    def preview(self, model: nn.Module, ctx: ProgramContext) -> torch.Tensor | None:
        """Real pictures in the first row and the model's reconstruction of each below it."""
        if not is_picture_shape(self.spec.sample_shape):
            return None
        real = torch.from_numpy(self.real[: PICTURE_COUNT // 2]).to(ctx.device)
        return torch.cat([real, model(real)[0]])

    def save(
        self, out_dir: Path, model: nn.Module, weights: dict[str, torch.Tensor], ctx: ProgramContext
    ) -> dict[str, Any]:
        self._files(out_dir, weights, ctx)
        return {
            "model_format": graph_runtime.FORMAT,
            "graph_revision": content_hash(ModelPackage.model_validate(ctx.params.package)),
            "data_kind": self.spec.kind,
            "beta": self.beta,
            "dataset_rows": len(self.real),
        }


def beta_schedule(timesteps: int) -> torch.Tensor:
    scale = REFERENCE_STEPS / timesteps
    return torch.linspace(BETA_START * scale, min(BETA_END * scale, 0.999), timesteps)


@torch.no_grad()
def ddpm_sample(
    model: nn.Module,
    betas: torch.Tensor,
    shape: list[int],
    n: int,
    x_first: bool = True,
    int_t: bool = True,
    seed: int = 0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Ancestral DDPM sampling: ``n`` samples of ``shape`` from noise; ``model(x_t, t)`` (or ``(t, x_t)``) predicts eps."""
    device = device or next(model.parameters()).device
    gen = torch.Generator().manual_seed(seed)
    alphas = 1.0 - betas
    bar = torch.cumprod(alphas, 0)
    x = torch.randn(n, *shape, generator=gen).to(device)
    model.eval()
    for t in reversed(range(len(betas))):
        tt = torch.full((n,), t, device=device, dtype=torch.int64 if int_t else torch.float32)
        eps = model(x, tt) if x_first else model(tt, x)
        mean = (x - betas[t] / torch.sqrt(1 - bar[t]) * eps) / torch.sqrt(alphas[t])
        x = mean + (torch.sqrt(betas[t]) * torch.randn(x.shape, generator=gen).to(device) if t > 0 else 0.0)
    return x


class _TimeConditioned(_Generative):
    """What diffusion and flow matching share: a graph taking the sample and a time ``t`` [B] and returning a tensor
    shaped like the sample, validation on fixed noise, the noise stream in checkpoints, and the sample check."""

    x_first: bool
    int_t: bool
    noise: torch.Generator
    latent: LatentSpace | None = None
    shape: list[int]  # what the graph makes: a sample, or its code in a latent space

    def _setup_graph(self, ctx: ProgramContext, label: str, target: str) -> ProgramSetup:
        a = _analysis(ctx)
        d = a.definition
        assert d is not None
        if len(d.inputs) != DIFFUSION_INPUTS or len(d.outputs) != 1:
            raise DataError(
                f"A {label} graph needs two inputs (the noisy sample and the timestep t [B]) and one output (the {target})"
            )
        types = [a.types[(GRAPH_IN, i.name)] for i in d.inputs]
        t_index = next((i for i, t in enumerate(types) if t.rank == 1), None)
        if t_index is None:
            raise DataError(f"One {label} input must be the timestep t of shape [B]")
        self.x_first = t_index == 1
        x_index = 1 - t_index
        sample = _concrete(a, types[x_index].shape)
        out = _concrete(a, a.types[a.output_sources[d.outputs[0].name].key].shape)
        if out != sample:
            raise DataError(f"The graph predicts {out} but the sample is {sample}; the {target} must match the sample")
        self.int_t = types[t_index].dtype.startswith(("int", "uint"))
        self.shape = [int(v) for v in sample[1:] if v is not None]
        folder = str(ctx.params.options.get("autoencoder", ""))
        self.latent = LatentSpace(folder, ctx.device) if folder else None
        x, spec = _load_real(Path(ctx.params.dataset_path), [None, *self.latent.pixel_shape] if self.latent else sample)
        learned = x
        if self.latent:
            learned = self.latent.fit(torch.from_numpy(x)).numpy()
            if list(learned.shape[1:]) != self.shape:
                raise DataError(
                    f"The graph makes {self.shape} but the autoencoder's codes are {list(learned.shape[1:])}; "
                    f"they must match"
                )
        spec.kind = spec.kind.replace("gan_", f"{self.kind}_")
        spec.input_name, spec.output_name = d.inputs[x_index].name, d.outputs[0].name
        self.spec, self.analysis, self.real = spec, a, x
        module, self.source = build_module(a)
        self.noise = torch.Generator().manual_seed(ctx.params.seed + 7 + (ctx.dist.rank if ctx.dist else 0))
        train, val = _split(learned, ctx)
        return ProgramSetup(module.build_model(), train, val)

    def _call(self, model: nn.Module, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = model(x, t) if self.x_first else model(t, x)
        return out

    def _loss(self, model: nn.Module, batch: Any, ctx: ProgramContext) -> torch.Tensor:
        raise NotImplementedError

    def step(self, model: nn.Module, batch: Any, ctx: ProgramContext) -> tuple[torch.Tensor, dict[str, float]]:
        return self._loss(model, batch, ctx), {}

    def evaluate(self, model: nn.Module, val_set: Any, ctx: ProgramContext) -> dict[str, float]:
        saved = self.noise.get_state()
        self.noise.manual_seed(0)  # the same noise and timesteps every time, so validation losses compare
        losses = [float(self._loss(model, val_set[s : s + 256], ctx)) for s in range(0, len(val_set), 256)]
        self.noise.set_state(saved)
        return {"loss": sum(losses) / max(len(losses), 1)}

    def state_dict(self) -> dict[str, Any]:
        return {"noise": self.noise.get_state()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "noise" in state:
            self.noise.set_state(state["noise"].cpu())

    def _sample(self, model: nn.Module, n: int, ctx: ProgramContext) -> torch.Tensor:
        """``n`` samples of the model, from the noise of the run's seed."""
        made = self._generate(model, n, ctx)
        return self.latent.decode(made) if self.latent else made

    def _generate(self, model: nn.Module, n: int, ctx: ProgramContext) -> torch.Tensor:
        """``n`` tensors shaped like the graph's output."""
        raise NotImplementedError

    def _files(self, out_dir: Path, weights: dict[str, torch.Tensor], ctx: ProgramContext) -> None:
        super()._files(out_dir, weights, ctx)
        if self.latent:
            self.latent.save(out_dir)

    def preview(self, model: nn.Module, ctx: ProgramContext) -> torch.Tensor | None:
        if not is_picture_shape(self.spec.sample_shape) or not self._can_sample(ctx):
            return None
        return self._sample(model, PICTURE_COUNT, ctx)

    def _record(self, ctx: ProgramContext) -> dict[str, Any]:
        return {
            "model_format": graph_runtime.FORMAT,
            "graph_revision": content_hash(ModelPackage.model_validate(ctx.params.package)),
            "data_kind": self.spec.kind,
            "dataset_rows": len(self.real),
            "latent_shape": self.shape if self.latent else None,
        }

    def _moment_gap(self, model: nn.Module, ctx: ProgramContext) -> float:
        """Mean absolute gap of the per-feature mean and spread between generated and real data (0 = same moments)."""
        most = CLIP_SAMPLE_COUNT if len(self.spec.sample_shape) == CLIP_AXES else SAMPLE_COUNT
        samples = self._sample(model, min(len(self.real), most), ctx)
        made = samples.cpu().numpy().reshape(len(samples), -1)
        real = self.real.reshape(len(self.real), -1)
        gap = float(np.abs(made.mean(0) - real.mean(0)).mean() + np.abs(made.std(0) - real.std(0)).mean())
        return round(gap if math.isfinite(gap) else float("nan"), 6)

    @staticmethod
    def _can_sample(ctx: ProgramContext) -> bool:
        return ctx.dist is None or ctx.dist.strategy != "fsdp"  # a sharded forward is collective, rank 0 cannot run it alone


class DiffusionProgram(_TimeConditioned):
    kind = "diffusion"

    def setup(self, ctx: ProgramContext) -> ProgramSetup:
        self.timesteps = int(ctx.params.options.get("timesteps", DEFAULT_TIMESTEPS))
        if self.timesteps < 2:  # noqa: PLR2004
            raise DataError("timesteps must be at least 2")
        setup = self._setup_graph(ctx, "diffusion", "noise")
        self.betas = beta_schedule(self.timesteps)
        self.bar = torch.cumprod(1.0 - self.betas, 0)
        return setup

    def _loss(self, model: nn.Module, batch: Any, ctx: ProgramContext) -> torch.Tensor:
        (x,) = batch
        x = x.to(ctx.device)
        n = len(x)
        t = torch.randint(0, self.timesteps, (n,), generator=self.noise).to(ctx.device)
        eps = torch.randn(x.shape, generator=self.noise).to(ctx.device)
        bar = self.bar.to(ctx.device)[t].reshape(n, *([1] * (x.dim() - 1)))
        xt = torch.sqrt(bar) * x + torch.sqrt(1 - bar) * eps
        pred = self._call(model, xt, t if self.int_t else t.float())
        loss: torch.Tensor = ((pred - eps) ** 2).mean()
        return loss

    def save(
        self, out_dir: Path, model: nn.Module, weights: dict[str, torch.Tensor], ctx: ProgramContext
    ) -> dict[str, Any]:
        self._files(out_dir, weights, ctx)
        (out_dir / "diffusion.json").write_text(
            json.dumps(
                {
                    "timesteps": self.timesteps,
                    "beta_start": float(self.betas[0]),
                    "beta_end": float(self.betas[-1]),
                    "x_first": self.x_first,
                    "int_t": self.int_t,
                },
                indent=2,
            )
        )
        extra = {**self._record(ctx), "timesteps": self.timesteps}
        if self._can_sample(ctx):
            extra["moment_gap"] = self._moment_gap(model, ctx)
        return extra

    def _generate(self, model: nn.Module, n: int, ctx: ProgramContext) -> torch.Tensor:
        return ddpm_sample(
            model, self.betas.to(ctx.device), self.shape, n,
            self.x_first, self.int_t, ctx.params.seed, ctx.device,
        )


def flow_time(t: torch.Tensor, time_scale: float, int_t: bool) -> torch.Tensor:
    """The time the graph sees: ``t`` in [0, 1] scaled to the range a sinusoidal timestep embedding expects (the
    diffusion step indices), rounded for an integer input."""
    scaled = t * time_scale
    return scaled.round().long() if int_t else scaled


@torch.no_grad()
def flow_sample(
    model: nn.Module,
    shape: list[int],
    n: int,
    steps: int,
    time_scale: float,
    x_first: bool = True,
    int_t: bool = False,
    seed: int = 0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Euler integration of the learned velocity from noise at t = 0 to data at t = 1, in ``steps`` equal steps."""
    device = device or next(model.parameters()).device
    x = torch.randn(n, *shape, generator=torch.Generator().manual_seed(seed)).to(device)
    model.eval()
    dt = 1.0 / steps
    for i in range(steps):
        t = flow_time(torch.full((n,), i * dt, device=device), time_scale, int_t)
        v = model(x, t) if x_first else model(t, x)
        x = x + dt * v
    return x


class FlowMatchingProgram(_TimeConditioned):
    """Conditional flow matching with straight (rectified-flow) paths: ``x_t = (1 - t) noise + t data`` with ``t``
    uniform in [0, 1]; the graph regresses the velocity ``data - noise``. Sampling integrates it with Euler steps."""

    kind = "flow_matching"

    def setup(self, ctx: ProgramContext) -> ProgramSetup:
        self.steps = int(ctx.params.options.get("steps", DEFAULT_FLOW_STEPS))
        self.time_scale = float(ctx.params.options.get("time_scale", REFERENCE_STEPS))
        if self.steps < 1 or self.time_scale <= 0:
            raise DataError("steps must be at least 1 and time_scale above 0")
        return self._setup_graph(ctx, "flow matching", "velocity")

    def _loss(self, model: nn.Module, batch: Any, ctx: ProgramContext) -> torch.Tensor:
        (x1,) = batch
        x1 = x1.to(ctx.device)
        n = len(x1)
        t = torch.rand(n, generator=self.noise).to(ctx.device)
        x0 = torch.randn(x1.shape, generator=self.noise).to(ctx.device)
        tb = t.reshape(n, *([1] * (x1.dim() - 1)))
        pred = self._call(model, (1 - tb) * x0 + tb * x1, flow_time(t, self.time_scale, self.int_t))
        loss: torch.Tensor = ((pred - (x1 - x0)) ** 2).mean()
        return loss

    def save(
        self, out_dir: Path, model: nn.Module, weights: dict[str, torch.Tensor], ctx: ProgramContext
    ) -> dict[str, Any]:
        self._files(out_dir, weights, ctx)
        settings = {"steps": self.steps, "time_scale": self.time_scale, "x_first": self.x_first, "int_t": self.int_t}
        (out_dir / "flow_matching.json").write_text(json.dumps(settings, indent=2))
        extra = {**self._record(ctx), "sampling_steps": self.steps}  # ``steps`` is the training steps of the run
        if self._can_sample(ctx):
            extra["moment_gap"] = self._moment_gap(model, ctx)
        return extra

    def _generate(self, model: nn.Module, n: int, ctx: ProgramContext) -> torch.Tensor:
        return flow_sample(
            model, self.shape, n, self.steps, self.time_scale,
            self.x_first, self.int_t, ctx.params.seed, ctx.device,
        )
