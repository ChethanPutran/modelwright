"""VAE and diffusion training programs for Model Studio graphs (loop programs of ml/training/programs.py).

**VAE**: one graph with one input ``x`` and three outputs named ``recon``, ``mu`` and ``logvar`` (``pack.vae.Reparameterize``
between encoder and decoder). Loss: squared error summed over features plus ``beta`` times the Gaussian KL (the
``pack.vae.GaussianKL`` formula), averaged over the batch.

**Diffusion (DDPM)**: one graph with two inputs, the noisy sample (any rank) and the timestep ``t`` (rank 1, e.g. into
``pack.diffusion.TimestepEmbedding``), and one output shaped like the sample: the predicted noise. Linear beta schedule
scaled to ``timesteps``; ``ddpm_sample`` is the ancestral sampler.

Data is a table (numeric columns, standardised) or an image folder (pixels in [-1, 1]), as for the GAN.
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

from backend.core.engines.ml.modalities.data import DataError
from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.ml.training.programs import ProgramContext, ProgramSetup
from backend.core.engines.model_studio.gan import GanSpec, _load_real
from backend.core.engines.model_studio.mgir import ModelPackage, content_hash
from backend.core.engines.model_studio.trainer import build_module
from backend.core.engines.model_studio.validator import GRAPH_IN, Analysis, analyze

VAE_OUTPUTS = ("recon", "mu", "logvar")
DIFFUSION_INPUTS = 2
SAMPLE_COUNT = 256
BETA_START, BETA_END, REFERENCE_STEPS = 1e-4, 0.02, 1000  # the DDPM paper's schedule, rescaled to ``timesteps``
DEFAULT_TIMESTEPS = 100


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
    rng = np.random.RandomState(ctx.params.seed)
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
        kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(-1)).mean()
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


class DiffusionProgram(_Generative):
    kind = "diffusion"

    def setup(self, ctx: ProgramContext) -> ProgramSetup:
        a = _analysis(ctx)
        d = a.definition
        assert d is not None
        if len(d.inputs) != DIFFUSION_INPUTS or len(d.outputs) != 1:
            raise DataError(
                "A diffusion graph needs two inputs (the noisy sample and the timestep t [B]) and one output (the noise)"
            )
        types = [a.types[(GRAPH_IN, i.name)] for i in d.inputs]
        t_index = next((i for i, t in enumerate(types) if t.rank == 1), None)
        if t_index is None:
            raise DataError("One diffusion input must be the timestep t of shape [B]")
        self.x_first = t_index == 1
        x_index = 1 - t_index
        sample = _concrete(a, types[x_index].shape)
        out = _concrete(a, a.types[a.output_sources[d.outputs[0].name].key].shape)
        if out != sample:
            raise DataError(f"The graph predicts {out} but the sample is {sample}; the noise must match the sample")
        self.int_t = types[t_index].dtype.startswith(("int", "uint"))
        self.timesteps = int(ctx.params.options.get("timesteps", DEFAULT_TIMESTEPS))
        if self.timesteps < 2:  # noqa: PLR2004
            raise DataError("timesteps must be at least 2")
        x, spec = _load_real(Path(ctx.params.dataset_path), sample)
        spec.kind = spec.kind.replace("gan_", "diffusion_")
        spec.input_name, spec.output_name = d.inputs[x_index].name, d.outputs[0].name
        self.spec, self.analysis, self.real = spec, a, x
        module, self.source = build_module(a)
        self.betas = beta_schedule(self.timesteps)
        self.bar = torch.cumprod(1.0 - self.betas, 0)
        self.noise = torch.Generator().manual_seed(ctx.params.seed + 7 + (ctx.dist.rank if ctx.dist else 0))
        train, val = _split(x, ctx)
        return ProgramSetup(module.build_model(), train, val)

    def _loss(self, model: nn.Module, batch: Any, ctx: ProgramContext) -> torch.Tensor:
        (x,) = batch
        x = x.to(ctx.device)
        n = len(x)
        t = torch.randint(0, self.timesteps, (n,), generator=self.noise).to(ctx.device)
        eps = torch.randn(x.shape, generator=self.noise).to(ctx.device)
        bar = self.bar.to(ctx.device)[t].reshape(n, *([1] * (x.dim() - 1)))
        xt = torch.sqrt(bar) * x + torch.sqrt(1 - bar) * eps
        tt = t if self.int_t else t.float()
        pred = model(xt, tt) if self.x_first else model(tt, xt)
        loss: torch.Tensor = ((pred - eps) ** 2).mean()
        return loss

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
        extra: dict[str, Any] = {
            "model_format": graph_runtime.FORMAT,
            "graph_revision": content_hash(ModelPackage.model_validate(ctx.params.package)),
            "data_kind": self.spec.kind,
            "timesteps": self.timesteps,
            "dataset_rows": len(self.real),
        }
        if (
            ctx.dist is None or ctx.dist.strategy != "fsdp"
        ):  # a sharded forward is collective, rank 0 cannot run it alone
            samples = (
                ddpm_sample(
                    model,
                    self.betas.to(ctx.device),
                    list(self.spec.sample_shape),
                    min(len(self.real), SAMPLE_COUNT),
                    self.x_first,
                    self.int_t,
                    ctx.params.seed,
                    ctx.device,
                )
                .cpu()
                .numpy()
                .reshape(-1, int(np.prod(self.spec.sample_shape)))
            )
            real = self.real.reshape(len(self.real), -1)
            gap = float(np.abs(samples.mean(0) - real.mean(0)).mean() + np.abs(samples.std(0) - real.std(0)).mean())
            extra["moment_gap"] = round(gap if math.isfinite(gap) else float("nan"), 6)
        return extra
