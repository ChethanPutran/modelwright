"""Programs that work on tokens of pictures, clips or sound.

- ``tokenizer``: a graph with outputs ``recon`` and ``codes`` and a Finite scalar quantizer in the middle learns to rebuild
  its input; the codes are the tokens.
- ``token_autoregressive``: a causal graph writes the tokens one after another, like a language model.
- ``token_masked``: a graph that sees every token fills in the hidden ones, many at a time (MaskGIT).

Both generators read the tokens of a trained tokenizer (option ``autoencoder``). Their graph takes ``tokens [B, T]`` and
returns ``[B, T, V + 1]`` scores for a vocabulary of ``V``; the extra token means "start" or "hidden". Further inputs are
conditions (``conditions``). With the option ``keep=<n>`` the first ``n`` tokens of a sample are given and the model
continues them: a clip from its first frames, and with an ``action`` condition a world model."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

from backend.core.engines.ml.modalities.audio.sound import WAVE_AXES
from backend.core.engines.ml.modalities.data import DataError
from backend.core.engines.ml.runtime.pictures import PICTURE_COUNT
from backend.core.engines.ml.training.programs import ProgramContext, ProgramSetup
from backend.core.engines.model_studio.conditions import psnr, read_conditions
from backend.core.engines.model_studio.gan import _load_real
from backend.core.engines.model_studio.generative import (
    CLIP_SAMPLE_COUNT,
    Sampling,
    VaeProgram,
    _analysis,
    _concrete,
    _split,
    sample_spec,
)
from backend.core.engines.model_studio.latent import QUANTIZER, TokenSpace
from backend.core.engines.model_studio.shapes import INTEGRAL
from backend.core.engines.model_studio.trainer import build_module
from backend.core.engines.model_studio.validator import GRAPH_IN

TOKENIZER_OUTPUTS = ("recon", "codes")
SPECTRA, SPECTRAL_WEIGHT, SILENT = (128, 256, 512), 40.0, 1e-3
SEQUENCE_RANK = 2  # [B, T]
MASK_STEPS = 12  # passes in which a masked generator fills in a sample
GUESS_NOISE = 1.0  # how much chance decides which guesses are kept, less with every pass


def spectral_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """How far the spectra of two batches of waveforms are apart, at three resolutions. Samples alone punish a sound that
    is only shifted a little, which an ear does not hear."""
    total = torch.zeros((), device=a.device)
    for size in SPECTRA:
        window = torch.hann_window(size, device=a.device)
        first, second = (
            torch.stft(wave, size, size // 4, window=window, return_complex=True).abs().clamp(min=SILENT)
            for wave in (a, b)
        )
        total = total + (first - second).abs().mean() + (first.log() - second.log()).abs().mean()
    return total / len(SPECTRA)


class TokenizerProgram(VaeProgram):
    kind = "tokenizer"
    output_names = TOKENIZER_OUTPUTS

    def _losses(self, model: nn.Module, batch: Any, ctx: ProgramContext) -> tuple[torch.Tensor, dict[str, float]]:
        (x,) = batch
        x = x.to(ctx.device)
        recon, codes = model(x)
        loss = ((recon - x) ** 2).flatten(1).sum(1).mean()
        if x.dim() == WAVE_AXES + 1:
            loss = loss + SPECTRAL_WEIGHT * spectral_loss(recon[:, 0], x[:, 0])
        return loss, {"recon": float(loss.detach()), "tokens_used": float(codes.unique().numel())}

    def save(
        self, out_dir: Path, model: nn.Module, weights: dict[str, torch.Tensor], ctx: ProgramContext
    ) -> dict[str, Any]:
        quantizers = [m for m in model.modules() if type(m).__name__ == QUANTIZER]
        if len(quantizers) != 1:
            raise DataError("A tokenizer graph needs exactly one Finite scalar quantizer node")
        result = super().save(out_dir, model, weights, ctx)
        del result["beta"]
        vocabulary: Any = quantizers[0].vocabulary  # a buffer of the quantizer module
        return {**result, "vocabulary": int(vocabulary)}


class _TokenGenerator(Sampling):
    """Data, conditions and scores of both generators."""

    latent: TokenSpace
    order: list[str]
    keep: int
    eval_batch = 64

    def setup(self, ctx: ProgramContext) -> ProgramSetup:
        a, o = _analysis(ctx), ctx.params.options
        d = a.definition
        assert d is not None
        if not (folder := str(o.get("autoencoder", ""))):
            raise DataError("Generating tokens needs a trained tokenizer: train one with the tokenizer program first")
        self.latent = TokenSpace(folder, ctx.device)
        self.order = [i.name for i in d.inputs]
        if "tokens" not in self.order or len(d.outputs) != 1:
            raise DataError("A token graph needs an input 'tokens' [B, T] and one output, the scores [B, T, V + 1]")
        self.x_name = "tokens"
        size = self.latent.pixel_shape
        names = [name for name in self.order if name != self.x_name]
        if names:
            x, self.conditions = read_conditions(
                a, self.x_name, "", names, ctx.params.dataset_path, o, pixel_shape=size
            )
            spec = sample_spec(size, self.conditions.sample_encoding)
        else:
            x, spec = _load_real(Path(ctx.params.dataset_path), [None, *size])
        tokens = self.latent.encode(torch.from_numpy(x))
        self._check(a, tokens.shape[1])
        self.keep = int(o.get("keep", 0))
        if not 0 <= self.keep < tokens.shape[1]:
            raise DataError(f"keep must be at least 0 and below the {tokens.shape[1]} tokens of a sample")
        self.temperature = float(o.get("temperature", 1.0))
        spec.kind = f"{self.kind}_{spec.kind.replace('gan_', '')}"
        spec.input_name, spec.output_name = self.x_name, d.outputs[0].name
        self.spec, self.analysis, self.real = spec, a, x
        module, self.source = build_module(a)
        self.noise = torch.Generator().manual_seed(ctx.params.seed + 7 + (ctx.dist.rank if ctx.dist else 0))
        train, val = _split(tokens.numpy(), ctx, *(self.conditions.tensors if self.conditions else ()))
        self.shown = val if val is not None else train
        return ProgramSetup(module.build_model(), train, val)

    def _check(self, a: Any, length: int) -> None:
        d = a.definition
        given = a.types[(GRAPH_IN, self.x_name)]
        scores = a.types[a.output_sources[d.outputs[0].name].key]
        if given.rank != SEQUENCE_RANK or given.dtype not in INTEGRAL:
            raise DataError(f"The input 'tokens' must be int64 [B, T]; it is {given.dtype} of rank {given.rank}")
        classes = _concrete(a, scores.shape)[-1]
        if classes != self.latent.vocabulary + 1:
            raise DataError(
                f"The graph scores {classes} tokens, but the tokenizer has {self.latent.vocabulary} and one more is needed "
                f"for the start; set its embedding and its last layer to {self.latent.vocabulary + 1}"
            )
        most = a.env.upper_bound(given.shape[1]) or a.env.concrete(given.shape[1])
        if most is not None and int(most) < length:
            raise DataError(f"The graph reads at most {most} tokens, but a sample has {length}")

    @property
    def extra(self) -> int:
        """The token that is no code: the start of a sequence, or a hidden place."""
        return self.latent.vocabulary

    def _scores(self, model: nn.Module, tokens: torch.Tensor, given: Sequence[torch.Tensor]) -> torch.Tensor:
        values = {self.x_name: tokens}
        if self.conditions:
            values |= {name: c.to(tokens.device) for name, c in zip(self.conditions.names, given, strict=True)}
        out: torch.Tensor = model(*(values[name] for name in self.order))
        return out

    def _guess(self, scores: torch.Tensor) -> torch.Tensor:
        """A token for every row of scores ``[..., V + 1]``, never the extra one."""
        p = (scores[..., : self.extra] / max(self.temperature, 1e-3)).softmax(-1).cpu()
        return torch.multinomial(p.flatten(0, -2), 1, generator=self.draw).reshape(p.shape[:-1]).to(scores.device)

    def _write(self, model: nn.Module, start: torch.Tensor, length: int, given: Sequence[torch.Tensor]) -> torch.Tensor:
        """``[N, length]`` tokens that begin with ``start`` ``[N, keep]``."""
        raise NotImplementedError

    @torch.no_grad()
    def _made(self, model: nn.Module, n: int, ctx: ProgramContext) -> torch.Tensor:
        rows = self.shown[:n]
        self.draw = torch.Generator().manual_seed(ctx.params.seed)
        count = len(rows[0]) if self.conditions or self.keep else n
        start = rows[0][:count, : self.keep] if self.keep else torch.zeros(count, 0, dtype=torch.int64)
        model.eval()
        return self._write(model, start.to(ctx.device), rows[0].shape[1], rows[1:])

    def _sample(self, model: nn.Module, n: int, ctx: ProgramContext) -> torch.Tensor:
        return self.latent.decode(self._made(model, n, ctx))

    def preview(self, model: nn.Module, ctx: ProgramContext) -> torch.Tensor | None:
        if self.keep and self._can_show() and self._can_sample(ctx):
            wanted = self.latent.decode(
                self.shown[: PICTURE_COUNT // 2][0]
            )  # the truth first, the model's version below
            return torch.cat([wanted, self._sample(model, len(wanted), ctx)])
        return super().preview(model, ctx)

    def _closeness(self, model: nn.Module, ctx: ProgramContext) -> dict[str, float]:
        """How close held-out samples come to the wanted ones, when their first tokens or a source are given; with a
        source also how close that already was (``source_psnr``)."""
        picture = self.conditions.picture if self.conditions else None
        if not self.keep and picture is None:
            return {}
        rows = self.shown[:CLIP_SAMPLE_COUNT]
        wanted = rows[0]
        made = self._made(model, len(wanted), ctx).cpu()
        same = float((made[:, self.keep :] == wanted[:, self.keep :]).float().mean())
        real = self.latent.decode(wanted).cpu()
        scores = {"psnr": psnr(self.latent.decode(made).cpu(), real), "tokens_right": round(same, 4)}
        if picture is not None and rows[1 + picture].shape == real.shape:
            scores["source_psnr"] = psnr(rows[1 + picture], real)
        return scores

    def save(
        self, out_dir: Path, model: nn.Module, weights: dict[str, torch.Tensor], ctx: ProgramContext
    ) -> dict[str, Any]:
        self._files(out_dir, weights, ctx)
        extra: dict[str, Any] = {
            "vocabulary": self.latent.vocabulary,
            "token_grid": self.latent.grid,
            "keep": self.keep,
        }
        if self._can_sample(ctx):
            extra |= {"moment_gap": self._moment_gap(model, ctx), **self._closeness(model, ctx)}
        return {**self._record(ctx), **extra}


class TokenAutoregressiveProgram(_TokenGenerator):
    kind = "token_autoregressive"

    def _loss(self, model: nn.Module, batch: Any, ctx: ProgramContext) -> torch.Tensor:
        tokens, *given = batch
        tokens = tokens.to(ctx.device)
        shifted = torch.cat([torch.full_like(tokens[:, :1], self.extra), tokens[:, :-1]], 1)
        scores = self._scores(model, shifted, given)[:, self.keep :]
        return nn.functional.cross_entropy(scores.flatten(0, 1), tokens[:, self.keep :].flatten())

    def _write(self, model: nn.Module, start: torch.Tensor, length: int, given: Sequence[torch.Tensor]) -> torch.Tensor:
        row = torch.cat([torch.full((len(start), 1), self.extra, device=start.device), start], 1)
        while row.shape[1] <= length:
            row = torch.cat([row, self._guess(self._scores(model, row, given)[:, -1:])], 1)
        return row[:, 1:]


class TokenMaskedProgram(_TokenGenerator):
    kind = "token_masked"

    def setup(self, ctx: ProgramContext) -> ProgramSetup:
        self.steps = max(1, int(ctx.params.options.get("steps", MASK_STEPS)))
        return super().setup(ctx)

    def _loss(self, model: nn.Module, batch: Any, ctx: ProgramContext) -> torch.Tensor:
        tokens, *given = batch
        order = torch.rand(tokens.shape, generator=self.noise)
        order[:, : self.keep] = 2.0  # never hidden
        share = torch.cos(torch.rand(len(tokens), 1, generator=self.noise) * math.pi / 2)
        count = (share * (tokens.shape[1] - self.keep)).ceil().clamp(min=1).long()
        hidden = (order.argsort(1).argsort(1) < count).to(ctx.device)
        tokens = tokens.to(ctx.device)
        scores = self._scores(model, tokens.masked_fill(hidden, self.extra), given)
        return nn.functional.cross_entropy(scores[hidden], tokens[hidden])

    def _write(self, model: nn.Module, start: torch.Tensor, length: int, given: Sequence[torch.Tensor]) -> torch.Tensor:
        row = torch.full((len(start), length), self.extra, device=start.device)
        row[:, : self.keep] = start
        free = length - self.keep
        for step in range(1, self.steps + 1):
            hidden = row == self.extra
            scores = self._scores(model, row, given)
            guess = self._guess(scores)
            sure = scores[..., : self.extra].log_softmax(-1).gather(-1, guess[..., None])[..., 0]
            chance = -torch.log(-torch.log(torch.rand(sure.shape, generator=self.draw).clamp(1e-9, 1 - 1e-7)))
            sure = sure + GUESS_NOISE * (1 - step / self.steps) * chance.to(sure.device)
            row = torch.where(hidden, guess, row)
            left = int(free * math.cos(math.pi / 2 * step / self.steps)) if step < self.steps else 0
            if left:  # the least certain guesses are hidden again
                again = sure.masked_fill(~hidden, math.inf).topk(left, largest=False).indices
                row = row.scatter(1, again, self.extra)
        return row


__all__ = ["TokenAutoregressiveProgram", "TokenMaskedProgram", "TokenizerProgram"]
