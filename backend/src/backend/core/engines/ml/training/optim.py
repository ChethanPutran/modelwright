"""Optimizer building blocks shared by the graph, GAN, program and language-model trainers.

Torch built-ins, and `muon` which pairs two of them: parameter groups (no weight decay on biases and norms, per-group learning rates), the optimizer
registry, EMA of weights, mixed precision with a CPU-safe fallback, and the determinism switch.
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Iterator
from typing import Any

import torch
from torch import nn

from backend.core.engines.ml.training.muon import MuonAdamW, matrices
from backend.core.engines.ml.training.options import OPTIMIZER_NAMES

logger = logging.getLogger(__name__)

SGD_MOMENTUM = 0.9
EMA_WARMUP_OFFSET = 10  # decay is min(ema_decay, (1 + n) / (10 + n)): early averages follow the weights closely
CUBLAS_WORKSPACE = ":4096:8"  # required by deterministic cuBLAS


class OptimizerError(ValueError):
    """A bad optimizer name or learning-rate multiplier spec."""


def parse_lr_multipliers(spec: str) -> list[tuple[str, float]]:
    """``'encoder=0.1,head=2'`` -> ``[('encoder', 0.1), ('head', 2.0)]`` (first matching pattern wins)."""
    pairs: list[tuple[str, float]] = []
    for part in (p.strip() for p in spec.split(",")):
        if not part:
            continue
        pattern, sep, factor = part.partition("=")
        try:
            value = float(factor)
        except ValueError:
            value = -1.0
        if not sep or not pattern.strip() or value <= 0:
            raise OptimizerError(f"Bad learning-rate multiplier {part!r}; write pattern=factor with a factor above 0")
        pairs.append((pattern.strip(), value))
    return pairs


def _is_no_decay(name: str, param: torch.Tensor) -> bool:
    lowered = name.lower()
    return param.ndim <= 1 or lowered.endswith(".bias") or "norm" in lowered


def build_param_groups(
    model: nn.Module,
    learning_rate: float,
    weight_decay: float,
    no_decay_bias_norm: bool = False,
    lr_multipliers: str = "",
) -> list[dict[str, Any]]:
    """Parameter groups for the optimizer; one group when no option needs more."""
    rules = parse_lr_multipliers(lr_multipliers)
    buckets: dict[tuple[float, bool], list[torch.Tensor]] = {}
    unmatched = {pattern for pattern, _ in rules}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        factor = 1.0
        for pattern, value in rules:
            if pattern in name:
                factor = value
                unmatched.discard(pattern)
                break
        decay = not (no_decay_bias_norm and _is_no_decay(name, param))
        buckets.setdefault((factor, decay), []).append(param)
    if unmatched:
        raise OptimizerError(
            f"Learning-rate multiplier pattern(s) {', '.join(sorted(unmatched))} match no parameter of the model"
        )
    return [
        {"params": params, "lr": learning_rate * factor, "weight_decay": weight_decay if decay else 0.0}
        for (factor, decay), params in sorted(buckets.items())
    ]


def build_optimizer(
    name: str,
    model: nn.Module,
    learning_rate: float,
    weight_decay: float,
    no_decay_bias_norm: bool = False,
    lr_multipliers: str = "",
) -> torch.optim.Optimizer:
    """The named torch optimizer over ``model``'s parameter groups."""
    if name not in OPTIMIZER_NAMES or name == "adafactor":
        raise OptimizerError(
            f"Optimizer {name!r} is not supported here; use one of {', '.join(n for n in OPTIMIZER_NAMES if n != 'adafactor')}"
        )
    groups = build_param_groups(model, learning_rate, weight_decay, no_decay_bias_norm, lr_multipliers)
    if name == "sgd":
        return torch.optim.SGD(groups, lr=learning_rate, momentum=SGD_MOMENTUM)
    if name == "muon":
        return MuonAdamW(groups, matrices(model), learning_rate)
    classes = {
        "adamw": torch.optim.AdamW,
        "adam": torch.optim.Adam,
        "rmsprop": torch.optim.RMSprop,
        "adagrad": torch.optim.Adagrad,
        "adamax": torch.optim.Adamax,
        "nadam": torch.optim.NAdam,
        "radam": torch.optim.RAdam,
    }
    optimizer: torch.optim.Optimizer = classes[name](groups, lr=learning_rate)
    return optimizer


class EMA:
    """Exponential moving average of a module's parameters (buffers are copied)."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.updates = 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (EMA_WARMUP_OFFSET + self.updates))
        with torch.no_grad():
            for key, value in model.state_dict().items():
                if self.shadow[key].device != value.device:  # the trainer moved the model after the average was made
                    self.shadow[key] = self.shadow[key].to(value.device)
                if value.dtype.is_floating_point:
                    self.shadow[key].mul_(d).add_(value.detach(), alpha=1 - d)
                else:
                    self.shadow[key].copy_(value)

    @contextlib.contextmanager
    def applied(self, model: nn.Module) -> Iterator[None]:
        """Run the block with the averaged weights in ``model``; the training weights come back afterwards."""
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)
        try:
            yield
        finally:
            model.load_state_dict(backup)

    def state_dict(self) -> dict[str, Any]:
        return {"decay": self.decay, "updates": self.updates, "shadow": self.shadow}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.updates = int(state["updates"])
        self.shadow = {k: v.clone() for k, v in state["shadow"].items()}


def make_ema(model: nn.Module, decay: float) -> EMA | None:
    return EMA(model, decay) if decay > 0 else None


class Amp:
    """Mixed precision for a manual training loop: autocast plus a GradScaler for fp16.

    fp16 needs a GPU and bf16 needs hardware support; otherwise it falls back to fp32 and says so in ``note``.
    """

    def __init__(self, mode: str, device: torch.device) -> None:
        self.note: str | None = None
        self.mode = "no"
        self.device_type = device.type
        if mode == "fp16":
            if device.type == "cuda":
                self.mode = "fp16"
            else:
                self.note = "fp16 needs a GPU; trained in fp32"
        elif mode == "bf16":
            if device.type == "cuda" and not torch.cuda.is_bf16_supported():
                self.note = "this GPU does not support bf16; trained in fp32"
            else:
                self.mode = "bf16"
        self.scaler: Any = torch.amp.GradScaler(device.type, enabled=self.mode == "fp16")

    def autocast(self) -> Any:
        if self.mode == "no":
            return contextlib.nullcontext()
        dtype = torch.float16 if self.mode == "fp16" else torch.bfloat16
        return torch.autocast(device_type=self.device_type, dtype=dtype)

    def backward(self, loss: torch.Tensor) -> None:
        self.scaler.scale(loss).backward()

    def unscale(self, optimizer: torch.optim.Optimizer) -> None:
        self.scaler.unscale_(optimizer)

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        self.scaler.step(optimizer)
        self.scaler.update()


@contextlib.contextmanager
def determinism(enabled: bool) -> Iterator[dict[str, Any]]:
    """Switch deterministic algorithms and cuDNN flags on for the block and restore them afterwards.

    Yields what was set, for the run record. Operations without a deterministic kernel warn instead of failing."""
    state: dict[str, Any] = {"deterministic": enabled}
    if not enabled:
        yield state
        return
    previous = (
        torch.are_deterministic_algorithms_enabled(),
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
        os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    )
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE)
    state.update(algorithms="warn_only", cudnn_deterministic=True, cudnn_benchmark=False)
    try:
        yield state
    finally:
        torch.use_deterministic_algorithms(previous[0])
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = previous[1], previous[2]
        if previous[3] is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
