"""What training a graph costs: an estimate of its floating-point operations, and the time of a training step measured
on this machine. Both run code generated from the core components; a graph with custom components has neither (its code
is not run to answer a question), nor has a scikit-learn graph (it takes no steps).

- **Operations:** PyTorch's flop counter over one forward pass on the ``meta`` device (matrix products, convolutions and
  attention, which dominate; no memory is used), times ``TRAINING_FACTOR`` for the forward and backward pass.
- **Step time:** a few optimizer steps on zeros, on the device a run would use. Large models are not timed.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from backend.core.engines.model_studio import estimators
from backend.core.engines.model_studio.custom_lowering import custom_ops
from backend.core.engines.model_studio.dryrun import generated_module, graph_inputs
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.validator import Analysis, analyze

logger = logging.getLogger(__name__)

TRAINING_FACTOR = 3  # the backward pass costs about twice the forward pass
TIMED_STEPS = 5
WARMUP_STEPS = 2
MAX_TIMED_STEP_FLOPS = 2 * 10**11  # a step above this could hold the server for many seconds
# What a forward or backward pass can raise for a kernel that is missing, a shape the example batch does not fit, or a
# device that is out of memory: the answer is then "not known".
_RUN_ERRORS = (RuntimeError, NotImplementedError, ValueError, TypeError, IndexError)


def _runs_steps(a: Analysis) -> bool:
    return not custom_ops(a.package) and not any(c.category == estimators.CATEGORY for c in a.components.values())


def training_flops(a: Analysis, samples: int) -> int | None:
    """Operations of training on ``samples`` samples (every epoch counted); None when they cannot be counted."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    batch = a.env.examples.get(a.env.symbols["B"]) if "B" in a.env.symbols else None
    if not batch or not _runs_steps(a):
        return None
    try:
        with torch.device("meta"), torch.no_grad(), FlopCounterMode(display=False) as counter:
            generated_module(a).build_model().eval()(*graph_inputs(a))
    except _RUN_ERRORS as exc:
        logger.debug("Could not count the operations of a graph: %s", exc)
        return None
    total = counter.get_total_flops()
    return round(total / batch * samples * TRAINING_FACTOR) or None


def _device() -> Any:
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def device_name() -> str:
    """The device step times are measured on."""
    import torch

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"


def step_seconds(package: ModelPackage, batch_size: int, run_flops: int | None, steps: int) -> float | None:
    """Seconds of one training step at ``batch_size``; None when the graph cannot be timed here."""
    import torch

    if run_flops is not None and run_flops / steps > MAX_TIMED_STEP_FLOPS:
        return None
    if custom_ops(package) or "B" not in package.symbols:
        return None
    sized = package.model_copy(deep=True)
    sized.symbols["B"].example = batch_size
    a = analyze(sized)
    if not _runs_steps(a):
        return None
    device = _device()
    try:
        with torch.random.fork_rng():
            model = generated_module(a).build_model().to(device)
            inputs = [x.to(device) for x in graph_inputs(a)]
            optimizer = torch.optim.AdamW(model.parameters())
            started = 0.0
            for step in range(WARMUP_STEPS + TIMED_STEPS):
                if step == WARMUP_STEPS:
                    started = _now(device)
                out = model(*inputs)
                outputs = out if isinstance(out, tuple) else (out,)
                loss = torch.stack([o.float().mean() for o in outputs if o.is_floating_point()]).sum()
                optimizer.zero_grad()
                torch.autograd.backward(loss)
                optimizer.step()
            return (_now(device) - started) / TIMED_STEPS
    except _RUN_ERRORS as exc:
        logger.info("Could not time a training step: %s", exc)
        return None


def _now(device: Any) -> float:
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()
