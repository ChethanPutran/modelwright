"""Dry-run (d09 §13): build the generated module and run one forward pass to confirm the static shapes.

The code that runs is produced by ``codegen`` from the core component templates only (node ids are restricted
identifiers and parameters are type-checked literals), never user-written source, so it runs in the API process.
A graph with registered custom components (ISS-0123) contains user code: ``dry_run_isolated`` runs it through the
custom component test runner at the ``CUSTOM_CODE_ISOLATION`` tier (a limited child process or a hardened container,
d17 §4) instead, after the caller has checked ``custom_lowering.check_graph_execution``.

The pass runs on the ``meta`` device first (no memory, no compute). Some kernels have no meta implementation; for
those it falls back to a CPU run when every activation is small enough (``max_dry_run_elements``).
"""

from __future__ import annotations

import logging
import time
import types
from typing import Any

from backend.core.engines.model_studio.codegen import generate
from backend.core.engines.model_studio.config import MODEL_STUDIO, ModelStudioConfig
from backend.core.engines.model_studio.custom_components import MB, run_request
from backend.core.engines.model_studio.custom_sandbox import CustomTestRequest
from backend.core.engines.model_studio.validator import GRAPH_IN, Analysis

logger = logging.getLogger(__name__)

# Errors a forward pass of a generated module can raise for a graph the static checks missed.
_FORWARD_ERRORS = (RuntimeError, NotImplementedError, ValueError, TypeError, IndexError)

_TORCH_DTYPES = {
    "float32": "float32",
    "float16": "float16",
    "bfloat16": "bfloat16",
    "float64": "float64",
    "int64": "int64",
    "int32": "int32",
    "int8": "int8",
    "uint8": "uint8",
    "bool": "bool",
}


def dry_run(a: Analysis, config: ModelStudioConfig = MODEL_STUDIO) -> dict[str, Any]:
    """Return ``{"ok", "device", "outputs": {name: shape}, "mismatches": [...], "error", "seconds"}``."""
    import torch

    from backend.core.engines.model_studio import estimators  # lazy: estimators imports codegen

    if any(c.category == estimators.CATEGORY for c in a.components.values()):
        return estimators.dry_run(a)  # fits a scikit-learn pipeline on random rows; no tensors
    started = time.perf_counter()
    module = generated_module(a)
    _, missing = _input_shapes(a)
    if missing:
        return {"ok": False, "error": missing, "seconds": 0.0}

    def run(device: str) -> Any:
        with torch.device(device), torch.no_grad():
            model = module.build_model().eval()
            return model(*graph_inputs(a))

    device = "meta"
    try:
        result = run("meta")
    except (NotImplementedError, RuntimeError) as meta_exc:
        largest = max((a.env.numel(t) or 0) for t in a.types.values()) if a.types else 0
        if largest > config.max_dry_run_elements:
            return {
                "ok": False,
                "device": "meta",
                "error": f"Meta run failed ({meta_exc}); the CPU fallback was "
                f"skipped because an activation has {largest:,} elements",
                "seconds": time.perf_counter() - started,
            }
        logger.debug("Meta dry-run failed (%s); retrying on CPU", meta_exc)
        device = "cpu"
        try:
            result = run("cpu")
        except _FORWARD_ERRORS as exc:
            return {
                "ok": False,
                "device": device,
                "error": f"{type(exc).__name__}: {exc}",
                "seconds": time.perf_counter() - started,
            }
    except (ValueError, TypeError, IndexError) as exc:
        return {
            "ok": False,
            "device": device,
            "error": f"{type(exc).__name__}: {exc}",
            "seconds": time.perf_counter() - started,
        }

    results = result if isinstance(result, tuple) else (result,)
    names = [p.name for p in a.definition.outputs] if a.definition else []
    outputs = {name: list(tensor.shape) for name, tensor in zip(names, results, strict=False)}
    return _compare(a, outputs, device, started)


def generated_module(a: Analysis) -> types.ModuleType:
    """The graph's generated module, executed (core component code only, see the module docstring)."""
    module = types.ModuleType("mgir_generated")
    exec(compile(generate(a)["files"]["model.py"], "<mgir:model.py>", "exec"), module.__dict__)
    return module


def graph_inputs(a: Analysis) -> list[Any]:
    """Zeros for every graph input at the symbols' example values, on the current default device; ``ValueError`` for a
    symbol without an example."""
    import torch

    shapes, missing = _input_shapes(a)
    if missing:
        raise ValueError(missing)
    inputs = a.definition.inputs if a.definition else []
    return [
        torch.zeros(shapes[p.name], dtype=getattr(torch, _TORCH_DTYPES[a.types[(GRAPH_IN, p.name)].dtype]))
        for p in inputs
    ]


def _input_shapes(a: Analysis) -> tuple[dict[str, list[int]], str | None]:
    """Concrete graph input shapes from the symbols' example values, or the reason there are none."""
    shapes: dict[str, list[int]] = {}
    for (node, port), t in a.types.items():
        if node != GRAPH_IN:
            continue
        dims = [a.env.concrete(d) for d in t.shape]
        if any(d is None for d in dims):
            return {}, f"Input '{port}' has a dimension without an example value; set an example for its symbol"
        shapes[port] = [int(d) for d in dims if d is not None]
    return shapes, None


def _compare(a: Analysis, outputs: dict[str, list[int]], device: str, started: float) -> dict[str, Any]:
    """The dry-run result: the outputs it saw against the static shapes."""
    mismatches = []
    for name, actual in outputs.items():
        src = a.output_sources.get(name)
        static = a.types.get(src.key) if src else None
        expected = [a.env.concrete(d) for d in static.shape] if static else None
        if expected is not None and expected != actual:
            mismatches.append({"output": name, "static": expected, "actual": actual})
    return {
        "ok": not mismatches,
        "device": device,
        "outputs": outputs,
        "mismatches": mismatches,
        "seconds": round(time.perf_counter() - started, 3),
    }


def dry_run_isolated(a: Analysis, isolation: str, config: ModelStudioConfig = MODEL_STUDIO) -> dict[str, Any]:
    """The dry-run of a graph with custom code: one CPU forward pass in the custom component runner at ``isolation``
    (``process`` or ``container``), under the test's time, CPU and memory limits. Same result as ``dry_run``."""
    started = time.perf_counter()
    code = generate(a)
    shapes, missing = _input_shapes(a)
    if missing:
        return {"ok": False, "error": missing, "seconds": 0.0}
    inputs = a.definition.inputs if a.definition else []
    outputs = [p.name for p in a.definition.outputs] if a.definition else []
    dtypes = {p.name: a.types[(GRAPH_IN, p.name)].dtype for p in inputs}
    request = CustomTestRequest(
        source=code["files"]["model.py"],
        class_name=code["class_name"],
        params={},
        input_shapes={p.name: shapes[p.name] for p in inputs},
        output_ports=outputs,
        input_dtypes={name: _TORCH_DTYPES[d] for name, d in dtypes.items() if d != "float32"},
        cpu_seconds=config.custom_test_cpu_seconds,
        memory_bytes=config.custom_test_memory_mb * MB,
    )
    reply = run_request(request, isolation, config)
    if not reply.get("ok"):
        return {
            "ok": False,
            "device": f"cpu ({isolation})",
            "error": reply.get("error") or "the forward pass failed",
            "seconds": round(time.perf_counter() - started, 3),
        }
    return _compare(a, reply.get("output_shapes") or {}, f"cpu ({isolation})", started)
