"""Child process that runs one forward pass of a custom component (``python -I custom_runner.py``, ISS-0122).

It is started by ``custom_components.run_test`` with an empty environment in a temporary folder (tier T0), or as
``python -I -c <this file>`` in a hardened container (tier T1, ``custom_sandbox.py``). It reads one JSON request from
stdin (T0) or from the ``MW_CUSTOM_TEST_REQUEST`` environment variable (T1, where nothing is mounted), lowers its own resource limits before it touches the user's code, builds the module, runs it on random
inputs and writes one JSON line to stdout. It imports nothing from the platform, so the user's code sees no settings,
secrets or stores. This is process isolation with limits, not a sandbox at T0: see d17 §4 and ISS-0122.

Request: ``{source, class_name, params, input_shapes: {port: shape}, output_ports, input_dtypes?, cpu_seconds,
memory_bytes}``; a port named in ``input_dtypes`` gets zeros of that dtype instead of random float32 values (the
dry-run of a whole graph with custom components, ISS-0123).
Reply: ``{ok, output_shapes, parameters, error}``.
"""

from __future__ import annotations

import json
import logging
import os
import resource
import sys
import traceback
from typing import Any

logger = logging.getLogger(__name__)

SEED = 0
USER_FILE = "<custom component>"
REQUEST_ENV = "MW_CUSTOM_TEST_REQUEST"  # custom_sandbox.REQUEST_ENV


def _limit(cpu_seconds: int, memory_bytes: int) -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _shapes(result: Any, ports: list[str]) -> dict[str, list[int]]:
    import torch

    values: list[Any]
    if isinstance(result, torch.Tensor):
        values = [result]
    elif isinstance(result, dict):
        values = [result.get(port) for port in ports]
    elif isinstance(result, tuple | list):
        values = list(result)
    else:
        raise TypeError(f"forward returned {type(result).__name__}; return a tensor, a tuple of tensors or a dict")
    if len(values) != len(ports):
        raise ValueError(f"forward returned {len(values)} output(s); the component declares {len(ports)}")
    shapes = {}
    for port, value in zip(ports, values, strict=True):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"output '{port}' is {type(value).__name__}, not a tensor")
        shapes[port] = list(value.shape)
    return shapes


def _error_text(exc: BaseException) -> str:
    """The exception with the line of the user's code it came from, when it came from there."""
    lines = [f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename == USER_FILE]
    where = f" (line {lines[-1]})" if lines else ""
    return f"{type(exc).__name__}: {exc}{where}"


def main() -> None:
    request = json.loads(os.environ.pop(REQUEST_ENV, "") or sys.stdin.read())
    # The reply goes to the original stdout; whatever the user's code prints goes to stderr instead.
    reply_stream = os.fdopen(os.dup(sys.stdout.fileno()), "w")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    _limit(int(request["cpu_seconds"]), int(request["memory_bytes"]))
    try:
        import torch

        torch.manual_seed(SEED)
        namespace: dict[str, Any] = {"__name__": "custom_component"}
        exec(compile(request["source"], USER_FILE, "exec"), namespace)
        module = namespace[request["class_name"]](**request["params"]).eval()
        dtypes = request.get("input_dtypes") or {}
        inputs = [
            torch.zeros(shape, dtype=getattr(torch, dtypes[port])) if port in dtypes else torch.randn(shape)
            for port, shape in request["input_shapes"].items()
        ]
        with torch.no_grad():
            result = module(*inputs)
        reply = {
            "ok": True,
            "output_shapes": _shapes(result, request["output_ports"]),
            "parameters": sum(p.numel() for p in module.parameters()),
            "error": None,
        }
    except Exception as exc:  # the boundary of the user's code: every failure (MemoryError too) is the test's result
        logger.exception("The custom component failed")  # to stderr, which the server keeps out of the reply
        reply = {"ok": False, "output_shapes": {}, "parameters": 0, "error": _error_text(exc)}
    reply_stream.write(json.dumps(reply) + "\n")
    reply_stream.flush()


if __name__ == "__main__":
    main()
