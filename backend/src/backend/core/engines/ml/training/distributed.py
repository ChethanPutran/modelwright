"""Multi-process training (DDP, FSDP) driven through ``RunHooks``.

``launch`` runs on the process that owns the run (the API worker thread): it spawns one worker per local rank, relays
the main rank's progress to ``hooks.report`` and the run's pause/stop signal to every rank. Inside a worker the trainer
sees a normal ``RunHooks`` whose ``control`` is agreed by all ranks (a MAX all-reduce), so every rank pauses and stops
at the same step and no collective is left half-entered. Only rank 0 reports and writes files.

Multi-node: start the same step on every machine with its own ``node_rank`` and the shared ``master_addr`` and
``master_port``; the output folder must be on storage all nodes can reach. Single node picks a free rendezvous port.
"""

from __future__ import annotations

import logging
import multiprocessing
import queue
import socket
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, cast

import torch
import torch.distributed as dist
from torch import nn

from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.training.options import DistributedConfig

logger = logging.getLogger(__name__)

SIGNAL_CODES = {None: 0, "running": 0, "paused": 1, "stopped": 2}
SIGNAL_NAMES = {0: None, 1: "paused", 2: "stopped"}
RENDEZVOUS_TIMEOUT_SECONDS = 600
POLL_SECONDS = 0.1
JOIN_SECONDS = 30
DRAIN_SECONDS = 2.0


class DistributedTrainingError(RuntimeError):
    """A worker process failed; the message carries its traceback."""


@dataclass(frozen=True)
class DistContext:
    rank: int
    local_rank: int
    world_size: int
    strategy: str
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


_CONTEXT: DistContext | None = None


def current() -> DistContext | None:
    """The context of the worker process this code runs in; None outside a distributed run."""
    return _CONTEXT


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _backend_name(cfg: DistributedConfig) -> str:
    if cfg.distributed_backend != "auto":
        return cfg.distributed_backend
    return "nccl" if torch.cuda.is_available() else "gloo"


def _worker_main(
    local_rank: int,
    cfg: DistributedConfig,
    port: int,
    target: Callable[..., dict[str, Any]],
    params: Any,
    messages: Any,
    signal: Any,
) -> None:
    global _CONTEXT
    rank = cfg.node_rank * cfg.num_processes + local_rank
    use_cuda = torch.cuda.is_available() and _backend_name(cfg) == "nccl"
    if use_cuda:
        torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank) if use_cuda else torch.device("cpu")
    try:
        addr = cfg.master_addr if cfg.num_nodes > 1 else "127.0.0.1"
        dist.init_process_group(
            _backend_name(cfg),
            init_method=f"tcp://{addr}:{port}",
            rank=rank,
            world_size=cfg.world_size,
            timeout=timedelta(seconds=RENDEZVOUS_TIMEOUT_SECONDS),
        )
        _CONTEXT = DistContext(rank, local_rank, cfg.world_size, cfg.distributed_strategy, device)
        is_main = rank == 0

        def report(progress: float | None, message: str, metrics: dict[str, Any]) -> None:
            if is_main:
                messages.put(("report", progress, message, metrics))

        def control() -> str | None:
            code = torch.tensor([signal.value], dtype=torch.int32, device=device)
            dist.all_reduce(code, op=dist.ReduceOp.MAX)
            return SIGNAL_NAMES[int(code.item())]

        def checkpoint_saved() -> None:
            if is_main:
                messages.put(("checkpoint",))

        result = target(params, RunHooks(report=report, control=control, checkpoint_saved=checkpoint_saved))
        if is_main:
            messages.put(("result", result))
    except BaseException:  # noqa: BLE001 (a process boundary: tell the launcher whatever happened)
        messages.put(("error", rank, traceback.format_exc()))
    finally:
        _CONTEXT = None
        if dist.is_initialized():
            dist.destroy_process_group()


def launch(
    target: Callable[..., dict[str, Any]], params: Any, cfg: DistributedConfig, hooks: RunHooks
) -> dict[str, Any]:
    """Run ``target(params, hooks)`` in ``cfg.num_processes`` processes of this node and return rank 0's result.

    ``target`` must be a module-level function (pickled by reference) that calls ``current()`` for its rank.
    """
    mp = multiprocessing.get_context("spawn")
    messages = mp.Queue()
    signal = mp.Value("i", 0)
    port = cfg.master_port if cfg.num_nodes > 1 else _free_port()
    processes = [
        mp.Process(target=_worker_main, args=(i, cfg, port, target, params, messages, signal), daemon=True)
        for i in range(cfg.num_processes)
    ]
    for p in processes:
        p.start()
    state: dict[str, Any] = {"result": None, "failure": ""}

    def handle(message: tuple[Any, ...]) -> None:
        kind, *rest = message
        if kind == "report":
            hooks.report(*rest)
        elif kind == "checkpoint":
            hooks.checkpoint_saved()
        elif kind == "result":
            state["result"] = rest[0]
        elif kind == "error" and not state["failure"]:
            state["failure"] = f"rank {rest[0]} failed:\n{rest[1]}"

    try:
        while not state["failure"] and any(p.is_alive() for p in processes):
            signal.value = SIGNAL_CODES.get(hooks.control(), 0)
            try:
                handle(messages.get(timeout=POLL_SECONDS))
            except queue.Empty:
                continue
        while True:  # what the ranks sent just before exiting
            try:
                handle(messages.get(timeout=DRAIN_SECONDS if not state["failure"] else 0.1))
            except queue.Empty:
                break
    finally:
        for p in processes:
            p.join(timeout=JOIN_SECONDS if not state["failure"] else 0.1)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
    if state["failure"]:
        raise DistributedTrainingError(state["failure"])
    if state["result"] is None:
        if cfg.node_rank != 0:
            return {"reported_by_node_0": True}
        raise DistributedTrainingError("The training processes ended without a result")
    return dict(state["result"])


def wrap_model(model: nn.Module, ctx: DistContext) -> nn.Module:
    """The module to run the forward pass through: DDP wrapper, FSDP2-sharded model (in place), or the model itself."""
    if ctx.strategy == "ddp":
        from torch.nn.parallel import DistributedDataParallel

        return DistributedDataParallel(model, device_ids=[ctx.local_rank] if ctx.device.type == "cuda" else None)
    if ctx.strategy == "fsdp":
        from torch.distributed.fsdp import fully_shard

        fully_shard(model)
    return model


def full_state_dict(model: nn.Module, ctx: DistContext | None) -> dict[str, torch.Tensor]:
    """A full, CPU copy of the weights. Under FSDP this gathers shards, so every rank must call it."""
    if ctx is not None and ctx.strategy == "fsdp":
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

        state = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        return {k: cast("torch.Tensor", v).detach().cpu().clone() for k, v in state.items()}
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def load_full_state_dict(model: nn.Module, state: dict[str, torch.Tensor], ctx: DistContext | None) -> None:
    if ctx is not None and ctx.strategy == "fsdp":
        from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict

        set_model_state_dict(model, cast("Any", state), options=StateDictOptions(full_state_dict=True))
        return
    model.load_state_dict(state)


def distributed_sampler(dataset: Any, ctx: DistContext, seed: int, shuffle: bool = True) -> Any:
    """Shards ``dataset`` across ranks (padded so every rank sees the same number of batches)."""
    return torch.utils.data.distributed.DistributedSampler(
        dataset, num_replicas=ctx.world_size, rank=ctx.rank, shuffle=shuffle, seed=seed
    )


def summary(cfg: DistributedConfig) -> dict[str, Any]:
    """What the run record keeps about the distribution."""
    return {
        "strategy": cfg.distributed_strategy,
        "world_size": cfg.world_size,
        "num_nodes": cfg.num_nodes,
        "num_processes": cfg.num_processes,
        "node_rank": cfg.node_rank,
        "backend": _backend_name(cfg),
    }
