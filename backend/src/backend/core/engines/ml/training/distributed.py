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
import os
import queue
import socket
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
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


# Module-level functions every training process calls first; the plugins' loader is one (features/plugins).
PROCESS_SETUP: list[Callable[[], None]] = []


def _worker_main(
    local_rank: int,
    cfg: DistributedConfig,
    port: int,
    target: Callable[..., dict[str, Any]],
    params: Any,
    messages: Any,
    signal: Any,
    setup: tuple[Callable[[], None], ...] = (),
) -> None:
    global _CONTEXT
    rank = cfg.node_rank * cfg.num_processes + local_rank
    use_cuda = torch.cuda.is_available() and _backend_name(cfg) == "nccl"
    device = torch.device("cuda", local_rank) if use_cuda else torch.device("cpu")
    try:
        if use_cuda:
            torch.cuda.set_device(local_rank)
        for prepare in setup:
            prepare()
        addr = cfg.master_addr if cfg.num_nodes > 1 else "127.0.0.1"
        # The variables torchrun sets: libraries that join an existing process group (accelerate, under the Hugging
        # Face Trainer; DeepSpeed) read the rank layout from them.
        os.environ.update(
            RANK=str(rank), LOCAL_RANK=str(local_rank), WORLD_SIZE=str(cfg.world_size),
            LOCAL_WORLD_SIZE=str(cfg.num_processes), MASTER_ADDR=addr, MASTER_PORT=str(port),
        )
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
        messages.put(("done", local_rank))


def _check_gpus(cfg: DistributedConfig) -> None:
    """Refuse more processes than this machine has GPUs: each process takes one."""
    if _backend_name(cfg) != "nccl" or not torch.cuda.is_available():
        return
    gpus = torch.cuda.device_count()
    if cfg.num_processes > gpus:
        raise DistributedTrainingError(
            f"{cfg.num_processes} training processes need {cfg.num_processes} GPUs, one each, and this run has {gpus}. "
            f"Lower the number of processes to {gpus}, or run the step where more GPUs are free."
        )


def launch(
    target: Callable[..., dict[str, Any]], params: Any, cfg: DistributedConfig, hooks: RunHooks
) -> dict[str, Any]:
    """Run ``target(params, hooks)`` in ``cfg.num_processes`` processes of this node and return rank 0's result.

    ``target`` must be a module-level function (pickled by reference) that calls ``current()`` for its rank.
    """
    _check_gpus(cfg)
    mp = multiprocessing.get_context("spawn")
    messages = mp.Queue()
    signal = mp.Value("i", 0)
    port = cfg.master_port if cfg.num_nodes > 1 else _free_port()
    processes = [
        mp.Process(target=_worker_main, args=(i, cfg, port, target, params, messages, signal, tuple(PROCESS_SETUP)), daemon=True)
        for i in range(cfg.num_processes)
    ]
    for p in processes:
        p.start()
    state: dict[str, Any] = {"result": None, "failure": ""}
    done: set[int] = set()  # local ranks whose code has ended

    def handle(message: tuple[Any, ...]) -> None:
        kind, *rest = message
        if kind == "report":
            hooks.report(*rest)
        elif kind == "checkpoint":
            hooks.checkpoint_saved()
        elif kind == "result":
            state["result"] = rest[0]
        elif kind == "done":
            done.add(rest[0])
        elif kind == "error" and not state["failure"]:
            state["failure"] = f"rank {rest[0]} failed:\n{rest[1]}"

    try:
        while not state["failure"] and any(p.is_alive() for p in processes):
            signal.value = SIGNAL_CODES.get(hooks.control(), 0)
            try:
                handle(messages.get(timeout=POLL_SECONDS))
            except queue.Empty:
                # A process that was killed reports nothing, and the others would wait for it until they time out.
                for i, p in enumerate(processes):
                    if p.exitcode and i not in done and not state["failure"]:
                        rank = cfg.node_rank * cfg.num_processes + i
                        state["failure"] = (
                            f"rank {rank} ended without a message (exit code {p.exitcode}); "
                            "a machine that is out of memory stops processes this way"
                        )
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


def deepspeed_refusal(cfg: DistributedConfig) -> str | None:
    """Why a trainer that does not build a DeepSpeed engine cannot run this distribution; None when it can."""
    if cfg.is_distributed and cfg.distributed_strategy == "deepspeed":
        return "DeepSpeed runs vision-language models only; train this model with ddp or fsdp"
    return None


def wrap_model(model: nn.Module, ctx: DistContext) -> nn.Module:
    """The module to run the forward pass through: the DDP wrapper, or the FSDP2-sharded model (in place).

    Any other strategy is refused: the bare model would let each rank train alone on its share of the data, and rank
    0's weights would be saved as if all had trained them (ISS-0720)."""
    if ctx.strategy == "ddp":
        from torch.nn.parallel import DistributedDataParallel

        return DistributedDataParallel(model, device_ids=[ctx.local_rank] if ctx.device.type == "cuda" else None)
    if ctx.strategy == "fsdp":
        from torch.distributed.fsdp import fully_shard

        fully_shard(model)
        return model
    raise DistributedTrainingError(f"This trainer cannot spread a model over processes with {ctx.strategy!r}")


def deepspeed_engine(
    model: nn.Module,
    trainable: list[nn.Parameter],
    optimizer: Any,
    scheduler: Any,
    zero_stage: int,
    micro_batch: int,
    accumulation: int,
    clip: float,
) -> tuple[Any, Any, Any]:
    """A DeepSpeed ZeRO engine (stage 1 or 2) around ``model`` using the caller's optimizer and scheduler.

    The engine takes over backward, gradient accumulation, clipping, the optimizer and the scheduler step. DeepSpeed
    lives in its own environment (``deepspeed`` extra), so it is imported here and a missing install says so."""
    try:
        import deepspeed
    except ImportError as exc:
        raise RuntimeError(
            "The deepspeed strategy needs the deepspeed package (the deepspeed extra / environment)"
        ) from exc
    ctx = current()
    if ctx is not None:  # the launchers DeepSpeed knows set these; ours spawns the ranks itself
        os.environ.setdefault("LOCAL_RANK", str(ctx.local_rank))
    config: dict[str, Any] = {
        "train_micro_batch_size_per_gpu": micro_batch,
        "gradient_accumulation_steps": accumulation,
        "gradient_clipping": clip or 0.0,
        "zero_optimization": {"stage": zero_stage},
        "zero_allow_untested_optimizer": True,
        "steps_per_print": 10**9,
    }
    engine, opt, _, sched = deepspeed.initialize(
        model=model, model_parameters=trainable, optimizer=optimizer, lr_scheduler=scheduler, config=config
    )
    return engine, opt, sched


@contextmanager
def accumulating(model: nn.Module, ctx: DistContext | None, sync: bool) -> Iterator[None]:
    """Gradient accumulation: with ``sync`` False the backward inside the block does not reduce gradients across ranks
    (DDP ``no_sync``; FSDP2 ``set_requires_gradient_sync``). Outside a distributed run it does nothing."""
    if ctx is None or sync or ctx.strategy == "deepspeed":  # the DeepSpeed engine counts micro-batches itself
        yield
    elif ctx.strategy == "fsdp":
        cast("Any", model).set_requires_gradient_sync(False)
        try:
            yield
        finally:
            cast("Any", model).set_requires_gradient_sync(True)
    else:
        with cast("Any", model).no_sync():
            yield


def full_state_dict(model: nn.Module, ctx: DistContext | None) -> dict[str, torch.Tensor]:
    """A full, CPU copy of the weights. Under FSDP this gathers shards, so every rank must call it, and only rank 0
    gets them: the other ranks get an empty dict."""
    if ctx is not None and ctx.strategy == "fsdp":
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

        state = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        return {k: cast("torch.Tensor", v).detach().cpu().clone() for k, v in state.items()}
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def load_full_state_dict(model: nn.Module, state: dict[str, torch.Tensor], ctx: DistContext | None) -> None:
    """Under FSDP every rank must call it; rank 0's ``state`` is sent to the others, whose own may be empty (the
    ``full_state_dict`` of a rank other than 0 is, ISS-0564)."""
    if ctx is not None and ctx.strategy == "fsdp":
        from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict

        options = StateDictOptions(full_state_dict=True, broadcast_from_rank0=True)
        set_model_state_dict(model, cast("Any", state), options=options)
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


# -- checkpoints of the sharded strategies (D24 phase 6b; ISS-0533) ----------------------------------------------------
# Every rank calls these (they gather or write shards); the folder must be one all ranks reach (a shared output folder).
FSDP_TRAINABLE_FILE = "trainable.pt"
FSDP_OPTIMIZER_FILE = "optimizer.pt"
DEEPSPEED_DIR = "deepspeed"
DEEPSPEED_TAG = "engine"


def save_fsdp_state(model: nn.Module, optimizer: Any, scheduler: Any, target: Path, ctx: DistContext) -> None:
    """The trainable weights and the optimizer of an FSDP2 model, gathered whole (so the checkpoint does not depend on the
    number of ranks) and written by rank 0 only."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict, get_optimizer_state_dict

    options = StateDictOptions(full_state_dict=True, cpu_offload=True, ignore_frozen_params=True)
    trainable = get_model_state_dict(model, options=options)
    optimizer_state = get_optimizer_state_dict(model, optimizer, options=options)
    if ctx.rank == 0:
        torch.save(
            {k: cast("torch.Tensor", v).detach().cpu() for k, v in trainable.items()}, target / FSDP_TRAINABLE_FILE
        )
        torch.save({"optimizer": optimizer_state, "scheduler": scheduler.state_dict()}, target / FSDP_OPTIMIZER_FILE)


def load_fsdp_state(model: nn.Module, optimizer: Any, scheduler: Any, folder: Path) -> None:
    """Put a checkpoint's trainable weights and optimizer state into a sharded model; every rank reads the same files."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict, set_optimizer_state_dict

    trainable = torch.load(folder / FSDP_TRAINABLE_FILE, map_location="cpu", weights_only=True)
    state = torch.load(folder / FSDP_OPTIMIZER_FILE, map_location="cpu", weights_only=True)
    options = StateDictOptions(full_state_dict=True, strict=False)
    set_model_state_dict(model, trainable, options=options)
    set_optimizer_state_dict(model, optimizer, optim_state_dict=state["optimizer"], options=options)
    scheduler.load_state_dict(state["scheduler"])


def save_deepspeed_state(engine: Any, target: Path) -> None:
    """DeepSpeed's own checkpoint (each rank writes its shard of the optimizer; the frozen weights are left out)."""
    engine.save_checkpoint(str(target / DEEPSPEED_DIR), tag=DEEPSPEED_TAG, exclude_frozen_parameters=True)


def load_deepspeed_state(engine: Any, folder: Path) -> None:
    """Resume the engine (weights, sharded optimizer and the scheduler) from ``save_deepspeed_state``."""
    path, _ = engine.load_checkpoint(str(folder / DEEPSPEED_DIR), tag=DEEPSPEED_TAG, load_module_strict=False)
    if path is None:
        raise RuntimeError(f"DeepSpeed found no checkpoint in {folder / DEEPSPEED_DIR}")
