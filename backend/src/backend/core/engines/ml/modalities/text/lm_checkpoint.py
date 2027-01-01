"""The checkpoint folders of the language-model trainer: ``checkpoints/checkpoint-<step>``.

The file names are those of the Hugging Face ``Trainer``, which trained these models before: a checkpoint written then
resumes now, and what reads the folders (run screens, checkpoint promotion) needs no change. Its FSDP and DeepSpeed
layouts are the exception and are refused (``check_layout``).
"""

from __future__ import annotations

import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch

from backend.core.engines.ml.training import distributed

if TYPE_CHECKING:
    from backend.core.engines.ml.training.conduct import LoopState

STATE_FILE = "trainer_state.json"
OPTIMIZER_FILE = "optimizer.pt"
SCHEDULER_FILE = "scheduler.pt"
SCALER_FILE = "scaler.pt"
EMA_FILE = "ema.pt"
MODEL_FILE = "model.safetensors"
ADAPTER_FILE = "adapter_model.safetensors"


def latest_checkpoint(output_dir: str | Path | None) -> Path | None:
    """The newest ``checkpoints/checkpoint-<step>`` folder of a training output, if any."""
    if not output_dir:
        return None
    found = _numbered(Path(output_dir) / "checkpoints")
    return found[-1] if found else None


def _numbered(root: Path) -> list[Path]:
    found = [p for p in root.glob("checkpoint-*") if p.name.split("-")[-1].isdigit()]
    return sorted(found, key=lambda p: int(p.name.split("-")[-1]))


def check_layout(checkpoint: Path, strategy: str) -> None:
    """Refuse a checkpoint that ``strategy`` cannot read, saying why."""
    if any(checkpoint.glob("pytorch_model_fsdp*")) or (checkpoint / "latest").is_file():
        raise ValueError(
            f"{checkpoint} is an FSDP or DeepSpeed checkpoint of the earlier trainer, whose layout is no longer read: "
            "start from the model of that run instead of resuming it"
        )
    written = "none"
    if (checkpoint / distributed.FSDP_TRAINABLE_FILE).is_file():
        written = "fsdp"
    elif (checkpoint / distributed.DEEPSPEED_DIR).is_dir():
        written = "deepspeed"
    wanted = strategy if strategy in ("fsdp", "deepspeed") else "none"
    if written != wanted:
        names = {"none": "without FSDP or DeepSpeed", "fsdp": "with FSDP", "deepspeed": "with DeepSpeed"}
        raise ValueError(f"{checkpoint} was written {names[written]}: resume it with the strategy that wrote it")


@dataclass
class Resumed:
    folder: Path
    step: int
    log: list[dict[str, Any]]
    scaler: dict[str, Any] | None = None  # for the run's fp16 gradient scaler, which the loop owns


def _is_peft(model: Any) -> bool:
    return hasattr(model, "peft_config")


def _save_model(model: Any, tok: Any, folder: Path) -> None:
    from transformers import PreTrainedModel

    if _is_peft(model) or isinstance(model, PreTrainedModel):
        model.save_pretrained(str(folder))
    else:  # a prompt-tuned model: its state is the learned positions alone
        from safetensors.torch import save_file

        save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(folder / MODEL_FILE))
    tok.save_pretrained(str(folder))


def _load_model(model: Any, folder: Path) -> None:
    from safetensors.torch import load_file

    if _is_peft(model):
        from peft import set_peft_model_state_dict

        set_peft_model_state_dict(model, load_file(str(folder / ADAPTER_FILE)))
    elif (folder / f"{MODEL_FILE}.index.json").is_file():
        from transformers.trainer_utils import load_sharded_checkpoint

        cast(Any, load_sharded_checkpoint)(model, str(folder))  # untyped in transformers
    else:
        model.load_state_dict(load_file(str(folder / MODEL_FILE)), strict=False)  # tied weights are written once
        if hasattr(model, "tie_weights"):
            model.tie_weights()


def _rng_file(folder: Path, at: LoopState) -> Path:
    return folder / (f"rng_state_{at.par.rank}.pth" if at.par.world_size > 1 else "rng_state.pth")


def save(at: LoopState, tok: Any, ema: Any, state: dict[str, Any], limit: int | None) -> Path:
    """Write the checkpoint of step ``at.step``. Every process calls it: each keeps its own random state, FSDP and
    DeepSpeed gather or shard what they hold, and the main process writes the rest and removes old checkpoints."""
    import numpy as np

    root = at.out_dir / "checkpoints"
    target = root / f"checkpoint-{at.step}"
    target.mkdir(parents=True, exist_ok=True)
    rng: dict[str, Any] = {"python": random.getstate(), "numpy": np.random.get_state(), "cpu": torch.get_rng_state()}
    if at.device.type == "cuda":
        rng["cuda"] = torch.cuda.get_rng_state()
    torch.save(rng, _rng_file(target, at))
    ctx = at.par.ctx
    if at.par.fsdp:
        assert ctx is not None
        distributed.save_fsdp_state(at.model, at.optimizer, at.scheduler, target, ctx)
    elif at.par.deepspeed:
        distributed.save_deepspeed_state(at.par.engine, target)
    if at.par.is_main:
        if not (at.par.fsdp or at.par.deepspeed):
            _save_model(at.model, tok, target)
            torch.save(at.optimizer.state_dict(), target / OPTIMIZER_FILE)
            torch.save(at.scheduler.state_dict(), target / SCHEDULER_FILE)
        if at.params.mixed_precision == "fp16" and at.device.type == "cuda":
            torch.save(state.pop("scaler"), target / SCALER_FILE)
        state.pop("scaler", None)
        if ema is not None:
            torch.save(ema.state_dict(), target / EMA_FILE)
        (target / STATE_FILE).write_text(json.dumps({"global_step": at.step, **state}, indent=2), encoding="utf-8")
    if ctx is not None:
        torch.distributed.barrier()  # the folder is whole before anything reads or removes checkpoints
    if at.par.is_main and limit:
        for old in _numbered(root)[:-limit]:
            shutil.rmtree(old, ignore_errors=True)
    return target


def load(at: LoopState, folder: Path, ema: Any) -> Resumed:
    """Put a checkpoint into the run, all but the random state, which ``load_rng`` restores at the right moment."""
    state = json.loads((folder / STATE_FILE).read_text(encoding="utf-8"))
    if at.par.fsdp:
        distributed.load_fsdp_state(at.model, at.optimizer, at.scheduler, folder)
    elif at.par.deepspeed:
        distributed.load_deepspeed_state(at.par.engine, folder)
    else:
        _load_model(at.model, folder)
        kept = {
            name: torch.load(folder / name, map_location="cpu", weights_only=True)
            for name in (OPTIMIZER_FILE, SCHEDULER_FILE)
        }
        at.optimizer.load_state_dict(kept[OPTIMIZER_FILE])
        at.scheduler.load_state_dict(kept[SCHEDULER_FILE])
    scaler = None
    if (folder / SCALER_FILE).is_file():
        scaler = torch.load(folder / SCALER_FILE, map_location="cpu", weights_only=True)
    if ema is not None and (folder / EMA_FILE).is_file():
        ema.load_state_dict(torch.load(folder / EMA_FILE, map_location="cpu", weights_only=True))
    return Resumed(folder, int(state["global_step"]), list(state.get("log_history") or []), scaler)


def load_rng(at: LoopState, folder: Path) -> None:
    import numpy as np
    from transformers.trainer_pt_utils import safe_globals

    file = _rng_file(folder, at)
    if not file.is_file():  # written by a run on another number of processes
        return
    allowed: Any = safe_globals  # transformers leaves it untyped
    with allowed():  # numpy's state, allowed by name: the file is still read as weights only
        rng = torch.load(file, weights_only=True)
    random.setstate(rng["python"])
    np.random.set_state(cast(Any, rng["numpy"]))
    torch.set_rng_state(rng["cpu"])
    if at.device.type == "cuda" and "cuda" in rng:
        torch.cuda.set_rng_state(rng["cuda"] if isinstance(rng["cuda"], torch.Tensor) else rng["cuda"][0])
