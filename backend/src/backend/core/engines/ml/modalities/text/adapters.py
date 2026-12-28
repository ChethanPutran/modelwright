"""Ways to fine-tune a language model while changing few of its weights, or none.

``lora``    low-rank layers beside the attention projections, merged into the model before it is saved
``qlora``   the same on a base model held in 4 bits; the adapters are merged into the full-precision base afterwards
``prompt_tuning``, ``prefix_tuning``   learned positions in front of every text (``runtime/prompt_runtime.py``)
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from backend.core.engines.ml.runtime.prompt_runtime import BASE_DIR, KINDS, PromptedLM, is_prompt_model

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedModel

STRATEGIES = {
    "lora": "LoRA (small adapters, merged on save)",
    "full": "Full fine-tune",
    "qlora": "QLoRA (LoRA on a 4-bit base model)",
    "prompt_tuning": "Prompt tuning (learned words before every text)",
    "prefix_tuning": "Prefix tuning (learned context in every layer)",
}
LOW_RANK = ("lora", "qlora")
PROMPTS = KINDS
QUANTIZER = "bitsandbytes"
QLORA_HINT = (
    f"QLoRA needs the {QUANTIZER} package on the server: uv sync --extra qlora (with the extras already in use)"
)


def qlora_available() -> bool:
    return importlib.util.find_spec(QUANTIZER) is not None


def four_bit_options(device: torch.device) -> dict[str, Any]:
    """``from_pretrained`` arguments that load a model in 4 bits on ``device``."""
    import torch
    from transformers import BitsAndBytesConfig

    if not qlora_available():
        raise ValueError(QLORA_HINT)
    if device.type == "cpu":
        compute = torch.float32
    else:
        compute = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    build = cast(Any, BitsAndBytesConfig)  # untyped in transformers
    config = build(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute
    )
    return {"quantization_config": config, "device_map": {"": device}}


def with_prompt(
    model: PreTrainedModel, strategy: str, tokens: int, max_length: int
) -> tuple[PromptedLM, dict[str, Any]]:
    """``model`` with ``tokens`` learned positions in front of every text; only they train."""
    room = getattr(model.config, "max_position_embeddings", None)
    if room and max_length + tokens > room:
        raise ValueError(
            f"{max_length} tokens per block and {tokens} learned ones do not fit the {room} positions of this model: "
            f"lower the block length to {room - tokens} or less"
        )
    return PromptedLM(model, strategy, tokens), {"kind": strategy, "tokens": tokens}


def refuse_prompt_model(path: str | Path, action: str) -> None:
    """A learned prompt belongs to the exact weights it was trained on, so what changes the weights cannot take it."""
    if is_prompt_model(path):
        raise ValueError(
            f"{path} is a model with a learned prompt or prefix, which cannot be {action}. "
            f"Use its base model in {Path(path) / BASE_DIR}, or fine-tune with LoRA instead"
        )
