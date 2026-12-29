"""QLoRA: LoRA on a base model held in 4 bits (bitsandbytes)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from backend.core.engines.ml.modalities.text.adapters import Strategy

if TYPE_CHECKING:
    import torch


def four_bit_options(device: torch.device) -> dict[str, Any]:
    """``from_pretrained`` arguments that load a model in 4 bits on ``device``."""
    import torch
    from transformers import BitsAndBytesConfig

    if device.type == "cpu":
        compute = torch.float32
    else:
        compute = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    build = cast(Any, BitsAndBytesConfig)  # untyped in transformers
    config = build(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute
    )
    return {"quantization_config": config, "device_map": {"": device}}


QLORA = Strategy(
    "qlora", "QLoRA (LoRA on a 4-bit base model)", low_rank=True, load_options="modelwright_llm.qlora:four_bit_options"
)
