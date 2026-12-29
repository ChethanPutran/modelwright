"""QLoRA: LoRA on a base model held in 4 bits, merged into the full-precision model."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch
from ml.test_light_finetuning import WEIGHTS, _fell, _params, base, corpus  # noqa: F401  (two are fixtures)
from safetensors.torch import load_file

from backend.core.engines.ml.modalities.text.evaluate import load_model_any
from backend.core.engines.ml.modalities.text.trainer import train_language_model


@pytest.mark.skipif(importlib.util.find_spec("bitsandbytes") is None, reason="needs the plugin's bitsandbytes")
def test_qlora_trains_on_four_bits_and_saves_the_full_model(tmp_path: Path, base: str, corpus: str) -> None:
    result = train_language_model(_params(base, corpus, tmp_path / "q", strategy="qlora", lora_dropout=0.0))
    assert _fell(result) and Path(result["lora"]["adapter_path"]).is_dir()
    before, after = load_file(f"{base}/{WEIGHTS}"), load_file(tmp_path / "q" / WEIGHTS)
    assert before.keys() == after.keys() and all(after[k].dtype == before[k].dtype for k in before)
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed == {f"transformer.h.{i}.attn.c_attn.weight" for i in range(3)}
    model, _, info = load_model_any(str(tmp_path / "q"))
    assert not info and not any("4bit" in type(m).__name__ for m in model.modules())
