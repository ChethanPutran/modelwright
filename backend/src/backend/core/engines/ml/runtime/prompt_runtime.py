"""A language model with a learned prompt or prefix: how it runs, trains, is saved and is loaded.

``prompt_tuning``  learned vectors read before every text
``prefix_tuning``  learned keys and values that every attention layer sees before the text's own

The model itself does not change, and a prompt cannot be merged into it. The folder therefore holds the learned tensor
and the tokenizer, with a copy of the base model in ``base/`` and no ``config.json`` of its own, so a loader that does
not know the layout fails instead of quietly running the base model without its prompt.

Written on torch and transformers instead of peft, whose generation inserts the prompt again at every step with
transformers 5 (ISS-0630). Self-contained: the model server's image gets a copy of this file.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

SETTINGS_FILE = "prompt.json"
LEARNED_FILE = "prompt.safetensors"
LEARNED = "learned"
BASE_DIR = "base"
PROMPT, PREFIX = "prompt_tuning", "prefix_tuning"
KINDS = (PROMPT, PREFIX)
PREFIX_SCALE = 0.02
IGNORED = -100  # a label that is not scored


def _learned_only(module: nn.Module, state: dict[str, Any], prefix: str, _metadata: Any) -> None:
    """Checkpoints and averages hold what is learned, not another copy of the base model."""
    for key in [k for k in state if k != prefix + LEARNED]:
        del state[key]


class PromptedLM(nn.Module):
    """``base`` with ``tokens`` learned positions in front of every text; only those can train."""

    def __init__(self, base: Any, kind: str, tokens: int) -> None:
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"Unknown prompt kind {kind!r}; use one of {', '.join(KINDS)}")
        self.base, self.kind, self.tokens = base.requires_grad_(False), kind, tokens
        table = base.get_input_embeddings().weight
        if kind == PROMPT:  # real words are a better start than noise
            start = table.detach()[torch.randint(len(table), (tokens,), device=table.device)].clone().float()
        else:
            c = base.config
            heads = getattr(c, "num_key_value_heads", None) or c.num_attention_heads
            size = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
            shape = (c.num_hidden_layers, 2, heads, tokens, size)
            start = torch.randn(shape, device=table.device) * PREFIX_SCALE
        self.learned = nn.Parameter(start)
        register: Any = self.register_state_dict_post_hook  # torch leaves it untyped
        register(_learned_only)

    @property
    def config(self) -> Any:
        return self.base.config

    @property
    def device(self) -> torch.device:
        return self.learned.device

    def gradient_checkpointing_enable(self, **options: Any) -> None:
        self.base.gradient_checkpointing_enable(**options)

    def load_state_dict(self, state_dict: Any, strict: bool = True, assign: bool = False) -> Any:
        with torch.no_grad():
            self.learned.copy_(state_dict[LEARNED])
        return nn.modules.module._IncompatibleKeys([], [])

    def _inputs(self, ids: torch.Tensor, attention: torch.Tensor | None) -> dict[str, Any]:
        rows = len(ids)
        attention = torch.ones_like(ids) if attention is None else attention
        inputs = {"attention_mask": torch.cat([attention.new_ones(rows, self.tokens), attention], dim=1)}
        dtype = self.base.get_input_embeddings().weight.dtype
        if self.kind == PROMPT:
            words = self.base.get_input_embeddings()(ids)
            prompt = self.learned.to(dtype).expand(rows, -1, -1)
            return {**inputs, "inputs_embeds": torch.cat([prompt, words], dim=1)}
        from transformers import DynamicCache

        cache: Any = DynamicCache()
        for layer, (keys, values) in enumerate(self.learned.to(dtype)):
            cache.update(keys.expand(rows, -1, -1, -1), values.expand(rows, -1, -1, -1), layer)
        return {**inputs, "past_key_values": cache}

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, labels: torch.Tensor | None = None
    ) -> Any:
        """The base model's output for the text; ``logits`` has one row per token of ``input_ids``."""
        inputs = self._inputs(input_ids, attention_mask)
        if self.kind == PREFIX:
            return self.base(input_ids=input_ids, labels=labels, **inputs)
        if labels is not None:
            labels = torch.cat([labels.new_full((len(labels), self.tokens), IGNORED), labels], dim=1)
        out = self.base(labels=labels, **inputs)
        out.logits = out.logits[:, self.tokens :]
        return out

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **options: Any) -> Any:
        """Like the base model's ``generate``. It counts positions from the ids, so the learned positions are given
        stand-in ids: the text's first token, which a repetition penalty already sees."""
        stand_in = input_ids[:, :1].expand(-1, self.tokens)
        inputs = self._inputs(input_ids, attention_mask)
        out = self.base.generate(input_ids=torch.cat([stand_in, input_ids], dim=1), **inputs, **options)
        return out[:, self.tokens :]


def save_prompt_model(model: PromptedLM, out_dir: str | Path) -> None:
    from safetensors.torch import save_file

    folder = Path(out_dir)
    save_file({LEARNED: model.learned.detach().cpu().contiguous()}, str(folder / LEARNED_FILE))
    (folder / SETTINGS_FILE).write_text(json.dumps({"kind": model.kind, "tokens": model.tokens}), encoding="utf-8")
    model.base.save_pretrained(str(folder / BASE_DIR), safe_serialization=True)


def is_prompt_model(path: str | Path) -> bool:
    folder = Path(path)
    return (folder / SETTINGS_FILE).is_file() and (folder / BASE_DIR / "config.json").is_file()


def load_prompt_model(path: str | Path) -> PromptedLM:
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    folder = Path(path)
    settings = json.loads((folder / SETTINGS_FILE).read_text(encoding="utf-8"))
    model = PromptedLM(
        AutoModelForCausalLM.from_pretrained(str(folder / BASE_DIR)), settings["kind"], int(settings["tokens"])
    )
    model.load_state_dict(load_file(str(folder / LEARNED_FILE)))
    return model.eval()


def refuse_prompt_model(path: str | Path, action: str) -> None:
    """A learned prompt belongs to the exact weights it was trained on, so what changes the weights cannot take it."""
    if is_prompt_model(path):
        raise ValueError(
            f"{path} is a model with a learned prompt or prefix, which cannot be {action}. "
            f"Use its base model in {Path(path) / BASE_DIR}, or fine-tune with LoRA instead"
        )
